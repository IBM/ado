# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT
"""Large-neighbourhood search custom experiments.

``lns_mip`` improves a MIP start of any MIP with neighbourhoods built from the
model alone. ``lns_portfolio`` does the same for QOBLIB portfolio models with
neighbourhoods over asset, position and period labels derived from the model on
every run. Both run the search of :mod:`cplex_mip_experiments.lns` across seeds.
"""

from __future__ import annotations

import json
import logging
import pathlib
import re
import tempfile
import time
from typing import Any

import numpy as np

from ado.modules.actuators.custom_experiments import custom_experiment
from ado.schema.domain import PropertyDomain, VariableTypeEnum
from ado.schema.property import ConstitutiveProperty
from cplex_mip_experiments.lns import (
    ModelIndex,
    build_index,
    check_operators,
    configure_model,
    make_operator,
    run_lns,
    run_parallel_lns,
    start_infeasibility,
)
from cplex_mip_experiments.qoblib_formulations.lp_model import (
    read_model,
    read_mst_values,
)
from cplex_mip_experiments.qoblib_formulations.portfolio_structure import (
    portfolio_structure,
)
from cplex_mip_experiments.solve_mip import (
    CutPassesAll,
    ExportSolution,
    HeuristicEffort,
    HeuristicFrequency,
    LocalBranching,
    MipEmphasis,
    MpsFile,
    NodeSelection,
    NSeeds,
    NThreads,
    Parallel,
    Presolve,
    ProgressInterval,
    Qpmakepsd,
    Qtolin,
    RinsFrequency,
    SubMipNodeLimit,
    TimeLimit,
    VariableSelection,
    WarmStartFile,
    _align_to_grid,
    _build_time_grid,
    _collect_parallel_seed_results,
    estimate_mip_memory_bytes,
)

logger = logging.getLogger(__name__)

GENERIC_NEIGHBOURHOODS = "random,constraint,graph"
PORTFOLIO_NEIGHBOURHOODS = "group:asset,window:period,coupled:asset"

Neighbourhoods = ConstitutiveProperty(
    identifier="neighbourhoods",
    metadata={
        "description": (
            "Comma-separated neighbourhood operators chosen adaptively: random, "
            "constraint and graph for any model, and for lns_portfolio also "
            "group:<dimension>, coupled:<dimension> and window:<dimension> over "
            "the dimensions asset, position and period (window needs the ordered "
            "dimension period)."
        )
    },
    propertyDomain=PropertyDomain(
        variableType=VariableTypeEnum.OPEN_CATEGORICAL_VARIABLE_TYPE,
        values=[GENERIC_NEIGHBOURHOODS, PORTFOLIO_NEIGHBOURHOODS],
    ),
)

SubproblemTime = ConstitutiveProperty(
    identifier="lns_subproblem_time_s",
    metadata={"description": "Time limit in seconds of each restricted MIP."},
    propertyDomain=PropertyDomain(
        variableType=VariableTypeEnum.CONTINUOUS_VARIABLE_TYPE,
        domainRange=[1, 86401],
    ),
)

InitialSize = ConstitutiveProperty(
    identifier="lns_initial_size_pct",
    metadata={
        "description": "Initial neighbourhood size, in percent of the fixable variables."
    },
    propertyDomain=PropertyDomain(
        variableType=VariableTypeEnum.CONTINUOUS_VARIABLE_TYPE,
        domainRange=[0.1, 100.01],
    ),
)

MaxSize = ConstitutiveProperty(
    identifier="lns_max_size_pct",
    metadata={
        "description": "Largest neighbourhood size, in percent of the fixable variables."
    },
    propertyDomain=PropertyDomain(
        variableType=VariableTypeEnum.CONTINUOUS_VARIABLE_TYPE,
        domainRange=[0.1, 100.01],
    ),
)

Workers = ConstitutiveProperty(
    identifier="lns_workers",
    metadata={
        "description": (
            "Restricted MIPs solved at the same time per round, each in its own "
            "worker process with max(1, n_threads // lns_workers) CPLEX threads. "
            "Each round uses pairwise separable neighbourhoods (no shared row, no "
            "coupling). Their improvements are combined when they change disjoint "
            "variables, every row holds, the model has no quadratic or indicator "
            "constraints and the combination is no worse than the best single "
            "improvement; otherwise the best single improvement is applied. 1 runs "
            "the sequential search."
        )
    },
    propertyDomain=PropertyDomain(
        variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE,
        values=[1, 2, 3, 4, 8],
    ),
)

AlwaysFreePattern = ConstitutiveProperty(
    identifier="lns_always_free_regex",
    metadata={
        "description": (
            "Regular expression; variables whose names match are never fixed. "
            "Empty means every integer variable may be fixed."
        )
    },
    propertyDomain=PropertyDomain(
        variableType=VariableTypeEnum.OPEN_CATEGORICAL_VARIABLE_TYPE,
        values=["", r"^(y|s2)#"],
    ),
)

SHARED_OPTIONAL = [
    NSeeds,
    TimeLimit,
    NThreads,
    Neighbourhoods,
    SubproblemTime,
    InitialSize,
    MaxSize,
    Workers,
    MipEmphasis,
    NodeSelection,
    VariableSelection,
    HeuristicFrequency,
    RinsFrequency,
    HeuristicEffort,
    SubMipNodeLimit,
    LocalBranching,
    CutPassesAll,
    Qtolin,
    Presolve,
    Qpmakepsd,
    Parallel,
    ProgressInterval,
    WarmStartFile,
    ExportSolution,
]

SHARED_TARGETS = [
    "objective_values",
    "solve_times",
    "solve_statuses",
    "best_solution_mst",
    "lns_iterations",
    "lns_improvements",
    "neighbourhood_stats",
    "progress_time_grid",
    "objective_over_time",
    "lns_history",
]


def _parse_operators(neighbourhoods: str) -> list[tuple[str, Any]]:
    """Return the named operators of a comma-separated specification.

    Args:
        neighbourhoods: Comma-separated operator specifications.

    Returns:
        Each specification with its operator, in the given order.

    Raises:
        ValueError: If the specification is empty or names an unknown operator.
    """
    specs = [spec.strip() for spec in neighbourhoods.split(",") if spec.strip()]
    if not specs:
        raise ValueError("at least one neighbourhood is required")
    return [(spec, make_operator(spec)) for spec in specs]


def _start_values(model: Any, warm_start_file: str) -> np.ndarray | str:  # noqa: ANN401
    """Return the start vector from a MIP start file, or a failure status.

    Args:
        model: CPLEX model the start belongs to.
        warm_start_file: MIP start file; empty when none is given.

    Returns:
        The start values in column order, or ``warm_start_required`` when no
        file is given, ``warm_start_file_not_found: ...`` when the file does
        not exist, and ``warm_start_incomplete: ...`` when it does not set
        every variable.
    """
    if not warm_start_file:
        return "warm_start_required"
    path = pathlib.Path(warm_start_file)
    if not path.is_file():
        return f"warm_start_file_not_found: {warm_start_file}"
    values = read_mst_values(path)
    names = model.variables.get_names()
    missing = [name for name in names if name not in values]
    if missing:
        return f"warm_start_incomplete: {len(missing)} variables missing"
    return np.array([values[name] for name in names])


def _solution_mst(model: Any, values: np.ndarray) -> str:  # noqa: ANN401
    """Return MST XML with every variable of model set to values.

    Replaces the model's MIP starts with one start holding ``values``.

    Args:
        model: CPLEX model.
        values: Variable values in column order.

    Returns:
        The MIP start file contents.
    """
    import cplex

    model.MIP_starts.delete()
    model.MIP_starts.add(
        cplex.SparsePair(ind=list(range(len(values))), val=values.tolist()),
        model.MIP_starts.effort_level.check_feasibility,
    )
    model.parameters.output.writelevel.set(1)
    with tempfile.TemporaryDirectory() as directory:
        path = pathlib.Path(directory) / "incumbent.mst"
        model.MIP_starts.write(str(path))
        return path.read_text(encoding="utf-8")


def _build_lns_index(
    model: Any,  # noqa: ANN401
    portfolio: bool,
    always_free_regex: str,
) -> ModelIndex:
    """Build the neighbourhood index of a model for one of the two experiments.

    With portfolio, the labels come from portfolio_structure (which raises
    ValueError for a model without the QOBLIB portfolio structure) and cash and
    slack bits are always free; otherwise variables whose names match
    always_free_regex are always free.

    Args:
        model: CPLEX model.
        portfolio: Derive portfolio labels.
        always_free_regex: Pattern of names that are never fixed; empty for none.

    Returns:
        The model index.
    """
    if portfolio:
        structure = portfolio_structure(model)
        return build_index(
            model,
            always_free=structure.always_free,
            labels=structure.labels,
            ordered={"period"},
        )
    pattern = re.compile(always_free_regex) if always_free_regex else None
    always_free = (
        [name for name in model.variables.get_names() if pattern.search(name)]
        if pattern
        else []
    )
    return build_index(model, always_free=always_free)


def _failure(status: str) -> dict[str, Any]:
    """Return the result of a seed that failed before searching.

    Args:
        status: Failure status reported for the seed.

    Returns:
        A seed result with the status, no objective, time or solution, and
        zero iterations.
    """
    return {
        "objective_value": None,
        "solve_time_s": None,
        "solve_status": status,
        "best_solution_mst": "",
        "iterations": 0,
        "improvements": 0,
        "stats": "{}",
        "history": "[]",
        "samples": [],
    }


def _run_lns_seed(
    *,
    mps_file: str,
    seed: int,
    portfolio: bool,
    neighbourhoods: str,
    always_free_regex: str,
    time_limit_s: float,
    subproblem_time_s: float,
    initial_size_pct: float,
    max_size_pct: float,
    n_threads: int,
    cut_passes_all: str,
    warm_start_file: str,
    export_solution: bool,
    workmem_mb: int,
    controls: dict[str, Any],
    workers: int = 1,
) -> dict[str, Any]:
    """Run LNS for one seed and return its result.

    Args:
        mps_file: Model file.
        seed: Seed for CPLEX and the neighbourhood choices.
        portfolio: Build labels with portfolio_structure.
        neighbourhoods: Comma-separated operator specifications.
        always_free_regex: Names matching this pattern are never fixed (generic).
        time_limit_s: Total time limit.
        subproblem_time_s: Time limit of each restricted MIP.
        initial_size_pct: Initial neighbourhood size.
        max_size_pct: Largest neighbourhood size.
        n_threads: CPLEX threads.
        cut_passes_all: Uniform cut aggressiveness or ``cplex_default``.
        warm_start_file: MIP start file with every variable.
        export_solution: Return the final incumbent as MST XML.
        workmem_mb: CPLEX WorkMem in MB when positive.
        controls: Search parameters for apply_search_parameters.
        workers: Restricted MIPs solved at the same time; 1 runs run_lns.

    Returns:
        Objective, time, status, MST, iteration counts, operator statistics and
        the restricted-MIP history as JSON, and progress samples. A start that
        is missing, incomplete or infeasible gives a failure result with a
        ``warm_start_*`` status.
    """
    began = time.monotonic()
    model = read_model(mps_file)
    start = _start_values(model, warm_start_file)
    if isinstance(start, str):
        return _failure(start)
    index = _build_lns_index(model, portfolio, always_free_regex)
    integer = index.fixable | np.array(
        [variable_type in ("B", "I") for variable_type in model.variables.get_types()]
    )
    reason = start_infeasibility(model, np.where(integer, np.round(start), start))
    if reason is not None:
        return _failure(f"warm_start_infeasible: {reason}")
    operators = _parse_operators(neighbourhoods)
    configure_model(
        model,
        seed=seed,
        n_threads=n_threads,
        controls=controls,
        cut_passes_all=cut_passes_all,
        workmem_mb=workmem_mb,
    )
    remaining = time_limit_s - (time.monotonic() - began)
    if workers > 1:
        result = run_parallel_lns(
            mps_file,
            index,
            operators=operators,
            start=start,
            time_limit_s=remaining,
            subproblem_time_s=subproblem_time_s,
            workers=workers,
            threads_per_worker=max(1, n_threads // workers),
            initial_size_pct=initial_size_pct,
            max_size_pct=max_size_pct,
            seed=seed,
            controls=controls,
            workmem_mb=workmem_mb // workers,
            cut_passes_all=cut_passes_all,
        )
    else:
        result = run_lns(
            model,
            index,
            operators=operators,
            start=start,
            time_limit_s=remaining,
            subproblem_time_s=subproblem_time_s,
            initial_size_pct=initial_size_pct,
            max_size_pct=max_size_pct,
            seed=seed,
            n_threads=n_threads,
        )
    return {
        "objective_value": result.objective,
        "solve_time_s": time.monotonic() - began,
        "solve_status": "lns_time_limit",
        "best_solution_mst": _solution_mst(model, result.values)
        if export_solution
        else "",
        "iterations": result.iterations,
        "improvements": sum(
            operator_stats["improved"] for operator_stats in result.stats.values()
        ),
        "stats": json.dumps(result.stats, sort_keys=True),
        "history": json.dumps(result.history),
        "samples": result.samples,
    }


def _run_lns_experiment(
    *,
    mps_file: str,
    n_seeds: int,
    n_threads: int,
    parallel: bool,
    progress_interval_s: float,
    time_limit_s: float,
    **seed_arguments: Any,  # noqa: ANN401
) -> dict[str, Any]:
    """Run LNS across seeds and aggregate per-seed vectors.

    Args:
        mps_file: Model file.
        n_seeds: Number of seeds, run as seeds 0 to n_seeds - 1.
        n_threads: CPLEX threads of each seed.
        parallel: Run each seed as a Ray task.
        progress_interval_s: Progress grid interval in seconds; 0 disables it.
        time_limit_s: Total time limit of each seed in seconds.
        **seed_arguments: Remaining arguments of the LNS run of one seed.

    Returns:
        Per-seed vectors of objectives, times, statuses, solutions, iteration
        and improvement counts, operator statistics and histories, and the
        progress grid with the objective over time when progress is recorded.

    Raises:
        ValueError: If ``parallel`` is True and Ray is not initialized. An
            invalid neighbourhood specification, including an operator over a
            dimension the model has no labels for, raises ValueError before any
            seed runs.
    """
    import ray

    check_operators(
        _build_lns_index(
            read_model(mps_file),
            seed_arguments["portfolio"],
            seed_arguments["always_free_regex"],
        ),
        _parse_operators(seed_arguments["neighbourhoods"]),
    )
    mem_bytes = estimate_mip_memory_bytes(mps_file)
    workmem_mb = int(mem_bytes / (1024**2) * 0.80)
    workers = seed_arguments["workers"]
    reserved_cpus = (
        max(n_threads, workers * max(1, n_threads // workers))
        if workers > 1
        else n_threads
    )

    def _run_one(seed: int) -> dict[str, Any]:
        """Run the LNS of one seed with the shared arguments.

        Args:
            seed: Seed of the run.

        Returns:
            The seed result.
        """
        return _run_lns_seed(
            mps_file=mps_file,
            seed=seed,
            n_threads=n_threads,
            time_limit_s=time_limit_s,
            workmem_mb=workmem_mb,
            **seed_arguments,
        )

    if parallel:
        if not ray.is_initialized():
            raise ValueError(
                "parallel=True requires the experiment to run with ray_remote "
                "(use_ray=True). Ray is not initialized."
            )
        remote_fn = ray.remote(num_cpus=reserved_cpus, memory=mem_bytes)(_run_one)
        results = _collect_parallel_seed_results(
            [remote_fn.remote(seed) for seed in range(n_seeds)]
        )
        results = [
            seed_result
            if "iterations" in seed_result
            else _failure(seed_result["solve_status"])
            for seed_result in results
        ]
    else:
        results = [_run_one(seed) for seed in range(n_seeds)]

    def column(key: str) -> list[Any]:
        """Return one field of every seed result.

        Args:
            key: Field of the seed result.

        Returns:
            The field of each seed, in seed order.
        """
        return [seed_result[key] for seed_result in results]

    out: dict[str, Any] = {
        "objective_values": column("objective_value"),
        "solve_times": column("solve_time_s"),
        "solve_statuses": column("solve_status"),
        "best_solution_mst": column("best_solution_mst"),
        "lns_iterations": column("iterations"),
        "lns_improvements": column("improvements"),
        "neighbourhood_stats": column("stats"),
        "lns_history": column("history"),
        "progress_time_grid": [],
        "objective_over_time": [],
    }
    if progress_interval_s > 0:
        samples = column("samples")
        max_elapsed = max(
            (sample["elapsed"] for seed in samples for sample in seed), default=0.0
        )
        grid = _build_time_grid(progress_interval_s, time_limit_s, max_elapsed)
        out["progress_time_grid"] = grid
        out["objective_over_time"] = [
            _align_to_grid(seed, grid)["best_objective"] for seed in samples
        ]
    return out


@custom_experiment(
    required_properties=[MpsFile],
    optional_properties=[*SHARED_OPTIONAL, AlwaysFreePattern],
    output_property_identifiers=SHARED_TARGETS,
    metadata={
        "description": (
            "Improves a MIP start by large-neighbourhood search with CPLEX across "
            "N seeds. Neighbourhoods use only the model: random variables, "
            "constraint rows and the variable interaction graph."
        )
    },
    parameterization={},
    version="0.3.0",
)
def lns_mip(
    mps_file: str,
    n_seeds: int = 5,
    time_limit_s: float = 3600.0,
    n_threads: int = 1,
    neighbourhoods: str = GENERIC_NEIGHBOURHOODS,
    lns_subproblem_time_s: float = 30.0,
    lns_initial_size_pct: float = 10.0,
    lns_max_size_pct: float = 50.0,
    lns_workers: int = 1,
    mip_emphasis: int = 0,
    node_selection: int = 1,
    variable_selection: int = 0,
    heuristic_frequency: int = 0,
    rins_frequency: int = 0,
    heuristic_effort: float = 1.0,
    submip_node_limit: int = 500,
    local_branching: int = 0,
    cut_passes_all: str = "cplex_default",
    qtolin: int = -1,
    presolve: int = 1,
    qpmakepsd: int = 1,
    parallel: bool = True,
    progress_interval_s: float = 60.0,
    warm_start_file: str = "",
    export_solution: bool = False,
    lns_always_free_regex: str = "",
) -> dict[str, list]:
    """Improve a MIP start of any MIP by large-neighbourhood search.

    Args:
        mps_file: Model file.
        n_seeds: Number of seeds (0 to n_seeds - 1).
        time_limit_s: Time limit per seed.
        n_threads: CPLEX threads per seed.
        neighbourhoods: Comma-separated operator specifications.
        lns_subproblem_time_s: Time limit of each restricted MIP.
        lns_initial_size_pct: Initial neighbourhood size in percent.
        lns_max_size_pct: Largest neighbourhood size in percent.
        lns_workers: Restricted MIPs solved at the same time per round.
        mip_emphasis: CPLEX MIP emphasis for restricted MIPs.
        node_selection: CPLEX node selection.
        variable_selection: CPLEX variable selection.
        heuristic_frequency: CPLEX heuristic frequency.
        rins_frequency: CPLEX RINS frequency.
        heuristic_effort: CPLEX heuristic effort.
        submip_node_limit: CPLEX heuristic sub-MIP node limit.
        local_branching: CPLEX local branching heuristic.
        cut_passes_all: Uniform cut aggressiveness or ``cplex_default``.
        qtolin: CPLEX quadratic linearization.
        presolve: CPLEX presolve switch.
        qpmakepsd: CPLEX indefinite-objective repair.
        parallel: Run each seed as a Ray task.
        progress_interval_s: Progress grid interval in seconds; 0 disables it.
        warm_start_file: MIP start file with a value for every variable; required.
        export_solution: Return each seed's final incumbent as MST XML.
        lns_always_free_regex: Names matching this pattern are never fixed.

    Returns:
        Per-seed vectors of objective, time, status, MST, iterations,
        improvements, operator statistics (JSON), restricted-MIP history (JSON)
        and objective over time.
    """
    return _run_lns_experiment(
        mps_file=mps_file,
        n_seeds=n_seeds,
        n_threads=n_threads,
        parallel=parallel,
        progress_interval_s=progress_interval_s,
        time_limit_s=time_limit_s,
        portfolio=False,
        neighbourhoods=neighbourhoods,
        always_free_regex=lns_always_free_regex,
        subproblem_time_s=lns_subproblem_time_s,
        initial_size_pct=lns_initial_size_pct,
        max_size_pct=lns_max_size_pct,
        workers=lns_workers,
        cut_passes_all=cut_passes_all,
        warm_start_file=warm_start_file,
        export_solution=export_solution,
        controls=_controls(locals()),
    )


@custom_experiment(
    required_properties=[MpsFile],
    optional_properties=SHARED_OPTIONAL,
    output_property_identifiers=[*SHARED_TARGETS, "portfolio_summary"],
    metadata={
        "description": (
            "Improves a MIP start of a QOBLIB portfolio model by large-neighbourhood "
            "search with CPLEX across N seeds. Asset, position and period labels "
            "are derived from the model; cash and slack bits are never fixed."
        )
    },
    parameterization={},
    version="0.3.0",
)
def lns_portfolio(
    mps_file: str,
    n_seeds: int = 5,
    time_limit_s: float = 3600.0,
    n_threads: int = 1,
    neighbourhoods: str = PORTFOLIO_NEIGHBOURHOODS,
    lns_subproblem_time_s: float = 30.0,
    lns_initial_size_pct: float = 10.0,
    lns_max_size_pct: float = 50.0,
    lns_workers: int = 1,
    mip_emphasis: int = 0,
    node_selection: int = 1,
    variable_selection: int = 0,
    heuristic_frequency: int = 0,
    rins_frequency: int = 0,
    heuristic_effort: float = 1.0,
    submip_node_limit: int = 500,
    local_branching: int = 0,
    cut_passes_all: str = "cplex_default",
    qtolin: int = -1,
    presolve: int = 1,
    qpmakepsd: int = 1,
    parallel: bool = True,
    progress_interval_s: float = 60.0,
    warm_start_file: str = "",
    export_solution: bool = False,
) -> dict[str, Any]:
    """Improve a MIP start of a QOBLIB portfolio model by large-neighbourhood search.

    Args:
        mps_file: QOBLIB portfolio model file, original or rewritten.
        n_seeds: Number of seeds (0 to n_seeds - 1).
        time_limit_s: Time limit per seed.
        n_threads: CPLEX threads per seed.
        neighbourhoods: Comma-separated operator specifications over the
            dimensions asset, position and period, or generic operators.
        lns_subproblem_time_s: Time limit of each restricted MIP.
        lns_initial_size_pct: Initial neighbourhood size in percent.
        lns_max_size_pct: Largest neighbourhood size in percent.
        lns_workers: Restricted MIPs solved at the same time per round.
        mip_emphasis: CPLEX MIP emphasis for restricted MIPs.
        node_selection: CPLEX node selection.
        variable_selection: CPLEX variable selection.
        heuristic_frequency: CPLEX heuristic frequency.
        rins_frequency: CPLEX RINS frequency.
        heuristic_effort: CPLEX heuristic effort.
        submip_node_limit: CPLEX heuristic sub-MIP node limit.
        local_branching: CPLEX local branching heuristic.
        cut_passes_all: Uniform cut aggressiveness or ``cplex_default``.
        qtolin: CPLEX quadratic linearization.
        presolve: CPLEX presolve switch.
        qpmakepsd: CPLEX indefinite-objective repair.
        parallel: Run each seed as a Ray task.
        progress_interval_s: Progress grid interval in seconds; 0 disables it.
        warm_start_file: MIP start file with a value for every variable; required.
        export_solution: Return each seed's final incumbent as MST XML.

    Returns:
        The lns_mip outputs plus portfolio_summary, a JSON object with the
        numbers of assets, periods, lots and copies found in the model.
        A model without the QOBLIB portfolio structure raises ValueError.
    """
    summary = portfolio_structure(read_model(mps_file)).summary
    out = _run_lns_experiment(
        mps_file=mps_file,
        n_seeds=n_seeds,
        n_threads=n_threads,
        parallel=parallel,
        progress_interval_s=progress_interval_s,
        time_limit_s=time_limit_s,
        portfolio=True,
        neighbourhoods=neighbourhoods,
        always_free_regex="",
        subproblem_time_s=lns_subproblem_time_s,
        initial_size_pct=lns_initial_size_pct,
        max_size_pct=lns_max_size_pct,
        workers=lns_workers,
        cut_passes_all=cut_passes_all,
        warm_start_file=warm_start_file,
        export_solution=export_solution,
        controls=_controls(locals()),
    )
    out["portfolio_summary"] = json.dumps(summary, sort_keys=True)
    return out


def _controls(arguments: dict[str, Any]) -> dict[str, Any]:
    """Return the apply_search_parameters keyword arguments from experiment arguments.

    Args:
        arguments: Arguments of an LNS experiment call.

    Returns:
        The search-control arguments that apply_search_parameters accepts.
    """
    keys = (
        "mip_emphasis",
        "node_selection",
        "variable_selection",
        "heuristic_frequency",
        "rins_frequency",
        "heuristic_effort",
        "submip_node_limit",
        "local_branching",
        "qtolin",
        "presolve",
        "qpmakepsd",
    )
    return {key: arguments[key] for key in keys}
