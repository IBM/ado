# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

import logging
import os
import pathlib
import sys
import tempfile
import time
from collections.abc import Callable
from typing import Any, Literal

from ado.modules.actuators.custom_experiments import custom_experiment
from ado.schema.domain import PropertyDomain, VariableTypeEnum
from ado.schema.property import ConstitutiveProperty

logger = logging.getLogger(__name__)

CutPassesAllLevel = Literal["cplex_default", -1, 0, 1, 2, 3]

MpsFile = ConstitutiveProperty(
    identifier="mps_file",
    metadata={
        "description": (
            "Path to the MPS instance file to solve (.mps or .mps.gz). "
            "Example: a MIPLIB benchmark such as bab6.mps.gz."
        )
    },
    propertyDomain=PropertyDomain(
        variableType=VariableTypeEnum.OPEN_CATEGORICAL_VARIABLE_TYPE,
        values=["/path/to/instance.mps.gz"],
    ),
)

NSeeds = ConstitutiveProperty(
    identifier="n_seeds",
    metadata={
        "description": (
            "Number of random seeds to use. CPLEX is run once per seed "
            "with seeds 0, 1, …, n_seeds-1. Output properties are vectors "
            "of length n_seeds, one element per seed run."
        )
    },
    propertyDomain=PropertyDomain(
        variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE,
        domainRange=[1, 100],
        interval=1,
    ),
)

NodeSelection = ConstitutiveProperty(
    identifier="node_selection",
    metadata={
        "description": (
            "CPLEX node selection strategy (CPX_PARAM_NODESEL): "
            "0=depth-first, 1=best-bound (default), "
            "2=best-estimate, 3=best-estimate-alternative."
        )
    },
    propertyDomain=PropertyDomain(
        variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE,
        values=[0, 1, 2, 3],
    ),
)

VariableSelection = ConstitutiveProperty(
    identifier="variable_selection",
    metadata={
        "description": (
            "CPLEX branching variable selection strategy (CPX_PARAM_VARSEL): "
            "-1=minimum infeasibility, 0=automatic (default), "
            "1=maximum infeasibility, 2=pseudo-cost, "
            "3=strong branching, 4=pseudo-reduced-cost."
        )
    },
    propertyDomain=PropertyDomain(
        variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE,
        values=[-1, 0, 1, 2, 3, 4],
    ),
)

HeuristicFrequency = ConstitutiveProperty(
    identifier="heuristic_frequency",
    metadata={
        "description": (
            "CPLEX MIP heuristic application frequency (CPX_PARAM_HEURFREQ): "
            "-1=none, 0=automatic (default), n=apply every n nodes."
        )
    },
    propertyDomain=PropertyDomain(
        variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE,
        values=[-1, 0, 1, 2, 5, 10, 25, 50, 100],
    ),
)

TimeLimit = ConstitutiveProperty(
    identifier="time_limit_s",
    metadata={
        "description": (
            "CPLEX time limit per seed run in seconds (CPX_PARAM_TILIM). "
            "Default is 1e75 (no limit); CPLEX runs until the optimal solution is found. "
            "Any positive value up to and including 1e75 is accepted."
        )
    },
    propertyDomain=PropertyDomain(
        variableType=VariableTypeEnum.CONTINUOUS_VARIABLE_TYPE,
        # Upper bound is strictly above 1e75: float ULP makes (1e75 + 1) == 1e75, which
        # breaks ``value < max(domainRange)`` validation for the default 1e75.
        domainRange=[0, 1e76],
    ),
)

NThreads = ConstitutiveProperty(
    identifier="n_threads",
    metadata={
        "description": (
            "Number of parallel threads for CPLEX B&B (CPX_PARAM_THREADS). "
            "1=single-threaded (fully deterministic), 2/4/8/16=parallel. "
            "With n_threads>1 results may vary across runs even with the same seed."
        )
    },
    propertyDomain=PropertyDomain(
        variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE,
        values=[1, 2, 4, 8, 16],
    ),
)

RinsFrequency = ConstitutiveProperty(
    identifier="rins_frequency",
    metadata={
        "description": (
            "Frequency of RINS (Relaxation Induced Neighborhood Search) heuristic "
            "(CPX_PARAM_RINSHEUR): -1=disabled, 0=automatic, n=apply every n nodes."
        )
    },
    propertyDomain=PropertyDomain(
        variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE,
        values=[-1, 0, 1, 2, 5, 10, 25, 50, 100],
    ),
)

CutPasses = ConstitutiveProperty(
    identifier="cut_passes",
    metadata={
        "description": (
            "Maximum number of cutting-plane passes at the root node "
            "(CPX_PARAM_CUTPASSES): -1=no cuts, 0=automatic, n=at most n passes."
        )
    },
    propertyDomain=PropertyDomain(
        variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE,
        domainRange=[-1, 201],
        interval=1,
    ),
)

CutPassesAll = ConstitutiveProperty(
    identifier="cut_passes_all",
    metadata={
        "description": (
            "Uniform aggressiveness for every CPLEX MIP cut family (interactive "
            "`set mip cuts all …`). Each `parameters.mip.cuts.*` value is set to "
            "this level capped by that family's maximum (-1 off, 0 automatic, "
            "1 moderate, 2 aggressive; some families support 3 very aggressive). "
            "`cplex_default` does not change cut parameters (solver defaults)."
        )
    },
    propertyDomain=PropertyDomain(
        variableType=VariableTypeEnum.CATEGORICAL_VARIABLE_TYPE,
        values=["cplex_default", -1, 0, 1, 2, 3],
    ),
)

MipEmphasis = ConstitutiveProperty(
    identifier="mip_emphasis",
    metadata={
        "description": (
            "MIP optimization emphasis (CPX_PARAM_MIPEMPHASIS / "
            "`set mip emphasis mip`): 0=balanced optimality and feasibility, "
            "1=integer feasibility, 2=optimality, 3=best bound, "
            "4=hidden feasible solutions, 5=heuristic."
        )
    },
    propertyDomain=PropertyDomain(
        variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE,
        values=[0, 1, 2, 3, 4, 5],
    ),
)

Qtolin = ConstitutiveProperty(
    identifier="qtolin",
    metadata={
        "description": (
            "Linearization of quadratic terms in the objective by preprocessing "
            "(CPX_PARAM_QTOLIN / `set preprocessing qtolin`): -1=automatic, "
            "0=keep quadratic terms, 1=linearize quadratic terms."
        )
    },
    propertyDomain=PropertyDomain(
        variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE,
        values=[-1, 0, 1],
    ),
)

Presolve = ConstitutiveProperty(
    identifier="presolve",
    metadata={
        "description": (
            "Presolve switch (CPX_PARAM_PREIND / `set preprocessing presolve`): "
            "0=off, 1=on."
        )
    },
    propertyDomain=PropertyDomain(
        variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE,
        values=[0, 1],
    ),
)

NodeSubalgorithm = ConstitutiveProperty(
    identifier="node_subalgorithm",
    metadata={
        "description": (
            "Algorithm for the continuous relaxation at each branch-and-bound node "
            "(CPX_PARAM_SUBALG / `set mip strategy subalgorithm`): 0=automatic, "
            "1=primal simplex, 2=dual simplex, 3=network simplex, 4=barrier, "
            "5=sifting."
        )
    },
    propertyDomain=PropertyDomain(
        variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE,
        values=[0, 1, 2, 3, 4, 5],
    ),
)

SearchStrategy = ConstitutiveProperty(
    identifier="search_strategy",
    metadata={
        "description": (
            "MIP search method (CPX_PARAM_MIPSEARCH / `set mip strategy search`): "
            "0=automatic, 1=traditional branch and cut, 2=dynamic search."
        )
    },
    propertyDomain=PropertyDomain(
        variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE,
        values=[0, 1, 2],
    ),
)

BestBoundInterval = ConstitutiveProperty(
    identifier="best_bound_interval",
    metadata={
        "description": (
            "Best-bound interval (CPX_PARAM_BBINTERVAL / `set mip strategy "
            "bbinterval`): with best-estimate node selection, select the "
            "best-bound node every n nodes; 0 never selects by best bound. "
            "Default 7."
        )
    },
    propertyDomain=PropertyDomain(
        variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE,
        values=[0, 1, 7, 20],
    ),
)

Symmetry = ConstitutiveProperty(
    identifier="symmetry",
    metadata={
        "description": (
            "Symmetry breaking (CPX_PARAM_SYMMETRY / `set preprocessing "
            "symmetry`): -1=automatic, 0=off, 1 to 5=increasingly aggressive."
        )
    },
    propertyDomain=PropertyDomain(
        variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE,
        values=[-1, 0, 1, 2, 3, 4, 5],
    ),
)

Qpmakepsd = ConstitutiveProperty(
    identifier="qpmakepsd",
    metadata={
        "description": (
            "Indefinite-objective repair in presolve (CPX_PARAM_QPMAKEPSDIND / "
            "`set preprocessing qpmakepsd`): 1=presolve may modify the quadratic "
            "objective of a binary problem to make it positive semi-definite, "
            "0=leave the quadratic objective unchanged. Default 1."
        )
    },
    propertyDomain=PropertyDomain(
        variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE,
        values=[0, 1],
    ),
)

PolishAfter = ConstitutiveProperty(
    identifier="polish_after_s",
    metadata={
        "description": (
            "Seconds after which CPLEX switches from branch and cut to solution "
            "polishing (CPX_PARAM_POLISHAFTERTIME / `set mip polishafter time`). "
            "0 polishes from the start; the default 1e75 never polishes."
        )
    },
    propertyDomain=PropertyDomain(
        variableType=VariableTypeEnum.CONTINUOUS_VARIABLE_TYPE,
        # Upper bound is strictly above 1e75 so that the default 1e75 validates.
        domainRange=[0, 1e76],
    ),
)

LocalBranching = ConstitutiveProperty(
    identifier="local_branching",
    metadata={
        "description": (
            "Local branching heuristic (CPX_PARAM_LBHEUR / `set mip strategy "
            "lbheur`): 0=off (default), 1=search a neighbourhood of the incumbent."
        )
    },
    propertyDomain=PropertyDomain(
        variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE,
        values=[0, 1],
    ),
)

HeuristicEffort = ConstitutiveProperty(
    identifier="heuristic_effort",
    metadata={
        "description": (
            "Effort spent on MIP heuristics relative to CPLEX's default "
            "(CPXPARAM_MIP_Strategy_HeuristicEffort / `set mip strategy "
            "heuristiceffort`): 0 turns heuristics off, 1 is the default, larger "
            "values spend more effort."
        )
    },
    propertyDomain=PropertyDomain(
        variableType=VariableTypeEnum.CONTINUOUS_VARIABLE_TYPE,
        domainRange=[0, 1e76],
    ),
)

SubMipNodeLimit = ConstitutiveProperty(
    identifier="submip_node_limit",
    metadata={
        "description": (
            "Node limit of each sub-MIP solved by RINS, local branching and other "
            "heuristics (CPXPARAM_MIP_SubMIP_NodeLimit / `set mip submip "
            "nodelimit`). Default 500."
        )
    },
    propertyDomain=PropertyDomain(
        variableType=VariableTypeEnum.DISCRETE_VARIABLE_TYPE,
        domainRange=[1, 10000001],
        interval=1,
    ),
)

Parallel = ConstitutiveProperty(
    identifier="parallel",
    metadata={
        "description": (
            "If True, run each of the n_seeds solver instances as a Ray remote task. "
            "If False, run all seeds in serial. Ray failures on individual seeds "
            "produce null metrics and a ray_task_failed solve_status for that seed "
            "without failing the whole measurement (partial-OK policy)."
        )
    },
    propertyDomain=PropertyDomain(
        variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE,
        values=[False, True],
    ),
)

WarmStartFile = ConstitutiveProperty(
    identifier="warm_start_file",
    metadata={
        "description": (
            "Path to a CPLEX MIP-start file (.mst, or .sol with the same XML structure). "
            "Empty string disables warm start. Applied before solve on every seed run. "
            "If the file is missing or unreadable, or CPLEX discards the start "
            "(no feasible solution from the MIP start), the seed fails immediately "
            "with a structured error status "
            "For remote execution, use a bare filename and ship the file via "
            "execution context additionalFiles."
        )
    },
    propertyDomain=PropertyDomain(
        variableType=VariableTypeEnum.OPEN_CATEGORICAL_VARIABLE_TYPE,
        values=["", "/path/to/warm_start.mst"],
    ),
)

ExportSolution = ConstitutiveProperty(
    identifier="export_solution",
    metadata={
        "description": (
            "If True, export the incumbent as MST XML in best_solution_mst. "
            "If False (default), best_solution_mst is still returned but each "
            "seed element is an empty string (no export work, no storage bloat)."
        )
    },
    propertyDomain=PropertyDomain(
        variableType=VariableTypeEnum.BINARY_VARIABLE_TYPE,
        values=[False, True],
    ),
)

ProgressInterval = ConstitutiveProperty(
    identifier="progress_interval_s",
    metadata={
        "description": (
            "Interval in seconds for capturing intermediate MIP progress metrics. "
            "When > 0, a callback records best_objective, best_bound, nodes_explored, "
            "and mip_gap at each interval. Outputs progress_time_grid and aligned "
            "time-series (objective_over_time, etc.). When 0, progress capture is disabled."
        )
    },
    propertyDomain=PropertyDomain(
        variableType=VariableTypeEnum.CONTINUOUS_VARIABLE_TYPE,
        domainRange=[0, 86400],  # 0 = disabled, up to 24h
    ),
)

# Max aggressiveness level per ``parameters.mip.cuts.*`` family (CPLEX 22.1 API).
_MIP_CUT_FAMILY_MAX_LEVEL: dict[str, int] = {
    "bqp": 3,
    "cliques": 3,
    "covers": 3,
    "disjunctive": 3,
    "flowcovers": 2,
    "gomory": 2,
    "gubcovers": 2,
    "implied": 2,
    "liftproj": 3,
    "localimplied": 3,
    "mcfcut": 2,
    "mircut": 2,
    "nodecuts": 3,
    "pathcut": 2,
    "rlt": 3,
    "zerohalfcut": 2,
}


def _apply_cut_passes_all(model: object, level: int) -> None:
    """Set every MIP cut family to ``level``, capped by that family's maximum.

    Args:
        model: The CPLEX model whose cut parameters are set.
        level: The cut aggressiveness level to apply to each cut family.
    """
    cuts = model.parameters.mip.cuts
    for name, max_level in _MIP_CUT_FAMILY_MAX_LEVEL.items():
        capped = min(max(level, -1), max_level)
        getattr(cuts, name).set(capped)


# Sentinel for "no incumbent" from CPLEX (e.g. 1e75).
_NO_INCUMBENT_SENTINEL = 1e70


def _normalize_cplex_value(value: float | None) -> float | None:
    """Return ``None`` when CPLEX uses a large sentinel for a missing value.

    Args:
        value: The value reported by CPLEX, or ``None``.

    Returns:
        ``None`` if the value is ``None`` or its magnitude reaches the
        no-incumbent sentinel, otherwise the value as a float.
    """
    if value is None:
        return None
    if abs(value) >= _NO_INCUMBENT_SENTINEL:
        return None
    return float(value)


def _is_mip_start_rejected_message(message: str) -> bool:
    """Return True if a CPLEX log line means every MIP start was discarded.

    CPLEX emits this after processing starts, e.g.
    ``Warning:  No solution found from 1 MIP starts.``
    Do not match the earlier ``defined no solution`` / repair lines: those can
    precede a successful repair.

    Args:
        message: A line of CPLEX log output.

    Returns:
        True if the message reports that no solution was found from the MIP
        starts, False otherwise.
    """
    return "No solution found from" in message and "MIP start" in message


class _MipStartRejectWatcher:
    """Watch CPLEX streams and terminate the solve if all MIP starts are discarded.

    Args:
        model: The CPLEX model to terminate when all MIP starts are discarded.
    """

    def __init__(self, model: object) -> None:
        self.rejected = False
        self._model = model

    def observe(self, message: str) -> None:
        """Record a discarded MIP start and ask CPLEX to stop.

        Args:
            message: A line of CPLEX output to inspect.
        """
        if self.rejected or not _is_mip_start_rejected_message(message):
            return
        self.rejected = True
        logger.warning("CPLEX discarded all MIP starts; terminating solve")
        terminate = getattr(self._model, "terminate", None)
        if callable(terminate):
            try:
                terminate()
            except Exception:  # noqa: BLE001
                logger.debug("Cplex.terminate() raised", exc_info=True)

    def tee(self, dest: object) -> "_CplexStreamTee":
        """Create a stream that copies to ``dest`` and feeds this watcher.

        Args:
            dest: The stream that receives the copied output.

        Returns:
            A file-like stream that writes to ``dest`` and reports its output
            to this watcher.
        """
        return _CplexStreamTee(dest, self)


class _CplexStreamTee:
    """File-like wrapper that tees CPLEX output and buffers partial lines.

    ``Cplex.set_*_stream`` requires ``write``/``flush``.
      The buffer is needed because CPLEX can split the
      MIP-start reject warning across multiple writes.

    Args:
        dest: The stream that receives the written output.
        watcher: The watcher that is fed the buffered output.
    """

    def __init__(self, dest: object, watcher: _MipStartRejectWatcher) -> None:
        self._dest = dest
        self._watcher = watcher
        self._buf = ""

    def write(self, data: str) -> int:
        """Write ``data`` to the underlying stream and inspect it for reject messages.

        Args:
            data: The text written by CPLEX.

        Returns:
            The number of characters in ``data``, or 0 if ``data`` is empty.
        """
        if not data:
            return 0
        write = getattr(self._dest, "write", None)
        if callable(write):
            write(data)
        self._buf += data
        if _is_mip_start_rejected_message(self._buf):
            self._watcher.observe(self._buf)
            self._buf = ""
        elif "\n" in self._buf:
            self._buf = self._buf.rsplit("\n", 1)[-1]
        return len(data)

    def flush(self) -> None:
        """Flush the underlying stream and inspect any remaining buffered text."""
        if self._buf:
            self._watcher.observe(self._buf)
        flush = getattr(self._dest, "flush", None)
        if callable(flush):
            flush()


def _load_warm_start(model: object, warm_start_file: str) -> str | None:
    """Load a MIP start from disk.

    Args:
        model: The CPLEX model that receives the MIP start.
        warm_start_file: Path to the MIP start file; empty to skip loading.

    Returns:
        ``None`` if no file is given or the MIP start was loaded, otherwise an
        error status string describing why the file is missing or unreadable.
    """
    if not warm_start_file:
        return None
    if not pathlib.Path(warm_start_file).is_file():
        return f"warm_start_file_not_found: {warm_start_file}"
    try:
        model.MIP_starts.read(warm_start_file)
        model.parameters.advance.set(1)
    except Exception as exc:  # noqa: BLE001
        return f"warm_start_read_error: {exc}"
    return None


def _export_incumbent_mst(model: object, objective_value: float | None) -> str:
    """Export the incumbent as warm-start-ready MST XML, with SOL fallback.

    Args:
        model: The solved CPLEX model holding the incumbent.
        objective_value: The incumbent objective value, or ``None`` if there is none.

    Returns:
        The MST XML text of the incumbent, or the SOL text if the MST export
        fails. An empty string if there is no incumbent or both exports fail.
    """
    import cplex

    if _normalize_cplex_value(objective_value) is None:
        return ""

    try:
        values = model.solution.get_values()
    except cplex.exceptions.CplexSolverError:
        return ""

    if not values:
        return ""

    try:
        model.MIP_starts.delete()
        model.MIP_starts.add(values)
        with tempfile.NamedTemporaryFile(suffix=".mst", delete=False) as handle:
            temp_path = handle.name
        try:
            model.MIP_starts.write(temp_path)
            return pathlib.Path(temp_path).read_text(encoding="utf-8")
        finally:
            os.unlink(temp_path)
    except Exception:  # noqa: BLE001
        logger.debug("MST export failed; falling back to SOL format", exc_info=True)

    try:
        with tempfile.NamedTemporaryFile(suffix=".sol", delete=False) as handle:
            temp_path = handle.name
        try:
            model.solution.write(temp_path)
            return pathlib.Path(temp_path).read_text(encoding="utf-8")
        finally:
            os.unlink(temp_path)
    except Exception:  # noqa: BLE001
        logger.debug("SOL export fallback failed", exc_info=True)
        return ""


def _structured_seed_failure(
    *,
    solve_status: str,
    solve_time: float | None = None,
    progress_samples: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a single-seed result dict for a failed or aborted run.

    Numeric metrics are ``None`` so aggregations such as ``solve_times-mean``
    ignore the seed instead of treating a crash as a zero-second solve.

    Args:
        solve_status: Status string describing why the seed failed or was aborted.
        solve_time: Elapsed solve time in seconds, or ``None`` if unknown.
        progress_samples: Progress samples recorded before the failure, if any.

    Returns:
        A single-seed result dictionary with the given solve status, solve time
        and progress samples, an empty ``best_solution_mst``, and ``None`` for
        the objective value, best bound, MIP gap and nodes explored.
    """
    return {
        "solve_time_s": solve_time,
        "objective_value": None,
        "best_bound": None,
        "mip_gap": None,
        "nodes_explored": None,
        "solve_status": solve_status,
        "best_solution_mst": "",
        "progress_samples": progress_samples or [],
    }


def _make_progress_callback(
    interval_seconds: float,
    samples: list[dict[str, Any]],
    abort_if: Callable[[], bool] | None = None,
) -> type:
    """Create a MIPInfoCallback that records progress and can abort the solve.

    Args:
        interval_seconds: Sample period. ``<= 0`` disables progress sampling.
        samples: List appended with progress dictionaries.
        abort_if: If provided and returns True, abort the current solve. Used to
            stop quickly when CPLEX has discarded every MIP start.

    Returns:
        The callback class, ready to be registered with a CPLEX instance.
    """
    import cplex

    class ProgressCallbackImpl(cplex.callbacks.MIPInfoCallback):
        def __init__(self, env: object) -> None:
            super().__init__(env)
            self._interval = interval_seconds
            self._samples = samples
            self._last_t: float | None = None
            self._abort_if = abort_if

        def __call__(self) -> None:
            if self._abort_if is not None and self._abort_if():
                self.abort()
                return
            if self._interval <= 0:
                return
            t = self.get_time() - self.get_start_time()
            if self._last_t is None or t >= self._last_t + self._interval:
                self._last_t = t
                best_obj = self.get_incumbent_objective_value()
                best_bound = self.get_best_objective_value()
                nodes = self.get_num_nodes()
                if abs(best_obj) >= _NO_INCUMBENT_SENTINEL:
                    best_obj = None
                if abs(best_bound) >= _NO_INCUMBENT_SENTINEL:
                    best_bound = None
                if best_obj is not None and best_bound is not None and best_obj != 0:
                    gap = abs(best_bound - best_obj) / abs(best_obj)
                else:
                    gap = None
                self._samples.append(
                    {
                        "elapsed": t,
                        "best_objective": best_obj,
                        "best_bound": best_bound,
                        "nodes_explored": nodes,
                        "mip_gap": gap,
                    }
                )

    return ProgressCallbackImpl


def _align_to_grid(
    samples: list[dict[str, Any]],
    time_grid: list[float],
) -> dict[str, list[float | None]]:
    """Forward-fill samples onto a fixed time grid.

    For each grid point t, use the last sample with elapsed <= t.

    Args:
        samples: Progress samples ordered by ``elapsed`` time.
        time_grid: Grid times, in seconds, onto which samples are aligned.

    Returns:
        Dictionary mapping each metric name to a list of values, one per grid
        point.
    """
    aligned: dict[str, list[float | None]] = {
        "best_objective": [],
        "best_bound": [],
        "nodes_explored": [],
        "mip_gap": [],
    }
    sample_idx = 0
    last: dict[str, float | None] = {
        "best_objective": None,
        "best_bound": None,
        "nodes_explored": None,
        "mip_gap": None,
    }
    for t in time_grid:
        while sample_idx < len(samples) and samples[sample_idx]["elapsed"] <= t:
            s = samples[sample_idx]
            # None means "not updated at this sample"; forward-fill prior values.
            if s["best_objective"] is not None:
                last["best_objective"] = s["best_objective"]
            if s["best_bound"] is not None:
                last["best_bound"] = s["best_bound"]
            nodes = s["nodes_explored"]
            if nodes is not None:
                last["nodes_explored"] = float(nodes)
            if s["mip_gap"] is not None:
                last["mip_gap"] = s["mip_gap"]
            sample_idx += 1
        aligned["best_objective"].append(last["best_objective"])
        aligned["best_bound"].append(last["best_bound"])
        aligned["nodes_explored"].append(last["nodes_explored"])
        aligned["mip_gap"].append(last["mip_gap"])
    return aligned


def _build_time_grid(
    interval_s: float,
    time_limit_s: float,
    max_elapsed: float,
) -> list[float]:
    """Build uniform grid ``[0, interval_s, 2*interval_s, ...]`` covering all samples.

    ``max_elapsed`` is the latest ``elapsed`` among callbacks and the post-solve
    terminal row (per ``solve_mip``). The grid must reach at least ``max_elapsed``
    on its last point; otherwise ``_align_to_grid`` would never apply samples with
    ``elapsed`` between the previous multiple of ``interval_s`` and ``max_elapsed``.

    When ``time_limit_s`` is finite, the initial cap is at least the limit and at
    least ``max_elapsed`` (handles small overrun past ``TILIM``).

    Args:
        interval_s: Spacing between grid points, in seconds.
        time_limit_s: Solve time limit in seconds; very large values mean no limit.
        max_elapsed: Latest ``elapsed`` time among the recorded samples.

    Returns:
        The list of grid times, or an empty list if ``interval_s`` is not
        positive.
    """
    if interval_s <= 0:
        return []
    cap = float(time_limit_s) if time_limit_s < 1e70 else float(max_elapsed)
    cap = max(cap, float(max_elapsed))
    grid: list[float] = []
    t = 0.0
    # 1e-9 is added to avoid issues with rounding errors when
    # accumulating t+interval_s
    # e.g. 0.2+0.1 in python is not 0.3
    while t <= cap + 1e-9:
        grid.append(t)
        t += interval_s
    while grid and grid[-1] + 1e-9 < float(max_elapsed):
        grid.append(grid[-1] + interval_s)
    return grid


def _append_terminal_progress_sample(
    *,
    model: object,
    progress_samples: list[dict[str, Any]],
    solve_time: float,
    objective_value: float | None,
    mip_gap: float | None,
    nodes_explored: int,
) -> None:
    """Append one sample at solve end so the aligned grid includes the final MIP state.

    Periodic MIPInfoCallback samples can omit the last jump to optimality if the
    solver finishes between two callback ticks.  This terminal sample ensures
    the aligned grid always reflects the final incumbent and best bound.

    Best bound selection:
    - ``mip_gap == 0`` (proven optimal): best bound converges to ``objective_value``.
    - Otherwise, when CPLEX reports a MIP gap: the post-solve best bound from
      ``solution.MIP.get_best_objective()``, which is the final dual bound for
      time-limited solves and for solves stopped at the gap tolerance.
    - When no post-solve bound is available: forward-fill the last
      callback-recorded bound.

    Args:
        model: The solved CPLEX model queried for the post-solve best bound.
        progress_samples: Progress samples list the terminal sample is appended to.
        solve_time: Total solve time in seconds, used as the sample's elapsed time.
        objective_value: Final incumbent objective value, or ``None`` if none.
        mip_gap: Final relative MIP gap, or ``None`` if unavailable.
        nodes_explored: Total number of branch-and-bound nodes explored.
    """
    if mip_gap is not None and mip_gap == 0.0 and objective_value is not None:
        best_bound: float | None = objective_value
    else:
        best_bound = None
        if mip_gap is not None:
            import cplex

            try:
                api_bound = float(model.solution.MIP.get_best_objective())
                if abs(api_bound) < _NO_INCUMBENT_SENTINEL:
                    best_bound = api_bound
            except (
                cplex.exceptions.CplexSolverError,
                AttributeError,
                TypeError,
                ValueError,
            ):
                pass
        if best_bound is None:
            for prev in reversed(progress_samples):
                prev_bound = prev.get("best_bound")
                if prev_bound is not None:
                    best_bound = prev_bound
                    break

    progress_samples.append(
        {
            "elapsed": float(solve_time),
            "best_objective": objective_value,
            "best_bound": best_bound,
            "nodes_explored": nodes_explored,
            "mip_gap": mip_gap,
        }
    )


def estimate_mip_memory_bytes(mps_file_path: str) -> int:
    """Estimate the Ray memory resource request for a single CPLEX seed task.

    Uses a power-law formula to scale the estimate with MPS file size while
    dampening growth for large instances.  The result is used both as the Ray
    task memory reservation and as the basis for the CPLEX WorkMem limit.

    Formula:
        estimated_peak_gb = floor_gb + (file_size_mb ** 0.75) * 0.5
        total_requested_gb = estimated_peak_gb * 1.20  (20% OS/Python headroom)

    The exponent 0.75 reflects that peak B&B memory grows sub-linearly with
    model size: larger models have deeper trees but also more pruning.  The
    floor of 4 GB covers solver initialisation overhead for trivial instances.

    Args:
        mps_file_path: Path to the MPS/LP instance file.

    Returns:
        Memory request in bytes for ``ray.remote(memory=...)``.
    """
    import os

    file_size_bytes = os.path.getsize(mps_file_path)
    file_size_mb = file_size_bytes / (1024**2)
    floor_gb = 4.0
    scale_factor = 0.5
    exponent = 0.75
    estimated_peak_gb = floor_gb + (file_size_mb**exponent) * scale_factor
    total_requested_gb = estimated_peak_gb * 1.20
    return int(total_requested_gb * (1024**3))


def _collect_parallel_seed_results(
    refs: list[object],
) -> list[dict[str, Any]]:
    """Collect per-seed Ray task results with partial-OK failure handling.

    If an individual seed task fails (for example runtime environment setup on a
    worker node), a structured failure entry is returned for that seed index and
    collection continues for the remaining refs.

    Args:
        refs: Ray object refs returned by ``remote_fn.remote(seed)``.

    Returns:
        One single-seed result dict per ref, in seed order.
    """
    import ray

    results: list[dict[str, Any]] = []
    for seed_index, ref in enumerate(refs):
        try:
            results.append(ray.get(ref))
        except Exception as exc:  # noqa: PERF203
            logger.warning("Ray seed task %d failed: %s", seed_index, exc)
            results.append(
                _structured_seed_failure(
                    solve_status=f"ray_task_failed: {exc}",
                )
            )
    return results


def apply_search_parameters(
    model: object,
    *,
    seed: int,
    n_threads: int,
    mip_emphasis: int = 0,
    node_selection: int = 1,
    variable_selection: int = 0,
    heuristic_frequency: int = 0,
    rins_frequency: int = 0,
    cut_passes: int = 0,
    qtolin: int = -1,
    presolve: int = 1,
    node_subalgorithm: int = 0,
    search_strategy: int = 0,
    best_bound_interval: int = 7,
    symmetry: int = -1,
    qpmakepsd: int = 1,
    polish_after_s: float = 1e75,
    local_branching: int = 0,
    heuristic_effort: float = 1.0,
    submip_node_limit: int = 500,
) -> None:
    """Set the random seed, thread count and MIP search parameters on a CPLEX model.

    Args:
        model: CPLEX model.
        seed: CPLEX random seed (CPX_PARAM_RANDOMSEED).
        n_threads: Number of threads (CPX_PARAM_THREADS).
        mip_emphasis: MIP emphasis (CPX_PARAM_MIPEMPHASIS).
        node_selection: Node selection strategy (CPX_PARAM_NODESEL).
        variable_selection: Variable selection strategy (CPX_PARAM_VARSEL).
        heuristic_frequency: Heuristic frequency (CPX_PARAM_HEURFREQ).
        rins_frequency: RINS frequency (CPX_PARAM_RINSHEUR).
        cut_passes: Root cutting-plane passes (CPX_PARAM_CUTPASSES).
        qtolin: Quadratic-term linearization (CPX_PARAM_QTOLIN).
        presolve: Presolve switch (CPX_PARAM_PREIND).
        node_subalgorithm: Node relaxation algorithm (CPX_PARAM_SUBALG).
        search_strategy: MIP search method (CPX_PARAM_MIPSEARCH).
        best_bound_interval: Best-bound interval (CPX_PARAM_BBINTERVAL).
        symmetry: Symmetry breaking (CPX_PARAM_SYMMETRY).
        qpmakepsd: Indefinite-objective repair (CPX_PARAM_QPMAKEPSDIND).
        polish_after_s: Seconds after which CPLEX starts solution polishing (CPX_PARAM_POLISHAFTERTIME).
        local_branching: Local branching heuristic (CPX_PARAM_LBHEUR).
        heuristic_effort: Heuristic effort (CPXPARAM_MIP_Strategy_HeuristicEffort).
        submip_node_limit: Heuristic sub-MIP node limit (CPXPARAM_MIP_SubMIP_NodeLimit).
    """
    model.parameters.randomseed.set(seed)
    model.parameters.threads.set(n_threads)
    model.parameters.emphasis.mip.set(mip_emphasis)
    model.parameters.mip.strategy.nodeselect.set(node_selection)
    model.parameters.mip.strategy.variableselect.set(variable_selection)
    model.parameters.mip.strategy.heuristicfreq.set(heuristic_frequency)
    model.parameters.mip.strategy.rinsheur.set(rins_frequency)
    model.parameters.mip.limits.cutpasses.set(cut_passes)
    model.parameters.preprocessing.qtolin.set(qtolin)
    model.parameters.preprocessing.presolve.set(presolve)
    model.parameters.mip.strategy.subalgorithm.set(node_subalgorithm)
    model.parameters.mip.strategy.search.set(search_strategy)
    model.parameters.mip.strategy.bbinterval.set(best_bound_interval)
    model.parameters.preprocessing.symmetry.set(symmetry)
    model.parameters.preprocessing.qpmakepsd.set(qpmakepsd)
    model.parameters.mip.polishafter.time.set(polish_after_s)
    model.parameters.mip.strategy.lbheur.set(local_branching)
    model.parameters.mip.strategy.heuristiceffort.set(heuristic_effort)
    model.parameters.mip.submip.nodelimit.set(submip_node_limit)


def _run_single_seed(
    *,
    mps_file: str,
    seed: int,
    seed_index: int,
    n_seeds: int,
    node_selection: int,
    variable_selection: int,
    heuristic_frequency: int,
    time_limit_s: float,
    n_threads: int,
    rins_frequency: int,
    cut_passes: int,
    cut_passes_all: CutPassesAllLevel = "cplex_default",
    mip_emphasis: int = 0,
    qtolin: int = -1,
    presolve: int = 1,
    node_subalgorithm: int = 0,
    search_strategy: int = 0,
    best_bound_interval: int = 7,
    symmetry: int = -1,
    qpmakepsd: int = 1,
    polish_after_s: float = 1e75,
    local_branching: int = 0,
    heuristic_effort: float = 1.0,
    submip_node_limit: int = 500,
    progress_interval_s: float = 0,
    workmem_mb: int = 0,
    warm_start_file: str = "",
    export_solution: bool = False,
) -> dict[str, Any]:
    """Run CPLEX on a single MPS instance with the given random seed and parameters.

    Args:
        mps_file: Path to the MPS instance file.
        seed: CPLEX random seed (CPX_PARAM_RANDOMSEED).
        seed_index: Index of this seed (0-based) for logging.
        n_seeds: Total number of seeds for logging.
        node_selection: Node selection strategy (CPX_PARAM_NODESEL).
        variable_selection: Variable selection strategy (CPX_PARAM_VARSEL).
        heuristic_frequency: Heuristic frequency (CPX_PARAM_HEURFREQ).
        time_limit_s: Time limit in seconds (CPX_PARAM_TILIM).
        n_threads: Number of parallel B&B threads (CPX_PARAM_THREADS).
        rins_frequency: RINS heuristic frequency (CPX_PARAM_RINSHEUR). -1=disabled,
            0=automatic, n=apply every n nodes.
        cut_passes: Max cutting-plane passes at root (CPX_PARAM_CUTPASSES).
            -1=no cuts, 0=automatic, n=at most n passes.
        cut_passes_all: Uniform MIP cut aggressiveness for all families, capped
            per family, or ``cplex_default`` to leave CPLEX defaults unchanged.
        mip_emphasis: MIP emphasis (CPX_PARAM_MIPEMPHASIS): 0-5, see property
            metadata; default 0 matches CPLEX balanced emphasis.
        qtolin: Quadratic-term linearization (CPX_PARAM_QTOLIN): -1 automatic,
            0 keep quadratic terms, 1 linearize.
        presolve: Presolve switch (CPX_PARAM_PREIND): 0 off, 1 on.
        node_subalgorithm: Node relaxation algorithm (CPX_PARAM_SUBALG): 0 automatic,
            1 primal, 2 dual, 3 network, 4 barrier, 5 sifting.
        search_strategy: MIP search method (CPX_PARAM_MIPSEARCH): 0 automatic,
            1 traditional, 2 dynamic.
        best_bound_interval: Best-bound interval (CPX_PARAM_BBINTERVAL).
        symmetry: Symmetry breaking (CPX_PARAM_SYMMETRY): -1 automatic, 0 off,
            1 to 5 increasingly aggressive.
        qpmakepsd: Indefinite-objective repair (CPX_PARAM_QPMAKEPSDIND): 1 presolve
            may modify the quadratic objective to make it PSD, 0 leave it unchanged.
        polish_after_s: Seconds after which CPLEX starts solution polishing
            (CPX_PARAM_POLISHAFTERTIME); 1e75 never polishes.
        local_branching: Local branching heuristic (CPX_PARAM_LBHEUR): 0 off, 1 on.
        heuristic_effort: Heuristic effort multiplier
            (CPXPARAM_MIP_Strategy_HeuristicEffort); 1.0 is the CPLEX default.
        submip_node_limit: Node limit of each heuristic sub-MIP
            (CPXPARAM_MIP_SubMIP_NodeLimit).
        progress_interval_s: If > 0, capture progress at this interval (seconds).
        workmem_mb: When > 0, sets CPLEX WorkMem (CPX_PARAM_WORKMEM) to this
            value in MB and enables compressed on-disk node files
            (CPX_PARAM_NODEFILEIND=3) so the solver spills to disk rather than
            crashing OOM.  Should be ~80% of the Ray task memory reservation.
        warm_start_file: Optional CPLEX MIP-start file path; empty disables warm
            start. If CPLEX discards the start, the seed fails immediately.
        export_solution: If True, populate best_solution_mst with MST XML.

    Returns:
        Dictionary with keys: solve_time_s, objective_value, best_bound, mip_gap,
        nodes_explored, solve_status, best_solution_mst, and progress_samples when
        progress_interval_s > 0.

    Raises:
        cplex.exceptions.CplexSolverError: If CPLEX limits are exceeded.
    """
    import cplex

    solver_n = seed_index + 1
    logger.info("Start solver %d of %d", solver_n, n_seeds)

    model = cplex.Cplex()
    reject_watcher: _MipStartRejectWatcher | None = None
    log_stream: object = sys.stdout
    warn_stream: object = sys.stderr
    if warm_start_file:
        reject_watcher = _MipStartRejectWatcher(model)
        log_stream = reject_watcher.tee(sys.stdout)
        warn_stream = reject_watcher.tee(sys.stderr)
    model.set_log_stream(log_stream)
    model.set_error_stream(warn_stream)
    model.set_warning_stream(warn_stream)
    model.set_results_stream(log_stream)

    model.read(mps_file)
    warm_start_error = _load_warm_start(model, warm_start_file)
    if warm_start_error is not None:
        logger.warning(
            "Warm start failed on seed %d: %s",
            seed,
            warm_start_error,
        )
        logger.info("End solver %d of %d", solver_n, n_seeds)
        return _structured_seed_failure(
            solve_status=warm_start_error,
        )

    apply_search_parameters(
        model,
        seed=seed,
        n_threads=n_threads,
        mip_emphasis=mip_emphasis,
        node_selection=node_selection,
        variable_selection=variable_selection,
        heuristic_frequency=heuristic_frequency,
        rins_frequency=rins_frequency,
        cut_passes=cut_passes,
        qtolin=qtolin,
        presolve=presolve,
        node_subalgorithm=node_subalgorithm,
        search_strategy=search_strategy,
        best_bound_interval=best_bound_interval,
        symmetry=symmetry,
        qpmakepsd=qpmakepsd,
        polish_after_s=polish_after_s,
        local_branching=local_branching,
        heuristic_effort=heuristic_effort,
        submip_node_limit=submip_node_limit,
    )
    model.parameters.timelimit.set(time_limit_s)
    model.parameters.mip.display.set(4)
    model.parameters.mip.interval.set(100)
    if workmem_mb > 0:
        model.parameters.workmem.set(float(workmem_mb))
        model.parameters.mip.strategy.file.set(3)
    if cut_passes_all != "cplex_default":
        _apply_cut_passes_all(model, int(cut_passes_all))

    progress_samples: list[dict[str, Any]] = []
    abort_if: Callable[[], bool] | None = (
        (lambda: reject_watcher.rejected) if reject_watcher is not None else None
    )
    if progress_interval_s > 0 or abort_if is not None:
        model.register_callback(
            _make_progress_callback(
                progress_interval_s,
                progress_samples,
                abort_if=abort_if,
            )
        )

    logger.debug(
        "Solving %s with seed=%d, n_threads=%d, node_selection=%d, "
        "variable_selection=%d, heuristic_frequency=%d, rins_frequency=%d, "
        "cut_passes=%d, cut_passes_all=%r, mip_emphasis=%d, qtolin=%d, "
        "presolve=%d, node_subalgorithm=%d, search_strategy=%d, "
        "best_bound_interval=%d, symmetry=%d, qpmakepsd=%d, polish_after_s=%.1g, "
        "local_branching=%d, heuristic_effort=%.3g, submip_node_limit=%d, "
        "time_limit_s=%.1g",
        mps_file,
        seed,
        n_threads,
        node_selection,
        variable_selection,
        heuristic_frequency,
        rins_frequency,
        cut_passes,
        cut_passes_all,
        mip_emphasis,
        qtolin,
        presolve,
        node_subalgorithm,
        search_strategy,
        best_bound_interval,
        symmetry,
        qpmakepsd,
        polish_after_s,
        local_branching,
        heuristic_effort,
        submip_node_limit,
        time_limit_s,
    )

    def _rejected_warm_start_result() -> dict[str, Any]:
        logger.warning(
            "Warm start rejected on seed %d: %s",
            seed,
            warm_start_file,
        )
        logger.info("End solver %d of %d", solver_n, n_seeds)
        return _structured_seed_failure(
            solve_status=f"warm_start_rejected: {warm_start_file}",
        )

    t0 = time.perf_counter()
    try:
        model.solve()
    except cplex.exceptions.CplexSolverError as exc:
        if reject_watcher is not None and reject_watcher.rejected:
            return _rejected_warm_start_result()
        # CPLEX error 1016 (CPXERR_RESTRICTED_VERSION) is the community-edition
        # size limit. Re-raise so the framework produces InvalidMeasurementResult,
        # preventing memoization from reusing this failed result.
        error_code = (
            exc.args[2] if len(exc.args) > 2 else getattr(exc, "error_code", None)
        )
        if error_code == 1016:  # CPXERR_RESTRICTED_VERSION
            logger.warning(
                "CPLEX Community Edition limits exceeded on seed %d: %s", seed, exc
            )
            raise
        # For other CPLEX errors, return a structured result. Solve time is None
        # so a crash is not treated as a fast solve by min(solve_times-mean).
        status = f"cplex_error_{error_code}" if error_code else f"cplex_error: {exc}"
        logger.warning("CPLEX solver error on seed %d: %s", seed, exc)
        logger.info("End solver %d of %d", solver_n, n_seeds)
        return _structured_seed_failure(
            solve_status=status,
        )
    if reject_watcher is not None and reject_watcher.rejected:
        return _rejected_warm_start_result()
    solve_time = time.perf_counter() - t0

    status = model.solution.get_status_string()
    nodes = model.solution.progress.get_num_nodes_processed()

    try:
        obj = _normalize_cplex_value(model.solution.get_objective_value())
    except cplex.exceptions.CplexSolverError:
        obj = None

    try:
        gap = model.solution.MIP.get_mip_relative_gap()
    except cplex.exceptions.CplexSolverError:
        gap = None

    best_solution_mst = _export_incumbent_mst(model, obj) if export_solution else ""

    logger.debug(
        "Seed %d finished: status=%s, time=%.2fs, obj=%s, gap=%s, nodes=%d",
        seed,
        status,
        solve_time,
        obj,
        gap,
        nodes,
    )

    logger.info("End solver %d of %d", solver_n, n_seeds)

    # Always append the terminal sample.  When progress_interval_s > 0 it is
    # included in time-series alignment; in all cases it is the canonical source
    # for the per-seed best_bound that populates best_bounds.
    _append_terminal_progress_sample(
        model=model,
        progress_samples=progress_samples,
        solve_time=solve_time,
        objective_value=obj,
        mip_gap=gap,
        nodes_explored=nodes,
    )

    # Per-seed best_bound: last non-None best_bound in progress_samples.
    # The terminal sample holds objective_value at optimality (mip_gap == 0),
    # CPLEX's final best bound otherwise, and the last callback-recorded bound
    # when CPLEX reports none.
    best_bound: float | None = None
    for prev in reversed(progress_samples):
        if prev.get("best_bound") is not None:
            best_bound = prev["best_bound"]
            break

    return {
        "solve_time_s": solve_time,
        "objective_value": obj,
        "best_bound": best_bound,
        "mip_gap": gap,
        "nodes_explored": nodes,
        "solve_status": status,
        "best_solution_mst": best_solution_mst,
        "progress_samples": progress_samples,
    }


@custom_experiment(
    required_properties=[MpsFile],
    optional_properties=[
        NSeeds,
        NodeSelection,
        VariableSelection,
        HeuristicFrequency,
        TimeLimit,
        NThreads,
        RinsFrequency,
        CutPasses,
        CutPassesAll,
        MipEmphasis,
        Qtolin,
        Presolve,
        NodeSubalgorithm,
        SearchStrategy,
        BestBoundInterval,
        Symmetry,
        Qpmakepsd,
        PolishAfter,
        LocalBranching,
        HeuristicEffort,
        SubMipNodeLimit,
        Parallel,
        ProgressInterval,
        WarmStartFile,
        ExportSolution,
    ],
    output_property_identifiers=[
        "solve_times",
        "objective_values",
        "mip_gaps",
        "nodes_explored",
        "solve_statuses",
        "best_bounds",
        "best_solution_mst",
        "progress_time_grid",
        "objective_over_time",
        "best_bound_over_time",
        "nodes_explored_over_time",
        "mip_gap_over_time",
    ],
    metadata={
        "description": (
            "Solves a MIP instance with CPLEX across N random seeds and reports "
            "vectors of performance metrics. Each output property is a list of "
            "length n_seeds, capturing solve time, objective value, MIP gap, "
            "nodes explored, solver status, and best bound per seed. This enables "
            "analysis of both parameter effects and seed-induced variability."
        )
    },
    parameterization={},
    version="0.2.0",
)
def solve_mip(
    mps_file: str,
    n_seeds: int = 5,
    node_selection: int = 1,
    variable_selection: int = 0,
    heuristic_frequency: int = 0,
    time_limit_s: float = 1e75,
    n_threads: int = 1,
    rins_frequency: int = 0,
    cut_passes: int = 0,
    cut_passes_all: CutPassesAllLevel = "cplex_default",
    mip_emphasis: int = 0,
    qtolin: int = -1,
    presolve: int = 1,
    node_subalgorithm: int = 0,
    search_strategy: int = 0,
    best_bound_interval: int = 7,
    symmetry: int = -1,
    qpmakepsd: int = 1,
    polish_after_s: float = 1e75,
    local_branching: int = 0,
    heuristic_effort: float = 1.0,
    submip_node_limit: int = 500,
    parallel: bool = True,
    progress_interval_s: float = 0,
    warm_start_file: str = "",
    export_solution: bool = False,
) -> dict[str, list]:
    """Solve a MIP instance with CPLEX across multiple random seeds.

    Args:
        mps_file: Path to the MPS instance file (.mps or .mps.gz).
        n_seeds: Number of random seeds to use (seeds 0 to n_seeds-1).
        node_selection: CPLEX node selection strategy (CPX_PARAM_NODESEL).
        variable_selection: CPLEX variable selection strategy (CPX_PARAM_VARSEL).
        heuristic_frequency: CPLEX heuristic frequency (CPX_PARAM_HEURFREQ).
        time_limit_s: CPLEX time limit per seed run in seconds. Default 1e75 means
            no practical limit; CPLEX runs until the optimal solution is found.
        n_threads: Number of parallel B&B threads (CPX_PARAM_THREADS). Default 1.
            Allowed values are 1, 2, 4, 8, and 16.
            ensures fully deterministic execution.
        rins_frequency: RINS heuristic frequency (CPX_PARAM_RINSHEUR). -1=disabled,
            0=automatic, n=apply every n nodes.
        cut_passes: Max cutting-plane passes at root (CPX_PARAM_CUTPASSES).
            -1=no cuts, 0=automatic, n=at most n passes.
        cut_passes_all: Same aggressiveness for all ``mip.cuts`` families, capped
            per family; ``cplex_default`` leaves CPLEX defaults unchanged.
        mip_emphasis: CPLEX MIP emphasis (0=balanced through 5=heuristic); default 0.
        qtolin: CPLEX quadratic-term linearization (CPX_PARAM_QTOLIN): -1 automatic
            (default), 0 keep quadratic terms, 1 linearize.
        presolve: CPLEX presolve switch (CPX_PARAM_PREIND): 0 off, 1 on (default).
        node_subalgorithm: CPLEX node relaxation algorithm (CPX_PARAM_SUBALG):
            0 automatic (default), 1 primal, 2 dual, 3 network, 4 barrier, 5 sifting.
        search_strategy: CPLEX MIP search method (CPX_PARAM_MIPSEARCH):
            0 automatic (default), 1 traditional, 2 dynamic.
        best_bound_interval: CPLEX best-bound interval (CPX_PARAM_BBINTERVAL);
            default 7.
        symmetry: CPLEX symmetry breaking (CPX_PARAM_SYMMETRY): -1 automatic
            (default), 0 off, 1 to 5 increasingly aggressive.
        qpmakepsd: CPLEX indefinite-objective repair in presolve
            (CPX_PARAM_QPMAKEPSDIND): 1 (default) presolve may modify the
            quadratic objective to make it PSD, 0 leave it unchanged.
        polish_after_s: Seconds after which CPLEX starts solution polishing
            (CPX_PARAM_POLISHAFTERTIME); 0 polishes from the start, 1e75 (default)
            never polishes.
        local_branching: CPLEX local branching heuristic (CPX_PARAM_LBHEUR): 0 off
            (default), 1 on.
        heuristic_effort: CPLEX heuristic effort multiplier
            (CPXPARAM_MIP_Strategy_HeuristicEffort); 0 off, 1.0 (default) standard.
        submip_node_limit: Node limit of each heuristic sub-MIP
            (CPXPARAM_MIP_SubMIP_NodeLimit); default 500.
        parallel: If True, run each seed as a Ray remote task (requires ray_remote).
            If False, run seeds in serial. With parallel=True, Ray task failures on
            individual seeds are recorded as ``ray_task_failed: ...`` in
            solve_statuses with null metrics for that seed; successful seeds are
            still returned (partial-OK policy).
        progress_interval_s: If > 0, capture intermediate progress at this interval
            (seconds). Outputs progress_time_grid and aligned time-series.
        warm_start_file: Optional CPLEX MIP-start file applied before each seed
            solve. Missing, unreadable, or discarded starts fail that seed
            immediately (``warm_start_file_not_found``, ``warm_start_read_error``,
            or ``warm_start_rejected``) instead of running to ``time_limit_s``.
        export_solution: If True, populate best_solution_mst with MST XML per seed.

    Returns:
        Dictionary with vector-valued outputs (one element per seed):
        - solve_times: Wall-clock solve times in seconds.
        - objective_values: Best objective values found.
        - best_bounds: Final MIP best bounds per seed.
        - best_solution_mst: MST XML strings for warm-start round-trip, or ``""``.
        - mip_gaps: Final relative MIP gaps.
        - nodes_explored: B&B nodes processed.
        - solve_statuses: CPLEX status strings.
        When progress_interval_s > 0, also:
        - progress_time_grid: Shared time points (seconds).
        - objective_over_time, best_bound_over_time, nodes_explored_over_time,
          mip_gap_over_time: list[list] of aligned values [seed][time_idx].
          A terminal sample at solve completion is appended so forward-filled
          grid values can reflect the final incumbent and best bound, not only
          the last periodic callback.

    Raises:
        ValueError: If parallel is True but Ray is not initialized.
    """
    import ray

    mem_bytes = estimate_mip_memory_bytes(mps_file)
    # 80% of the Ray task reservation: CPLEX WorkMem budget in MB, leaving 20%
    # headroom for the Python interpreter and Ray worker overhead.
    workmem_mb = int(mem_bytes / (1024**2) * 0.80)

    def _run_one(seed: int) -> dict[str, Any]:
        return _run_single_seed(
            mps_file=mps_file,
            seed=seed,
            seed_index=seed,
            n_seeds=n_seeds,
            node_selection=node_selection,
            variable_selection=variable_selection,
            heuristic_frequency=heuristic_frequency,
            time_limit_s=time_limit_s,
            n_threads=n_threads,
            rins_frequency=rins_frequency,
            cut_passes=cut_passes,
            cut_passes_all=cut_passes_all,
            mip_emphasis=mip_emphasis,
            qtolin=qtolin,
            presolve=presolve,
            node_subalgorithm=node_subalgorithm,
            search_strategy=search_strategy,
            best_bound_interval=best_bound_interval,
            symmetry=symmetry,
            qpmakepsd=qpmakepsd,
            polish_after_s=polish_after_s,
            local_branching=local_branching,
            heuristic_effort=heuristic_effort,
            submip_node_limit=submip_node_limit,
            progress_interval_s=progress_interval_s,
            warm_start_file=warm_start_file,
            export_solution=export_solution,
            workmem_mb=workmem_mb,
        )

    if parallel:
        if not ray.is_initialized():
            raise ValueError(
                "parallel=True requires the experiment to run with ray_remote "
                "(use_ray=True). Ray is not initialized."
            )
        remote_fn = ray.remote(num_cpus=n_threads, memory=mem_bytes)(_run_one)
        refs = [remote_fn.remote(seed) for seed in range(n_seeds)]
        results = _collect_parallel_seed_results(refs)
    else:
        results = []
        for seed in range(n_seeds):
            result = _run_one(seed)
            results.append(result)

    best_bounds = [r["best_bound"] for r in results]
    out: dict[str, Any] = {
        "solve_times": [r["solve_time_s"] for r in results],
        "objective_values": [r["objective_value"] for r in results],
        "best_bounds": best_bounds,
        "best_solution_mst": [r["best_solution_mst"] for r in results],
        "mip_gaps": [r["mip_gap"] for r in results],
        "nodes_explored": [r["nodes_explored"] for r in results],
        "solve_statuses": [r["solve_status"] for r in results],
    }

    if progress_interval_s > 0:
        all_samples = [r.get("progress_samples", []) for r in results]
        max_elapsed = max(
            (s["elapsed"] for samples in all_samples for s in samples),
            default=0.0,
        )
        time_grid = _build_time_grid(progress_interval_s, time_limit_s, max_elapsed)
        aligned_per_seed = [
            _align_to_grid(samples, time_grid) for samples in all_samples
        ]
        out["progress_time_grid"] = time_grid
        out["objective_over_time"] = [a["best_objective"] for a in aligned_per_seed]
        out["best_bound_over_time"] = [a["best_bound"] for a in aligned_per_seed]
        out["nodes_explored_over_time"] = [
            a["nodes_explored"] for a in aligned_per_seed
        ]
        out["mip_gap_over_time"] = [a["mip_gap"] for a in aligned_per_seed]
    else:
        out["progress_time_grid"] = []
        out["objective_over_time"] = []
        out["best_bound_over_time"] = []
        out["nodes_explored_over_time"] = []
        out["mip_gap_over_time"] = []

    return out
