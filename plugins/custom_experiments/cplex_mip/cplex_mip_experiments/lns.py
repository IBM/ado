# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT
"""Large-neighbourhood search (LNS) for MIPs solved with CPLEX.

Each iteration chooses a neighbourhood operator, frees the variables it returns,
fixes every other fixable variable to the incumbent and solves the restricted MIP
for a short time limit with the incumbent as a MIP start. Every restricted
solution is feasible for the full model, so the incumbent never worsens.

Operators are given as specification strings:

- ``random``: a random subset of the fixable variables.
- ``constraint``: every fixable variable of randomly chosen constraint rows.
- ``graph``: a connected region of the variable interaction graph, grown from a
  random variable in order of coupling strength.
- ``group:<dimension>``: every variable carrying randomly chosen labels of a
  labelled dimension.
- ``window:<dimension>``: every variable whose label lies in a contiguous range
  of an ordered dimension.
- ``coupled:<dimension>``: a random label of a dimension plus the labels most
  strongly coupled to the labels already chosen.
"""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import numpy as np
import scipy.sparse

from cplex_mip_experiments.qoblib_formulations.lp_model import (
    max_row_violation,
    objective_value,
    read_model,
)

#: Constraint rows with more fixable members than this add no coupling weight.
MAX_ROW_COUPLING_SIZE = 2000

#: Operator interface: (index, target number of freed variables, rng) -> indices.
Operator = Callable[["ModelIndex", int, np.random.Generator], np.ndarray]


@dataclasses.dataclass
class ModelIndex:
    """Structure of a CPLEX model used to build neighbourhoods.

    Attributes:
        names: Variable names in column order.
        fixable: True for integer variables that neighbourhoods may fix.
        lower: Original lower bounds.
        upper: Original upper bounds.
        rows: Variable indices of each linear constraint row.
        coupling: Symmetric non-negative coupling weights between variables, from
            the quadratic objective and shared constraint rows.
        labels: For each labelled dimension, the label of every variable (None
            for unlabelled variables).
        ordered: Dimensions whose labels are ordered.
        cache: Per-index storage for derived data such as label coupling.
    """

    names: list[str]
    fixable: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    rows: list[np.ndarray]
    coupling: scipy.sparse.csr_matrix
    labels: dict[str, list[Any]]
    ordered: frozenset[str]
    cache: dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class LnsResult:
    """Outcome of one LNS run.

    Attributes:
        objective: Objective of the final incumbent.
        values: Variable values of the final incumbent.
        samples: Progress samples (elapsed seconds and best objective).
        iterations: Number of restricted MIPs solved.
        stats: For each operator name, the number of restricted MIPs tried and
            the number whose solution was applied to the incumbent.
        history: One entry per restricted MIP with the elapsed seconds at its
            end, the operator name, the neighbourhood size in percent, the
            number of variables freed, whether CPLEX proved it optimal, whether
            its solution was applied to the incumbent and the incumbent
            objective after it.
    """

    objective: float
    values: np.ndarray
    samples: list[dict[str, Any]]
    iterations: int
    stats: dict[str, dict[str, int]]
    history: list[dict[str, Any]] = dataclasses.field(default_factory=list)


def build_index(
    model: Any,  # noqa: ANN401
    always_free: Iterable[str] = (),
    labels: Mapping[str, Mapping[str, Any]] | None = None,
    ordered: Iterable[str] = (),
) -> ModelIndex:
    """Build the neighbourhood structure of a CPLEX model.

    Args:
        model: CPLEX model.
        always_free: Names of variables that neighbourhoods never fix.
        labels: For each dimension, a mapping from variable name to label.
        ordered: Labelled dimensions whose labels are ordered.

    Returns:
        The model index.

    Raises:
        ValueError: If an ordered dimension has no labels.
    """
    names = model.variables.get_names()
    num_variables = len(names)
    position = {name: i for i, name in enumerate(names)}
    free = set(always_free)
    fixable = np.array(
        [
            variable_type in ("B", "I") and name not in free
            for variable_type, name in zip(
                model.variables.get_types(), names, strict=True
            )
        ]
    )
    rows = [np.array(row.ind, dtype=int) for row in model.linear_constraints.get_rows()]
    entries_i: list[int] = []
    entries_j: list[int] = []
    weights: list[float] = []
    if model.objective.get_num_quadratic_nonzeros():
        for i, row in enumerate(model.objective.get_quadratic()):
            for j, value in zip(row.ind, row.val, strict=True):
                if j != i and value != 0:
                    entries_i.append(i)
                    entries_j.append(j)
                    weights.append(abs(value))
    for row in rows:
        members = row[fixable[row]]
        if 2 <= len(members) <= MAX_ROW_COUPLING_SIZE:
            share = 1.0 / (len(members) - 1)
            grid_i, grid_j = np.meshgrid(members, members, indexing="ij")
            distinct = grid_i != grid_j
            entries_i.extend(grid_i[distinct].tolist())
            entries_j.extend(grid_j[distinct].tolist())
            weights.extend([share] * int(distinct.sum()))
    coupling = scipy.sparse.coo_matrix(
        (weights, (entries_i, entries_j)), shape=(num_variables, num_variables)
    ).tocsr()
    coupling = (coupling + coupling.T) / 2
    label_arrays: dict[str, list[Any]] = {}
    for dimension, mapping in (labels or {}).items():
        label_arrays[dimension] = [None] * num_variables
        for name, label in mapping.items():
            label_arrays[dimension][position[name]] = label
    ordered_set = frozenset(ordered)
    missing = ordered_set - set(label_arrays)
    if missing:
        raise ValueError(f"ordered dimensions without labels: {sorted(missing)}")
    return ModelIndex(
        names=names,
        fixable=fixable,
        lower=np.array(model.variables.get_lower_bounds()),
        upper=np.array(model.variables.get_upper_bounds()),
        rows=rows,
        coupling=coupling.tocsr(),
        labels=label_arrays,
        ordered=ordered_set,
    )


def _random(index: ModelIndex, target: int, rng: np.random.Generator) -> np.ndarray:
    """Free a random subset of the fixable variables.

    Args:
        index: Model index.
        target: Number of variables to free.
        rng: Random generator.

    Returns:
        Sorted indices of the freed variables.
    """
    candidates = np.nonzero(index.fixable)[0]
    return np.sort(
        rng.choice(candidates, size=min(target, len(candidates)), replace=False)
    )


def _constraint(index: ModelIndex, target: int, rng: np.random.Generator) -> np.ndarray:
    """Free every fixable variable of random constraint rows until target is met.

    Args:
        index: Model index.
        target: Number of variables to free.
        rng: Random generator.

    Returns:
        Sorted indices of the freed variables.
    """
    chosen: set[int] = set()
    for row_index in rng.permutation(len(index.rows)):
        row = index.rows[row_index]
        chosen.update(row[index.fixable[row]].tolist())
        if len(chosen) >= target:
            break
    return np.array(sorted(chosen), dtype=int)


def _graph(index: ModelIndex, target: int, rng: np.random.Generator) -> np.ndarray:
    """Grow a region of the interaction graph from a random fixable variable.

    Each step adds the open fixable variable with the largest total coupling to
    the region, or a random one when none is coupled to it.

    Args:
        index: Model index.
        target: Number of variables to free.
        rng: Random generator.

    Returns:
        Sorted indices of the freed variables.
    """
    candidates = np.nonzero(index.fixable)[0]
    target = min(target, len(candidates))
    score = np.zeros(len(index.names))
    chosen = np.zeros(len(index.names), dtype=bool)
    current = int(rng.choice(candidates))
    for _ in range(target):
        chosen[current] = True
        row = index.coupling.getrow(current)
        score[row.indices] += row.data
        open_score = np.where(index.fixable & ~chosen, score, -1.0)
        best = int(np.argmax(open_score))
        if open_score[best] <= 0:
            remaining = np.nonzero(index.fixable & ~chosen)[0]
            if len(remaining) == 0:
                break
            best = int(rng.choice(remaining))
        current = best
    return np.nonzero(chosen)[0]


def _labels_of(index: ModelIndex, dimension: str) -> np.ndarray:
    """Return the label of every variable in a dimension.

    Args:
        index: Model index.
        dimension: Labelled dimension.

    Returns:
        One label per variable in column order, None for unlabelled variables.

    Raises:
        ValueError: If the dimension has no labels.
    """
    if dimension not in index.labels:
        raise ValueError(f"neighbourhood dimension {dimension!r} has no labels")
    return np.array(index.labels[dimension], dtype=object)


def _members(
    index: ModelIndex, labels: np.ndarray, chosen: Iterable[Any]
) -> np.ndarray:
    """Return the fixable variables whose label is one of the chosen labels.

    Args:
        index: Model index.
        labels: Label of every variable.
        chosen: Labels to select.

    Returns:
        Sorted indices of the selected variables.
    """
    picked = set(chosen)
    mask = np.array([label in picked for label in labels]) & index.fixable
    return np.nonzero(mask)[0]


def _fixable_labels(index: ModelIndex, labels: np.ndarray) -> list[Any]:
    """Return the distinct labels of the fixable variables, sorted.

    Args:
        index: Model index.
        labels: Label of every variable.

    Returns:
        The sorted labels that at least one fixable variable carries.
    """
    return sorted(
        {
            label
            for label, is_fixable in zip(labels, index.fixable, strict=True)
            if is_fixable and label is not None
        }
    )


def _group(dimension: str) -> Operator:
    """Return an operator that frees every variable of random labels of a dimension.

    Args:
        dimension: Labelled dimension.

    Returns:
        The operator.
    """

    def operator(
        index: ModelIndex, target: int, rng: np.random.Generator
    ) -> np.ndarray:
        """Add random labels until at least target variables are freed.

        Args:
            index: Model index.
            target: Number of variables to free.
            rng: Random generator.

        Returns:
            Sorted indices of the freed variables.
        """
        labels = _labels_of(index, dimension)
        values = _fixable_labels(index, labels)
        chosen: list[Any] = []
        for k in rng.permutation(len(values)):
            chosen.append(values[k])
            freed = _members(index, labels, chosen)
            if len(freed) >= target:
                return freed
        return _members(index, labels, chosen)

    return operator


def _window(dimension: str) -> Operator:
    """Return an operator that frees a contiguous range of an ordered dimension.

    Args:
        dimension: Ordered labelled dimension.

    Returns:
        The operator.
    """

    def operator(
        index: ModelIndex, target: int, rng: np.random.Generator
    ) -> np.ndarray:
        """Grow a range from a random label until at least target variables are freed.

        Args:
            index: Model index.
            target: Number of variables to free.
            rng: Random generator.

        Returns:
            Sorted indices of the freed variables.

        Raises:
            ValueError: If the dimension is not ordered.
        """
        if dimension not in index.ordered:
            raise ValueError(
                f"window neighbourhood needs an ordered dimension, got {dimension!r}"
            )
        labels = _labels_of(index, dimension)
        values = _fixable_labels(index, labels)
        start = int(rng.integers(len(values)))
        low, high = start, start
        freed = _members(index, labels, values[low : high + 1])
        while len(freed) < target and (low > 0 or high < len(values) - 1):
            if high < len(values) - 1:
                high += 1
            else:
                low -= 1
            freed = _members(index, labels, values[low : high + 1])
        return freed

    return operator


def _label_coupling(index: ModelIndex, dimension: str) -> tuple[list[Any], np.ndarray]:
    """Return the labels of a dimension and the coupling between them.

    The result is computed once and kept in ``index.cache``.

    Args:
        index: Model index.
        dimension: Labelled dimension.

    Returns:
        The sorted fixable labels and the matrix of summed variable coupling
        between each pair of them, with a zero diagonal.
    """
    key = f"label_coupling:{dimension}"
    if key not in index.cache:
        labels = _labels_of(index, dimension)
        values = _fixable_labels(index, labels)
        position = {value: k for k, value in enumerate(values)}
        member = np.array(
            [position.get(label, -1) if label is not None else -1 for label in labels]
        )
        keep = member >= 0
        assign = scipy.sparse.csr_matrix(
            (np.ones(int(keep.sum())), (np.nonzero(keep)[0], member[keep])),
            shape=(len(labels), len(values)),
        )
        matrix = (assign.T @ index.coupling @ assign).toarray()
        np.fill_diagonal(matrix, 0.0)
        index.cache[key] = (values, matrix)
    return index.cache[key]


def _coupled(dimension: str) -> Operator:
    """Return an operator that grows a set of strongly coupled labels.

    Args:
        dimension: Labelled dimension.

    Returns:
        The operator.
    """

    def operator(
        index: ModelIndex, target: int, rng: np.random.Generator
    ) -> np.ndarray:
        """Start from a random label and add the most coupled labels until target.

        Args:
            index: Model index.
            target: Number of variables to free.
            rng: Random generator.

        Returns:
            Sorted indices of the freed variables.
        """
        labels = _labels_of(index, dimension)
        values, matrix = _label_coupling(index, dimension)
        chosen = [int(rng.integers(len(values)))]
        freed = _members(index, labels, [values[chosen[0]]])
        while len(freed) < target and len(chosen) < len(values):
            score = matrix[chosen].sum(axis=0)
            score[chosen] = -np.inf
            chosen.append(int(np.argmax(score)))
            freed = _members(index, labels, [values[k] for k in chosen])
        return freed

    return operator


def make_operator(spec: str) -> Operator:
    """Return the neighbourhood operator for a specification string.

    Args:
        spec: ``random``, ``constraint``, ``graph``, or ``group``, ``window`` or
            ``coupled`` followed by ``:`` and a dimension name.

    Returns:
        A callable (index, target, rng) returning sorted indices of the
        variables to free.

    Raises:
        ValueError: If the specification is not recognised.
    """
    generic = {"random": _random, "constraint": _constraint, "graph": _graph}
    if spec in generic:
        return generic[spec]
    kind, _, dimension = spec.partition(":")
    labelled = {"group": _group, "window": _window, "coupled": _coupled}
    if kind in labelled and dimension:
        return labelled[kind](dimension)
    raise ValueError(f"unknown neighbourhood {spec!r}")


def check_operators(index: ModelIndex, operators: list[tuple[str, Operator]]) -> None:
    """Draw one neighbourhood from each operator to check that it applies to index.

    An operator over a dimension the index has no labels for, or a window over
    an unordered dimension, raises ValueError.

    Args:
        index: Model index.
        operators: Named neighbourhood operators.
    """
    rng = np.random.default_rng(0)
    for _, operator in operators:
        operator(index, 1, rng)


def configure_model(
    model: Any,  # noqa: ANN401
    *,
    seed: int,
    n_threads: int,
    controls: dict[str, Any],
    cut_passes_all: str,
    workmem_mb: int,
) -> None:
    """Set the search parameters of the restricted MIPs on a CPLEX model.

    Args:
        model: CPLEX model.
        seed: CPLEX random seed.
        n_threads: CPLEX threads.
        controls: Keyword arguments for apply_search_parameters.
        cut_passes_all: Uniform cut aggressiveness or ``cplex_default``.
        workmem_mb: CPLEX WorkMem in MB when positive; node files are then
            written compressed to disk.
    """
    from cplex_mip_experiments.solve_mip import (
        _apply_cut_passes_all,
        apply_search_parameters,
    )

    apply_search_parameters(model, seed=seed, n_threads=n_threads, **controls)
    if cut_passes_all != "cplex_default":
        _apply_cut_passes_all(model, int(cut_passes_all))
    if workmem_mb > 0:
        model.parameters.workmem.set(float(workmem_mb))
        model.parameters.mip.strategy.file.set(3)


def start_infeasibility(
    model: Any,  # noqa: ANN401
    values: np.ndarray,
    tolerance: float = 1e-6,
) -> str | None:
    """Return why values violate the bounds, rows or quadratic constraints of model.

    Args:
        model: CPLEX model.
        values: Variable values in column order.
        tolerance: Largest allowed violation.

    Returns:
        A short description of the first kind of violation, or None if values
        satisfy every bound, linear row and quadratic constraint.
    """
    lower = np.array(model.variables.get_lower_bounds())
    upper = np.array(model.variables.get_upper_bounds())
    if ((values < lower - tolerance) | (values > upper + tolerance)).any():
        return "a variable is outside its bounds"
    if max_row_violation(model, values) > tolerance:
        return "a linear row is violated"
    constraints = model.quadratic_constraints
    for k in range(constraints.get_num()):
        linear = constraints.get_linear_components(k)
        quadratic = constraints.get_quadratic_components(k)
        activity = float(np.dot(linear.val, values[linear.ind])) + float(
            np.dot(
                quadratic.val,
                values[quadratic.ind1] * values[quadratic.ind2],
            )
        )
        rhs, sense = constraints.get_rhs(k), constraints.get_senses(k)
        if (sense == "L" and activity > rhs + tolerance) or (
            sense == "G" and activity < rhs - tolerance
        ):
            return "a quadratic constraint is violated"
    return None


def _solve_restricted(
    model: Any,  # noqa: ANN401
    index: ModelIndex,
    incumbent: np.ndarray,
    freed: np.ndarray,
    time_limit_s: float,
) -> tuple[list[float] | None, bool]:
    """Solve model with every fixable variable outside freed fixed to the incumbent.

    The incumbent is given as the MIP start. The bounds stay restricted after
    the solve.

    Args:
        model: CPLEX model with search parameters set.
        index: Model index with the original bounds.
        incumbent: Incumbent values in column order.
        freed: Column indices of the variables left free.
        time_limit_s: Time limit in seconds (at least 1).

    Returns:
        The solution values (None without a feasible solution) and whether CPLEX
        proved the restricted MIP optimal.
    """
    import cplex

    columns = list(range(len(incumbent)))
    fix = index.fixable.copy()
    fix[np.asarray(freed, dtype=int)] = False
    lower, upper = index.lower.copy(), index.upper.copy()
    lower[fix] = incumbent[fix]
    upper[fix] = incumbent[fix]
    model.variables.set_upper_bounds(
        list(zip(columns, index.upper.tolist(), strict=True))
    )
    model.variables.set_lower_bounds(list(zip(columns, lower.tolist(), strict=True)))
    model.variables.set_upper_bounds(list(zip(columns, upper.tolist(), strict=True)))
    model.MIP_starts.delete()
    model.MIP_starts.add(
        cplex.SparsePair(ind=columns, val=incumbent.tolist()),
        model.MIP_starts.effort_level.check_feasibility,
    )
    model.parameters.timelimit.set(max(1.0, time_limit_s))
    model.solve()
    status = model.solution.status
    proved = model.solution.get_status() in {
        status.MIP_optimal,
        status.optimal_tolerance,
    }
    values = (
        model.solution.get_values() if model.solution.is_primal_feasible() else None
    )
    return values, proved


class _Search:
    """State of one LNS run: incumbent, operator weights, size and records.

    The neighbourhood size is a percentage of the fixable variables. It grows by
    a quarter when a restricted MIP is proved optimal without its solution being
    applied, and shrinks by a fifth when one stops at its time limit without
    being applied; the initial size is clamped to [min_size_pct, max_size_pct].
    Operators are chosen at random in proportion to weights that follow their
    recent success. Improvements follow the objective sense of the model.

    Args:
        model: CPLEX model the start belongs to.
        index: Model index.
        operators: Named neighbourhood operators.
        start: Feasible start in column order; integer variables are rounded.
        seed: Seed of the operator random generator.
        initial_size_pct: Initial neighbourhood size.
        max_size_pct: Largest neighbourhood size.
        min_size_pct: Smallest neighbourhood size.
    """

    def __init__(
        self,
        model: Any,  # noqa: ANN401
        index: ModelIndex,
        operators: list[tuple[str, Operator]],
        start: np.ndarray,
        seed: int,
        initial_size_pct: float,
        max_size_pct: float,
        min_size_pct: float,
    ) -> None:
        self.began = time.monotonic()
        self.model = model
        self.index = index
        self.operators = operators
        self.rng = np.random.default_rng(seed)
        self.sense = (
            1.0
            if model.objective.get_sense() == model.objective.sense.minimize
            else -1.0
        )
        self.integer = index.fixable | np.array(
            [
                variable_type in ("B", "I")
                for variable_type in model.variables.get_types()
            ]
        )
        self.incumbent = self.rounded(start)
        self.best = objective_value(model, self.incumbent)
        self.samples: list[dict[str, Any]] = [_sample(0.0, self.best)]
        self.weights = np.ones(len(operators))
        self.stats = {name: {"tried": 0, "improved": 0} for name, _ in operators}
        self.max_size_pct, self.min_size_pct = max_size_pct, min_size_pct
        self.size = min(max_size_pct, max(min_size_pct, initial_size_pct))
        self.total_fixable = int(index.fixable.sum())
        self.history: list[dict[str, Any]] = []
        self.iterations = 0

    def elapsed(self) -> float:
        """Return the seconds since the search started.

        Returns:
            Elapsed seconds.
        """
        return time.monotonic() - self.began

    def rounded(self, values: np.ndarray | list[float]) -> np.ndarray:
        """Return values with every integer variable rounded.

        Args:
            values: Variable values in column order.

        Returns:
            The rounded values as floats.
        """
        array = np.asarray(values, dtype=float)
        return np.where(self.integer, np.round(array), array)

    def draw(self) -> tuple[int, np.ndarray, float]:
        """Choose an operator by weight and draw a neighbourhood of the current size.

        Returns:
            The operator position, the freed variable indices and the size used.
        """
        k = int(
            self.rng.choice(len(self.operators), p=self.weights / self.weights.sum())
        )
        target = max(1, round(self.size / 100.0 * self.total_fixable))
        return k, self.operators[k][1](self.index, target, self.rng), self.size

    def improves(self, value: float) -> bool:
        """Return whether an objective value is strictly better than the incumbent.

        Args:
            value: Objective value of a candidate.

        Returns:
            True if value improves on the incumbent in the objective sense.
        """
        return self.sense * value < self.sense * self.best - 1e-9 * max(
            1.0, abs(self.best)
        )

    def accept(self, values: np.ndarray, value: float) -> None:
        """Make values the incumbent and record a progress sample.

        Args:
            values: Variable values in column order.
            value: Their objective value.
        """
        self.incumbent, self.best = values, value
        self.samples.append(_sample(self.elapsed(), value))

    def record(
        self,
        k: int,
        freed: np.ndarray,
        size_used: float,
        proved: bool,
        applied: bool,
        **extra: Any,  # noqa: ANN401
    ) -> None:
        """Record one restricted MIP and adapt the size and operator weight.

        Args:
            k: Operator position.
            freed: Freed variable indices.
            size_used: Neighbourhood size the MIP was drawn with.
            proved: Whether CPLEX proved the restricted MIP optimal.
            applied: Whether its solution was applied to the incumbent.
            **extra: Further history fields, such as round and worker.
        """
        name = self.operators[k][0]
        self.history.append(
            {
                "elapsed": self.elapsed(),
                "operator": name,
                "size_pct": size_used,
                "freed": len(freed),
                "proved": proved,
                "improved": applied,
                "objective": self.best,
                **extra,
            }
        )
        if not applied:
            if proved:
                self.size = min(self.max_size_pct, self.size * 1.25)
            else:
                self.size = max(self.min_size_pct, self.size * 0.8)
        self.weights[k] = max(
            0.05, 0.8 * self.weights[k] + 0.2 * (1.0 if applied else 0.0)
        )
        self.stats[name]["tried"] += 1
        self.stats[name]["improved"] += int(applied)
        self.iterations += 1

    def result(self) -> LnsResult:
        """Return the outcome of the search so far.

        Returns:
            The incumbent with progress, statistics and history.
        """
        self.samples.append(_sample(self.elapsed(), self.best))
        return LnsResult(
            objective=self.best,
            values=self.incumbent,
            samples=self.samples,
            iterations=self.iterations,
            stats=self.stats,
            history=self.history,
        )


def run_lns(
    model: Any,  # noqa: ANN401
    index: ModelIndex,
    operators: list[tuple[str, Operator]],
    start: np.ndarray,
    time_limit_s: float,
    subproblem_time_s: float,
    initial_size_pct: float = 10.0,
    max_size_pct: float = 50.0,
    min_size_pct: float = 1.0,
    seed: int = 0,
    n_threads: int = 1,
) -> LnsResult:
    """Improve a feasible start by large-neighbourhood search.

    Each iteration draws a neighbourhood, solves the restricted MIP and keeps
    its solution when it improves the incumbent in the objective sense. Size and
    operator weights adapt as described for the search state.

    Args:
        model: CPLEX model with search parameters already set; its bounds are
            restored on return.
        index: Structure of model.
        operators: Named neighbourhood operators to choose from.
        start: Feasible variable values in column order.
        time_limit_s: Total time limit in seconds.
        subproblem_time_s: Time limit of each restricted MIP in seconds.
        initial_size_pct: Initial neighbourhood size.
        max_size_pct: Largest neighbourhood size.
        min_size_pct: Smallest neighbourhood size.
        seed: Seed of the operator random generator.
        n_threads: CPLEX threads for each restricted MIP.

    Returns:
        The final incumbent with progress and per-operator statistics.

    Raises:
        ValueError: If no operators are given.
    """
    if not operators:
        raise ValueError("at least one neighbourhood operator is required")
    search = _Search(
        model,
        index,
        operators,
        start,
        seed,
        initial_size_pct,
        max_size_pct,
        min_size_pct,
    )
    model.parameters.threads.set(n_threads)
    columns = list(range(len(index.names)))
    try:
        while (remaining := time_limit_s - search.elapsed()) >= 1.0:
            k, freed, size_used = search.draw()
            values, proved = _solve_restricted(
                model,
                index,
                search.incumbent,
                freed,
                min(subproblem_time_s, remaining),
            )
            applied = False
            if values is not None:
                candidate = search.rounded(values)
                value = objective_value(model, candidate)
                if search.improves(value):
                    search.accept(candidate, value)
                    applied = True
            search.record(k, freed, size_used, proved, applied)
    finally:
        model.variables.set_upper_bounds(
            list(zip(columns, index.upper.tolist(), strict=True))
        )
        model.variables.set_lower_bounds(
            list(zip(columns, index.lower.tolist(), strict=True))
        )
    return search.result()


def _sample(elapsed: float, objective: float) -> dict[str, Any]:
    """Return a progress sample in the format of solve_mip progress samples.

    Args:
        elapsed: Seconds since the search started.
        objective: Incumbent objective at that time.

    Returns:
        A sample with the elapsed time and best objective, and no bound,
        node count or gap.
    """
    return {
        "elapsed": float(elapsed),
        "best_objective": float(objective),
        "best_bound": None,
        "nodes_explored": None,
        "mip_gap": None,
    }


def _rows_of(index: ModelIndex) -> list[set[int]]:
    """Return, for each variable, the set of constraint rows it appears in.

    The result is computed once and kept in ``index.cache``.

    Args:
        index: Structure of the model.

    Returns:
        One set of row indices per variable, in column order.
    """
    if "rows_of" not in index.cache:
        rows_of: list[set[int]] = [set() for _ in index.names]
        for row_index, row in enumerate(index.rows):
            for i in row:
                rows_of[int(i)].add(row_index)
        index.cache["rows_of"] = rows_of
    return index.cache["rows_of"]


def separable(index: ModelIndex, first: np.ndarray, second: np.ndarray) -> bool:
    """Return whether two neighbourhoods share no constraint row and no coupling.

    Changes confined to separable neighbourhoods can be applied together: the
    rows of one do not involve the variables of the other, and the objective
    change of the combination is the sum of the two changes.

    Args:
        index: Model index.
        first: Variable indices of the first neighbourhood.
        second: Variable indices of the second neighbourhood.

    Returns:
        True if the neighbourhoods are disjoint, share no row and have zero
        coupling.
    """
    if len(np.intersect1d(first, second)):
        return False
    rows_of = _rows_of(index)
    rows_first: set[int] = set().union(*(rows_of[int(i)] for i in first))
    if any(rows_of[int(j)] & rows_first for j in second):
        return False
    return index.coupling[first][:, second].nnz == 0


_WORKER: dict[str, Any] = {}


def _worker_init(
    lp_path: str,
    threads: int,
    controls: dict[str, Any],
    index: ModelIndex,
    workmem_mb: int,
    cut_passes_all: str,
) -> None:
    """Load the model once in a worker process and set its search parameters.

    The model and index are kept in the worker's module state for the
    restricted MIPs it solves.

    Args:
        lp_path: Model file.
        threads: CPLEX threads of the worker.
        controls: Search parameters for apply_search_parameters.
        index: Model index with the original bounds and fixable mask.
        workmem_mb: CPLEX WorkMem in MB when positive.
        cut_passes_all: Uniform cut aggressiveness or ``cplex_default``.
    """
    model = read_model(lp_path)
    configure_model(
        model,
        seed=0,
        n_threads=threads,
        controls=controls,
        cut_passes_all=cut_passes_all,
        workmem_mb=workmem_mb,
    )
    _WORKER.update(model=model, index=index)


def _worker_solve(
    incumbent: list[float], freed: list[int], time_limit_s: float, seed: int
) -> tuple[list[float] | None, bool]:
    """Solve one restricted MIP in a worker process.

    Args:
        incumbent: Incumbent values in column order.
        freed: Column indices of the variables left free.
        time_limit_s: Time limit of the restricted MIP in seconds.
        seed: CPLEX random seed.

    Returns:
        The solution values (None without a feasible solution) and whether it
        was proved optimal.
    """
    model = _WORKER["model"]
    model.parameters.randomseed.set(seed)
    return _solve_restricted(
        model, _WORKER["index"], np.array(incumbent), np.array(freed), time_limit_s
    )


def run_parallel_lns(
    lp_path: str,
    index: ModelIndex,
    operators: list[tuple[str, Operator]],
    start: np.ndarray,
    time_limit_s: float,
    subproblem_time_s: float,
    workers: int,
    threads_per_worker: int,
    initial_size_pct: float = 10.0,
    max_size_pct: float = 50.0,
    min_size_pct: float = 1.0,
    seed: int = 0,
    controls: dict[str, Any] | None = None,
    workmem_mb: int = 0,
    cut_passes_all: str = "cplex_default",
    attempts_per_worker: int = 10,
) -> LnsResult:
    """Improve a feasible start by solving separable neighbourhoods in parallel.

    Each round chooses up to ``workers`` neighbourhoods that are pairwise
    separable and solves them at the same time in worker processes. The
    solutions that improve the incumbent are combined when the model has no
    quadratic or indicator constraints, their changed variables do not overlap,
    every linear row holds and the combination is no worse than the best single
    improvement; otherwise only the best single improvement is applied. Size
    adaptation and operator weights follow run_lns, once per restricted MIP.

    Args:
        lp_path: Model file, read once by every worker.
        index: Structure of the model in lp_path.
        operators: Named neighbourhood operators to choose from.
        start: Feasible variable values in column order.
        time_limit_s: Total time limit in seconds.
        subproblem_time_s: Time limit of each restricted MIP in seconds.
        workers: Number of worker processes and neighbourhoods per round.
        threads_per_worker: CPLEX threads in each worker.
        initial_size_pct: Initial neighbourhood size.
        max_size_pct: Largest neighbourhood size.
        min_size_pct: Smallest neighbourhood size.
        seed: Seed of the operator random generator and of the CPLEX seeds.
        controls: Keyword arguments for apply_search_parameters.
        workmem_mb: CPLEX WorkMem per worker in MB when positive.
        cut_passes_all: Uniform cut aggressiveness or ``cplex_default``.
        attempts_per_worker: Neighbourhood draws per worker when looking for a
            separable set.

    Returns:
        The final incumbent with progress, per-operator statistics and a history
        whose entries also hold the round and worker of each restricted MIP.

    Raises:
        ValueError: If no operators are given, workers is below 1, or the index
            does not match the columns of lp_path.
    """
    import concurrent.futures
    import multiprocessing

    if not operators:
        raise ValueError("at least one neighbourhood operator is required")
    if workers < 1:
        raise ValueError("workers must be at least 1")
    model = read_model(lp_path)
    if model.variables.get_names() != index.names:
        raise ValueError("index variables do not match the columns of lp_path")
    search = _Search(
        model,
        index,
        operators,
        start,
        seed,
        initial_size_pct,
        max_size_pct,
        min_size_pct,
    )
    combinable = (
        model.quadratic_constraints.get_num() == 0
        and model.indicator_constraints.get_num() == 0
    )
    context = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers,
        mp_context=context,
        initializer=_worker_init,
        initargs=(
            lp_path,
            threads_per_worker,
            controls or {},
            index,
            workmem_mb,
            cut_passes_all,
        ),
    ) as pool:
        round_number = 0
        while (remaining := time_limit_s - search.elapsed()) >= 1.0:
            chosen: list[tuple[int, np.ndarray, float]] = []
            for _ in range(workers * attempts_per_worker):
                if len(chosen) == workers:
                    break
                k, freed, size_used = search.draw()
                if all(separable(index, freed, other) for _, other, _ in chosen):
                    chosen.append((k, freed, size_used))
            futures = [
                pool.submit(
                    _worker_solve,
                    search.incumbent.tolist(),
                    freed.tolist(),
                    min(subproblem_time_s, remaining),
                    int(seed * 100003 + search.iterations + worker),
                )
                for worker, (_, freed, _) in enumerate(chosen)
            ]
            outcomes = [future.result() for future in futures]
            improvements: list[tuple[float, int, np.ndarray]] = []
            for worker, (values, _) in enumerate(outcomes):
                if values is None:
                    continue
                candidate = search.rounded(values)
                value = objective_value(model, candidate)
                if search.improves(value):
                    improvements.append((value, worker, candidate))
            applied: set[int] = set()
            if improvements:
                single_value, single_worker, single = min(
                    improvements, key=lambda item: search.sense * item[0]
                )
                combined = search.incumbent.copy()
                touched = np.zeros(len(combined), dtype=bool)
                overlap = False
                for _, _, candidate in improvements:
                    changed = np.abs(candidate - search.incumbent) > 1e-9
                    overlap = overlap or bool((changed & touched).any())
                    combined[changed] = candidate[changed]
                    touched |= changed
                combined_value = objective_value(model, combined)
                if (
                    combinable
                    and not overlap
                    and search.sense * combined_value <= search.sense * single_value
                    and max_row_violation(model, combined) <= 1e-6
                ):
                    search.accept(combined, combined_value)
                    applied = {worker for _, worker, _ in improvements}
                else:
                    search.accept(single, single_value)
                    applied = {single_worker}
            for worker, ((k, freed, size_used), (_, proved)) in enumerate(
                zip(chosen, outcomes, strict=True)
            ):
                search.record(
                    k,
                    freed,
                    size_used,
                    proved,
                    worker in applied,
                    round=round_number,
                    worker=worker,
                )
            round_number += 1
    return search.result()
