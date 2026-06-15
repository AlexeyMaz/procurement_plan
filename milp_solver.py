from __future__ import annotations

import heapq
from dataclasses import dataclass
from scipy.optimize import linprog
from typing import Any, List, Optional, Tuple
import numpy as np


# ---------------------------------------------------------------------------
# Один узел дерева ветвей и границ: нижние/верхние границы переменных и глубина.
# ---------------------------------------------------------------------------
@dataclass
class BranchNode:
    lower_bounds: np.ndarray
    upper_bounds: np.ndarray
    depth: int


# ---------------------------------------------------------------------------
# Результат LP-релаксации: непрерывное решение и значение цели.
# ---------------------------------------------------------------------------
@dataclass
class RelaxationResult:
    solution: np.ndarray
    objective_value: float


# ---------------------------------------------------------------------------
# Главный цикл branch-and-bound: релаксации, ветвление, отсечение и хранение лучшего целого решения.
# ---------------------------------------------------------------------------
def solve_milp(
    c_vector: np.ndarray,
    model: Any,
    integer_tolerance: float = 1e-7,
    objective_tolerance: float = 1e-9,
    max_nodes: int = 100_000,
) -> Tuple[np.ndarray, float]:

    c = np.asarray(c_vector, dtype=float)
    integrality = np.asarray(model.integrality, dtype=int) != 0
    root_lower = np.asarray(model.lower_bounds, dtype=float).copy()
    root_upper = np.asarray(model.upper_bounds, dtype=float).copy()

    if c.ndim != 1:
        raise ValueError("MILP objective vector must be one-dimensional.")
    if root_lower.shape != c.shape or root_upper.shape != c.shape:
        raise ValueError("MILP bounds must have the same length as the objective vector.")
    if integrality.shape != c.shape:
        raise ValueError("MILP integrality vector must have the same length as the objective vector.")

    best_solution: Optional[np.ndarray] = None
    best_objective = np.inf
    queue: List[Tuple[float, int, BranchNode]] = []
    counter = 0

    root = BranchNode(root_lower, root_upper, depth=0)
    root_relaxation = _solve_relaxation(c, model, root)
    if root_relaxation is None:
        raise RuntimeError("Optimization failed: the root LP relaxation is infeasible.")

    heapq.heappush(queue, (root_relaxation.objective_value, counter, root))
    explored_nodes = 0

    while queue:
        _, _, node = heapq.heappop(queue)
        explored_nodes += 1
        if explored_nodes > max_nodes:
            raise RuntimeError(
                "Optimization failed: MILP solver reached the node limit "
                f"({max_nodes}) before proving optimality."
            )

        relaxation = _solve_relaxation(c, model, node)
        if relaxation is None:
            continue

        if relaxation.objective_value >= best_objective - objective_tolerance:
            continue

        branch_index = _branch_variable(
            relaxation.solution,
            integrality,
            node.lower_bounds,
            node.upper_bounds,
            integer_tolerance,
        )
        if branch_index is None:
            best_solution = _clean_integer_solution(
                relaxation.solution,
                integrality,
                integer_tolerance,
            )
            best_objective = float(c @ best_solution)
            continue

        value = float(relaxation.solution[branch_index])
        floor_value = np.floor(value)
        ceil_value = np.ceil(value)
        children = [
            _child_with_upper_bound(node, branch_index, floor_value),
            _child_with_lower_bound(node, branch_index, ceil_value),
        ]

        for child in children:
            if child is None:
                continue
            child_relaxation = _solve_relaxation(c, model, child)
            if child_relaxation is None:
                continue
            if child_relaxation.objective_value >= best_objective - objective_tolerance:
                continue
            counter += 1
            heapq.heappush(queue, (child_relaxation.objective_value, counter, child))

    if best_solution is None:
        raise RuntimeError("Optimization failed: no feasible integer solution was found.")
    return best_solution, best_objective


# ---------------------------------------------------------------------------
# Решает непрерывную LP-релаксацию текущего узла.
# ---------------------------------------------------------------------------
def _solve_relaxation(c: np.ndarray, model: Any, node: BranchNode) -> Optional[RelaxationResult]:
    bounds = [
        (_finite_or_none(lower), _finite_or_none(upper))
        for lower, upper in zip(node.lower_bounds, node.upper_bounds)
    ]
    result = linprog(
        c=c,
        A_ub=np.asarray(model.a_ub, dtype=float),
        b_ub=np.asarray(model.b_ub, dtype=float),
        bounds=bounds,
        method="highs",
    )
    if result.status == 2:
        return None
    if not result.success or result.x is None:
        if result.status == 3:
            raise RuntimeError("Optimization failed: LP relaxation is unbounded.")
        message = result.message if result.message else "Unknown LP relaxation error"
        raise RuntimeError(f"Optimization failed: {message}")
    return RelaxationResult(
        solution=np.asarray(result.x, dtype=float),
        objective_value=float(result.fun),
    )


# ---------------------------------------------------------------------------
# Ищет дробную переменную среди целочисленных переменных.
# ---------------------------------------------------------------------------
def _branch_variable(
    solution: np.ndarray,
    integrality: np.ndarray,
    lower_bounds: np.ndarray,
    upper_bounds: np.ndarray,
    tolerance: float,
) -> Optional[int]:
    fractional_values = np.abs(solution - np.round(solution))
    candidates = np.where(integrality & (fractional_values > tolerance))[0]
    if candidates.size == 0:
        return None

    finite_binary_candidates = [
        int(index)
        for index in candidates
        if lower_bounds[index] >= -tolerance and upper_bounds[index] <= 1.0 + tolerance
    ]
    if finite_binary_candidates:
        return max(
            finite_binary_candidates,
            key=lambda index: min(solution[index], 1.0 - solution[index]),
        )

    return int(
        max(
            candidates,
            key=lambda index: fractional_values[index],
        )
    )


# ---------------------------------------------------------------------------
# Создает ветвь с ограничением x <= floor(x*).
# ---------------------------------------------------------------------------
def _child_with_upper_bound(
    node: BranchNode,
    index: int,
    upper_bound: float,
) -> Optional[BranchNode]:
    if upper_bound < node.lower_bounds[index] - 1e-9:
        return None
    lower_bounds = node.lower_bounds.copy()
    upper_bounds = node.upper_bounds.copy()
    upper_bounds[index] = min(upper_bounds[index], upper_bound)
    if upper_bounds[index] < lower_bounds[index] - 1e-9:
        return None
    return BranchNode(lower_bounds, upper_bounds, node.depth + 1)


# ---------------------------------------------------------------------------
# Создает ветвь с ограничением x >= ceil(x*).
# ---------------------------------------------------------------------------
def _child_with_lower_bound(
    node: BranchNode,
    index: int,
    lower_bound: float,
) -> Optional[BranchNode]:
    if lower_bound > node.upper_bounds[index] + 1e-9:
        return None
    lower_bounds = node.lower_bounds.copy()
    upper_bounds = node.upper_bounds.copy()
    lower_bounds[index] = max(lower_bounds[index], lower_bound)
    if upper_bounds[index] < lower_bounds[index] - 1e-9:
        return None
    return BranchNode(lower_bounds, upper_bounds, node.depth + 1)


# ---------------------------------------------------------------------------
# Округляет целочисленные переменные и убирает маленький численный шум.
# ---------------------------------------------------------------------------
def _clean_integer_solution(
    solution: np.ndarray,
    integrality: np.ndarray,
    tolerance: float,
) -> np.ndarray:
    cleaned = np.asarray(solution, dtype=float).copy()
    rounded = np.round(cleaned[integrality])
    if np.any(np.abs(cleaned[integrality] - rounded) > tolerance):
        raise RuntimeError("Optimization failed: candidate solution is not integer-feasible.")
    cleaned[integrality] = rounded
    cleaned[np.abs(cleaned) < tolerance] = 0.0
    return cleaned


# ---------------------------------------------------------------------------
# Переводит бесконечные границы numpy в None.
# ---------------------------------------------------------------------------
def _finite_or_none(value: float) -> Optional[float]:
    if np.isneginf(value) or np.isposinf(value):
        return None
    return float(value)
