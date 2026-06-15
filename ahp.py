from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np


# ---------------------------------------------------------------------------
# Путь к JSON по умолчанию. Если GUI/pipeline не передали другой файл, AHP читает input/expert_ratings.json.
# ---------------------------------------------------------------------------
DEFAULT_AHP_DATA_PATH = Path(__file__).resolve().parent / "input" / "expert_ratings.json"

# ---------------------------------------------------------------------------
# Таблица RI Саати для расчета CR = CI / RI и проверки согласованности матриц.
# ---------------------------------------------------------------------------
RANDOM_INDEX = {
    1: 0.00,
    2: 0.00,
    3: 0.58,
    4: 0.90,
    5: 1.12,
    6: 1.24,
    7: 1.32,
    8: 1.41,
    9: 1.45,
    10: 1.49,
}

# ---------------------------------------------------------------------------
# Допустимые значения экспертных сравнений: 1, 3, 5, 7, 9 и обратные им дроби.
# ---------------------------------------------------------------------------
SAATY_ODD_SCALE = np.asarray(
    [1.0, 3.0, 5.0, 7.0, 9.0, 1.0 / 3.0, 1.0 / 5.0, 1.0 / 7.0, 1.0 / 9.0],
    dtype=float,
)


# ---------------------------------------------------------------------------
# Результат расчета одной AHP-матрицы: элементы, матрица, веса и показатели согласованности.
# ---------------------------------------------------------------------------
@dataclass
class AhpPriority:
    items: List[str]
    matrix: np.ndarray
    weights: np.ndarray
    lambda_max: float
    consistency_index: float
    random_index: float
    consistency_ratio: float

    def as_dict(self) -> Dict[str, Any]:
        return {
            "items": self.items,
            "weights": {
                item: float(weight)
                for item, weight in zip(self.items, self.weights)
            },
            "lambda_max": self.lambda_max,
            "consistency_index": self.consistency_index,
            "random_index": self.random_index,
            "consistency_ratio": self.consistency_ratio,
        }


# ---------------------------------------------------------------------------
# Итог AHP: агрегированные веса групп и агрегированные веса критериев внутри групп. Индивидуальные приоритеты экспертов здесь больше не хранятся.
# ---------------------------------------------------------------------------
@dataclass
class AhpResult:
    category: AhpPriority
    criteria: Dict[str, AhpPriority]

    # ---------------------------------------------------------------------------
    # Возвращает веса групп критериев в виде словаря
    # ---------------------------------------------------------------------------
    @property
    def category_weights(self) -> Dict[str, float]:
        return {
            item: float(weight)
            for item, weight in zip(self.category.items, self.category.weights)
        }

    # ---------------------------------------------------------------------------
    # Возвращает локальные веса критериев внутри каждой группы. Эти веса передаются в fuzzy TOPSIS.
    # ---------------------------------------------------------------------------
    @property
    def criteria_weights(self) -> Dict[str, Dict[str, float]]:
        return {
            group_name: {
                item: float(weight)
                for item, weight in zip(priority.items, priority.weights)
            }
            for group_name, priority in self.criteria.items()
        }

    def as_dict(self) -> Dict[str, Any]:
        return {
            "category": self.category.as_dict(),
            "criteria": {
                group_name: priority.as_dict()
                for group_name, priority in self.criteria.items()
            },
        }


# ---------------------------------------------------------------------------
# Открывает JSON, извлекает AHP-данные, валидирует их и возвращает агрегированные матрицы.
# ---------------------------------------------------------------------------
def load_ahp_data(path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    ahp_path = Path(path).resolve() if path is not None else DEFAULT_AHP_DATA_PATH
    with ahp_path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    ahp_data = extract_ahp_data(data)
    validate_ahp_data(ahp_data)
    return ahp_data


# ---------------------------------------------------------------------------
# Проверяет одну матрицу парных сравнений: размер, диагональ, положительность, обратность и при необходимости шкалу Саати.
# ---------------------------------------------------------------------------
def validate_pairwise_matrix(
    items: List[str],
    matrix: np.ndarray,
    name: str,
    require_saaty_scale: bool = False,
) -> None:
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"AHP matrix {name} must be square.")
    if matrix.shape[0] != len(items):
        raise ValueError(f"AHP matrix {name} size must match its item list.")
    if np.any(matrix <= 0):
        raise ValueError(f"AHP matrix {name} must contain only positive values.")
    if not np.allclose(np.diag(matrix), np.ones(matrix.shape[0]), atol=1e-8):
        raise ValueError(f"AHP matrix {name} diagonal values must be equal to 1.")
    if not np.allclose(matrix * matrix.T, np.ones_like(matrix), atol=1e-6):
        raise ValueError(f"AHP matrix {name} must be reciprocal.")
    if require_saaty_scale:
        distance_to_scale = np.min(
            np.abs(matrix[:, :, np.newaxis] - SAATY_ODD_SCALE),
            axis=2,
        )
        if np.any(distance_to_scale > 1e-6):
            raise ValueError(
                f"AHP matrix {name} must use Saaty's odd scale: "
                "1, 3, 5, 7, 9 and reciprocal values."
            )


# ---------------------------------------------------------------------------
# Объединяет матрицы нескольких экспертов геометрическим средним по каждой ячейке.
# ---------------------------------------------------------------------------
def aggregate_pairwise_matrices(matrices: List[np.ndarray]) -> np.ndarray:
    if not matrices:
        raise ValueError("At least one expert AHP matrix is required for aggregation.")
    shape = matrices[0].shape
    for matrix in matrices:
        if matrix.shape != shape:
            raise ValueError("All expert AHP matrices in one section must have the same shape.")
    stacked = np.stack(matrices, axis=0)
    return np.exp(np.mean(np.log(stacked), axis=0))


# ---------------------------------------------------------------------------
# Проходит по экспертам, проверяет их матрицы, собирает списки матриц и возвращает только агрегированные сравнения для дальнейшего расчета.
# ---------------------------------------------------------------------------
def extract_ahp_data(data: Dict[str, Any]) -> Dict[str, Any]:
    if "ahp_expert_comparisons" not in data:
        raise ValueError("Expert data must contain ahp_expert_comparisons.")
    if "groups" not in data:
        raise ValueError("Expert data must contain groups.")

    expert_comparisons = data["ahp_expert_comparisons"]
    if not expert_comparisons:
        raise ValueError("ahp_expert_comparisons must contain at least one expert.")

    group_names = list(data["groups"].keys())
    category_items: Optional[List[str]] = None
    category_matrices: List[np.ndarray] = []
    criteria_items: Dict[str, List[str]] = {}
    criteria_matrices: Dict[str, List[np.ndarray]] = {
        group_name: []
        for group_name in group_names
    }

    for expert_name, expert_data in expert_comparisons.items():
        if "group_importance" not in expert_data:
            raise ValueError(f"{expert_name} must contain group_importance.")
        if "criteria_importance" not in expert_data:
            raise ValueError(f"{expert_name} must contain criteria_importance.")

        group_importance = expert_data["group_importance"]
        expert_category_items = list(group_importance["items"])
        if category_items is None:
            category_items = expert_category_items
        elif expert_category_items != category_items:
            raise ValueError(f"{expert_name} group_importance items do not match other experts.")
        if set(expert_category_items) != set(group_names):
            raise ValueError(f"{expert_name} group_importance items must match data groups.")

        category_matrix = np.asarray(group_importance["matrix"], dtype=float)
        validate_pairwise_matrix(
            expert_category_items,
            category_matrix,
            f"{expert_name}.group_importance",
            require_saaty_scale=True,
        )
        category_matrices.append(category_matrix)

        for group_name in group_names:
            if group_name not in expert_data["criteria_importance"]:
                raise ValueError(f"{expert_name} must contain criteria_importance.{group_name}.")
            comparison = expert_data["criteria_importance"][group_name]
            expert_criteria_items = list(comparison["items"])
            group_criteria = list(data["groups"][group_name]["criteria"])
            if expert_criteria_items != group_criteria:
                raise ValueError(f"{expert_name} criteria_importance.{group_name} items must match group criteria.")
            if group_name not in criteria_items:
                criteria_items[group_name] = expert_criteria_items

            matrix = np.asarray(comparison["matrix"], dtype=float)
            validate_pairwise_matrix(
                expert_criteria_items,
                matrix,
                f"{expert_name}.criteria_importance.{group_name}",
                require_saaty_scale=True,
            )
            criteria_matrices[group_name].append(matrix)

    if category_items is None:
        raise ValueError("No AHP category items were found.")

    criteria_comparisons = {
        group_name: {
            "items": criteria_items[group_name],
            "matrix": aggregate_pairwise_matrices(matrices).tolist(),
        }
        for group_name, matrices in criteria_matrices.items()
    }

    return {
        "category_comparison": {
            "items": category_items,
            "matrix": aggregate_pairwise_matrices(category_matrices).tolist(),
        },
        "criteria_comparisons": criteria_comparisons,
    }


# ---------------------------------------------------------------------------
# Финально проверяет агрегированные матрицы AHP перед расчетом весов.
# ---------------------------------------------------------------------------
def validate_ahp_data(data: Dict[str, Any]) -> None:
    if "category_comparison" not in data:
        raise ValueError("AHP data must contain category_comparison.")
    if "criteria_comparisons" not in data:
        raise ValueError("AHP data must contain criteria_comparisons.")

    category = data["category_comparison"]
    validate_pairwise_matrix(
        list(category["items"]),
        np.asarray(category["matrix"], dtype=float),
        "category_comparison",
    )

    for group_name, comparison in data["criteria_comparisons"].items():
        validate_pairwise_matrix(
            list(comparison["items"]),
            np.asarray(comparison["matrix"], dtype=float),
            f"criteria_comparisons.{group_name}",
        )


# ---------------------------------------------------------------------------
# Считает веса методом геометрического среднего строк и нормирует их на сумму 1.
# ---------------------------------------------------------------------------
def geometric_mean_weights(matrix: np.ndarray) -> np.ndarray:
    row_products = np.prod(matrix, axis=1)
    weights = row_products ** (1.0 / matrix.shape[0])
    total = float(np.sum(weights))
    if total <= 0:
        raise ValueError("AHP weights cannot be normalized because their sum is not positive.")
    return weights / total


# ---------------------------------------------------------------------------
# Считает lambda_max, CI и CR для оценки согласованности матрицы.
# ---------------------------------------------------------------------------
def consistency_metrics(matrix: np.ndarray, weights: np.ndarray) -> Dict[str, float]:
    n = matrix.shape[0]
    if n == 1:
        return {
            "lambda_max": 1.0,
            "consistency_index": 0.0,
            "random_index": 0.0,
            "consistency_ratio": 0.0,
        }

    weighted_sum = matrix @ weights
    lambda_values = weighted_sum / weights
    lambda_max = float(np.mean(lambda_values))
    consistency_index = float((lambda_max - n) / (n - 1))
    random_index = float(RANDOM_INDEX.get(n, 1.49))
    consistency_ratio = 0.0 if random_index == 0.0 else consistency_index / random_index
    return {
        "lambda_max": lambda_max,
        "consistency_index": consistency_index,
        "random_index": random_index,
        "consistency_ratio": consistency_ratio,
    }


# ---------------------------------------------------------------------------
# Единый шаг “матрица -> веса + согласованность”, результат упаковывается в AhpPriority.
# ---------------------------------------------------------------------------
def calculate_priority(items: List[str], matrix_values: List[List[float]]) -> AhpPriority:
    matrix = np.asarray(matrix_values, dtype=float)
    validate_pairwise_matrix(items, matrix, "runtime")
    weights = geometric_mean_weights(matrix)
    metrics = consistency_metrics(matrix, weights)
    return AhpPriority(
        items=items,
        matrix=matrix,
        weights=weights,
        lambda_max=metrics["lambda_max"],
        consistency_index=metrics["consistency_index"],
        random_index=metrics["random_index"],
        consistency_ratio=metrics["consistency_ratio"],
    )


# ---------------------------------------------------------------------------
# Основная функция расчета AHP: загрузка данных, расчет весов групп и весов критериев.
# ---------------------------------------------------------------------------
def run_ahp(path: Optional[Union[str, Path]] = None) -> AhpResult:
    data = load_ahp_data(path)
    category = data["category_comparison"]
    category_priority = calculate_priority(
        items=list(category["items"]),
        matrix_values=category["matrix"],
    )

    criteria_priorities: Dict[str, AhpPriority] = {}
    for group_name, comparison in data["criteria_comparisons"].items():
        criteria_priorities[group_name] = calculate_priority(
            items=list(comparison["items"]),
            matrix_values=comparison["matrix"],
        )

    return AhpResult(
        category=category_priority,
        criteria=criteria_priorities,
    )
