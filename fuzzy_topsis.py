from __future__ import annotations

import json
from math import sqrt
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

# ---------------------------------------------------------------------------
# Тип треугольного нечеткого числа: нижняя, средняя и верхняя границы оценки (l, m, u).
# ---------------------------------------------------------------------------
TFN = Tuple[float, float, float]

# ---------------------------------------------------------------------------
# JSON по умолчанию с экспертными оценками поставщиков.
# ---------------------------------------------------------------------------
DEFAULT_EXPERT_DATA_PATH = Path(__file__).resolve().parent / "input" / "expert_ratings.json"


# ---------------------------------------------------------------------------
# Преобразует значение из JSON в тройку чисел и проверяет, что компонентов ровно три.
# ---------------------------------------------------------------------------
def _as_tfn(value: Iterable[float]) -> TFN:
    items = tuple(float(item) for item in value)
    if len(items) != 3:
        raise ValueError(f"Triangular fuzzy number must contain three values, got {items}.")
    return items


# ---------------------------------------------------------------------------
# Открывает expert_ratings.json, проверяет структуру и возвращает данные для TOPSIS.
# ---------------------------------------------------------------------------
def load_expert_data(path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    expert_path = Path(path).resolve() if path is not None else DEFAULT_EXPERT_DATA_PATH
    with expert_path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    validate_expert_data(data)
    return data


# ---------------------------------------------------------------------------
# Проверяет шкалу, поставщиков, группы, criteria_types и наличие оценок каждого эксперта.
# ---------------------------------------------------------------------------
def validate_expert_data(data: Dict[str, Any]) -> None:
    required_top_level = {"linguistic_scale", "suppliers", "ahp_expert_comparisons", "groups"}
    missing = required_top_level - set(data)
    if missing:
        raise ValueError(f"Expert data is missing sections: {', '.join(sorted(missing))}.")

    suppliers = data["suppliers"]
    if not suppliers:
        raise ValueError("Expert data must contain at least one supplier.")

    scale = data["linguistic_scale"]
    for term, value in scale.items():
        tfn = _as_tfn(value)
        if not (tfn[0] <= tfn[1] <= tfn[2]):
            raise ValueError(f"Linguistic term {term} is not ordered as l <= m <= u.")

    for group_name, group in data["groups"].items():
        criteria = group.get("criteria", [])
        criteria_types = group.get("criteria_types", {})
        experts = group.get("experts", {})
        if not criteria:
            raise ValueError(f"Group {group_name} must define criteria.")
        if not experts:
            raise ValueError(f"Group {group_name} must define experts.")

        for criterion in criteria:
            criterion_type = criteria_types.get(criterion)
            if criterion_type not in {"benefit", "cost"}:
                raise ValueError(f"Criterion {criterion} in group {group_name} has invalid type.")

        for expert_name, expert_ratings in experts.items():
            for supplier in suppliers:
                if supplier not in expert_ratings:
                    raise ValueError(f"{expert_name} has no ratings for {supplier}.")
                for criterion in criteria:
                    term = expert_ratings[supplier].get(criterion)
                    if term not in scale:
                        raise ValueError(
                            f"{expert_name}, {supplier}, {criterion} uses unknown linguistic term {term}."
                        )


# ---------------------------------------------------------------------------
# Усредняет несколько нечетких оценок экспертов по компонентам l, m, u.
# ---------------------------------------------------------------------------
def average_tfn(values: Iterable[TFN]) -> TFN:
    items = list(values)
    count = len(items)
    if count == 0:
        raise ValueError("Cannot average an empty set of fuzzy numbers.")
    l_sum = sum(value[0] for value in items)
    m_sum = sum(value[1] for value in items)
    u_sum = sum(value[2] for value in items)
    return (l_sum / count, m_sum / count, u_sum / count)


# ---------------------------------------------------------------------------
# Умножает нечеткую оценку на вес критерия из AHP.
# ---------------------------------------------------------------------------
def multiply_tfn_by_scalar(value: TFN, scalar: float) -> TFN:
    return (value[0] * scalar, value[1] * scalar, value[2] * scalar)


# ---------------------------------------------------------------------------
# Считает расстояние между двумя треугольными нечеткими числами.
# ---------------------------------------------------------------------------
def fuzzy_distance(left: TFN, right: TFN) -> float:
    return sqrt(
        (
            (left[0] - right[0]) ** 2
            + (left[1] - right[1]) ** 2
            + (left[2] - right[2]) ** 2
        )
        / 3.0
    )


# ---------------------------------------------------------------------------
# Строит матрицу “поставщик x критерий” с усредненными нечеткими оценками.
# ---------------------------------------------------------------------------
def aggregate_expert_matrix(
    group_data: Dict[str, Any],
    suppliers: List[str],
    linguistic_scale: Dict[str, TFN],
) -> Dict[str, Dict[str, TFN]]:
    criteria = group_data["criteria"]
    experts = group_data["experts"]
    aggregated: Dict[str, Dict[str, TFN]] = {}

    for supplier in suppliers:
        aggregated[supplier] = {}
        for criterion in criteria:
            expert_values = [
                linguistic_scale[experts[expert][supplier][criterion]]
                for expert in experts
            ]
            aggregated[supplier][criterion] = average_tfn(expert_values)

    return aggregated


# ---------------------------------------------------------------------------
# Нормализует оценки: benefit-критерии делятся на максимум, cost-критерии пересчитываются через минимум.
# ---------------------------------------------------------------------------
def normalize_matrix(
    aggregated: Dict[str, Dict[str, TFN]],
    criteria: List[str],
    criteria_types: Dict[str, str],
    suppliers: List[str],
) -> Dict[str, Dict[str, TFN]]:
    normalized: Dict[str, Dict[str, TFN]] = {supplier: {} for supplier in suppliers}

    for criterion in criteria:
        criterion_type = criteria_types[criterion]
        column = [aggregated[supplier][criterion] for supplier in suppliers]

        if criterion_type == "benefit":
            upper_max = max(value[2] for value in column)
            for supplier in suppliers:
                l_val, m_val, u_val = aggregated[supplier][criterion]
                normalized[supplier][criterion] = (
                    l_val / upper_max,
                    m_val / upper_max,
                    u_val / upper_max,
                )
        elif criterion_type == "cost":
            lower_min = min(value[0] for value in column)
            for supplier in suppliers:
                l_val, m_val, u_val = aggregated[supplier][criterion]
                normalized[supplier][criterion] = (
                    lower_min / u_val,
                    lower_min / m_val,
                    lower_min / l_val,
                )
        else:
            raise ValueError(f"Unsupported criterion type: {criterion_type}")

    return normalized


# ---------------------------------------------------------------------------
# Применяет веса AHP к нормализованной нечеткой матрице.
# ---------------------------------------------------------------------------
def apply_weights(
    normalized: Dict[str, Dict[str, TFN]],
    criteria: List[str],
    weights: Dict[str, float],
    suppliers: List[str],
) -> Dict[str, Dict[str, TFN]]:
    weighted: Dict[str, Dict[str, TFN]] = {supplier: {} for supplier in suppliers}

    for supplier in suppliers:
        for criterion in criteria:
            weighted[supplier][criterion] = multiply_tfn_by_scalar(
                normalized[supplier][criterion],
                float(weights[criterion]),
            )

    return weighted


# ---------------------------------------------------------------------------
# Находит положительное и отрицательное идеальные решения по каждому критерию.
# ---------------------------------------------------------------------------
def ideal_solutions(
    weighted: Dict[str, Dict[str, TFN]],
    criteria: List[str],
    suppliers: List[str],
) -> Tuple[Dict[str, TFN], Dict[str, TFN]]:
    fpis: Dict[str, TFN] = {}
    fnis: Dict[str, TFN] = {}

    for criterion in criteria:
        column = [weighted[supplier][criterion] for supplier in suppliers]
        fpis[criterion] = (
            max(value[0] for value in column),
            max(value[1] for value in column),
            max(value[2] for value in column),
        )
        fnis[criterion] = (
            min(value[0] for value in column),
            min(value[1] for value in column),
            min(value[2] for value in column),
        )

    return fpis, fnis


# ---------------------------------------------------------------------------
# Считает коэффициент близости TOPSIS для каждого поставщика.
# ---------------------------------------------------------------------------
def closeness_coefficients(
    weighted: Dict[str, Dict[str, TFN]],
    criteria: List[str],
    suppliers: List[str],
) -> Dict[str, float]:
    fpis, fnis = ideal_solutions(weighted, criteria, suppliers)
    coefficients: Dict[str, float] = {}

    for supplier in suppliers:
        d_plus = 0.0
        d_minus = 0.0
        for criterion in criteria:
            d_plus += fuzzy_distance(weighted[supplier][criterion], fpis[criterion])
            d_minus += fuzzy_distance(weighted[supplier][criterion], fnis[criterion])
        coefficients[supplier] = d_minus / (d_plus + d_minus)

    return coefficients


# ---------------------------------------------------------------------------
# Сортирует поставщиков по коэффициенту близости от лучшего к худшему.
# ---------------------------------------------------------------------------
def rank_suppliers(scores: Dict[str, float]) -> List[Tuple[str, float]]:
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


# ---------------------------------------------------------------------------
# Полный TOPSIS для одной группы критериев: green или traditional.
# ---------------------------------------------------------------------------
def run_group(
    group_name: str,
    expert_data: Optional[Dict[str, Any]] = None,
    criteria_weights: Optional[Dict[str, Dict[str, float]]] = None,
) -> Dict[str, object]:
    data = expert_data if expert_data is not None else load_expert_data()
    suppliers = list(data["suppliers"])
    linguistic_scale = {
        term: _as_tfn(value)
        for term, value in data["linguistic_scale"].items()
    }
    group_data = data["groups"][group_name]
    if criteria_weights is None or group_name not in criteria_weights:
        raise ValueError("Fuzzy TOPSIS requires criterion weights calculated by AHP.")
    group_weights = criteria_weights[group_name]

    aggregated = aggregate_expert_matrix(group_data, suppliers, linguistic_scale)
    normalized = normalize_matrix(
        aggregated,
        group_data["criteria"],
        group_data["criteria_types"],
        suppliers,
    )
    weighted = apply_weights(
        normalized,
        group_data["criteria"],
        group_weights,
        suppliers,
    )
    scores = closeness_coefficients(weighted, group_data["criteria"], suppliers)

    return {
        "aggregated": aggregated,
        "normalized": normalized,
        "weighted": weighted,
        "scores": scores,
        "ranking": rank_suppliers(scores),
    }


# ---------------------------------------------------------------------------
# Возвращает green_weights и traditional_weights для модели закупок.
# ---------------------------------------------------------------------------
def calculate_sheet_values(
    expert_data_path: Optional[Union[str, Path]] = None,
    criteria_weights: Optional[Dict[str, Dict[str, float]]] = None,
) -> Tuple[List[float], List[float]]:
    result = run_fuzzy_topsis(
        expert_data_path=expert_data_path,
        criteria_weights=criteria_weights,
    )
    return result["green_weights"], result["traditional_weights"]


# ---------------------------------------------------------------------------
# Основная функция расчета TOPSIS: считает green/traditional и готовит веса поставщиков.
# ---------------------------------------------------------------------------
def run_fuzzy_topsis(
    expert_data_path: Optional[Union[str, Path]] = None,
    criteria_weights: Optional[Dict[str, Dict[str, float]]] = None,
) -> Dict[str, object]:
    expert_data = load_expert_data(expert_data_path)
    if criteria_weights is None:
        from ahp import run_ahp

        criteria_weights = run_ahp(expert_data_path).criteria_weights
    suppliers = list(expert_data["suppliers"])
    green_result = run_group("green", expert_data, criteria_weights)
    traditional_result = run_group("traditional", expert_data, criteria_weights)
    green_weights = [green_result["scores"][supplier] for supplier in suppliers]
    traditional_weights = [traditional_result["scores"][supplier] for supplier in suppliers]
    return {
        "suppliers": suppliers,
        "green": green_result,
        "traditional": traditional_result,
        "green_weights": green_weights,
        "traditional_weights": traditional_weights,
    }
