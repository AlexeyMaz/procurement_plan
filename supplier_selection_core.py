from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from openpyxl import Workbook, load_workbook
from milp_solver import solve_milp


Number = Union[int, float]
CellValue = Optional[Union[float, str]]


# ---------------------------------------------------------------------------
# Описывает активную связку период-поставщик: с какого индекса начинаются диапазоны скидок и сколько их у поставщика.
# ---------------------------------------------------------------------------
@dataclass
class ActiveGroup:
    period_index: int
    supplier_index: int
    start_index: int
    count: int


# ---------------------------------------------------------------------------
# Главный контейнер входных данных после чтения Excel: спрос, затраты, AHP/TOPSIS-веса, скидки, доступность и служебные индексы.
# ---------------------------------------------------------------------------
@dataclass
class ProblemData:
    shortage_costs: np.ndarray
    holding_costs: np.ndarray
    demand: np.ndarray
    fixed_costs: np.ndarray
    wahp: np.ndarray
    green_weights: np.ndarray
    traditional_weights: np.ndarray
    alpha: np.ndarray
    initial_inventory: float
    min_quantity: List[np.ndarray]
    price: List[np.ndarray]
    max_quantity: List[np.ndarray]
    supplier_period_lists: List[List[int]]
    supplier_size_in_each_period: np.ndarray
    no_of_ranges: np.ndarray
    active_entries: List[Tuple[int, int, int]]
    active_groups: List[ActiveGroup]
    qty_indices_by_period: List[List[int]]
    line_starter: np.ndarray
    total_all_ranges: int

    @property
    def no_of_suppliers(self) -> int:
        return len(self.min_quantity)

    @property
    def no_of_periods(self) -> int:
        return int(self.demand.shape[0])

    @property
    def no_inventory_vars(self) -> int:
        return self.no_of_periods

    @property
    def total_q_vars(self) -> int:
        return len(self.active_entries)

    @property
    def no_binary(self) -> int:
        return self.total_q_vars

    @property
    def total_solver_vars(self) -> int:
        return 2 * self.total_q_vars + 4 * self.no_inventory_vars


# ---------------------------------------------------------------------------
# Описание MILP для solve_milp: матрица A_ub, вектор b_ub, границы переменных и флаги целочисленности.
# ---------------------------------------------------------------------------
@dataclass
class ModelSpec:
    a_ub: np.ndarray
    b_ub: np.ndarray
    lower_bounds: np.ndarray
    upper_bounds: np.ndarray
    integrality: np.ndarray
    include_anchor: bool


# ---------------------------------------------------------------------------
# Результат двух отдельных задач: минимизация стоимости и максимизация ценности поставщиков.
# ---------------------------------------------------------------------------
@dataclass
class SingleObjectiveRun:
    data: ProblemData
    cost_vector: np.ndarray
    weight_vector: np.ndarray
    x_cost: np.ndarray
    x_weight: np.ndarray
    fval_cost: float
    fval_weight: float
    cost_result: np.ndarray
    weight_result: np.ndarray


# ---------------------------------------------------------------------------
# Результат основной смешанной задачи: решение, значение цели, форматированный план и итоговые метрики.
# ---------------------------------------------------------------------------
@dataclass
class MultiObjectiveRun:
    data: ProblemData
    separate_values: np.ndarray
    objective_vector: np.ndarray
    solution: np.ndarray
    objective_value: float
    formatted_result: np.ndarray
    evaluation_total: np.ndarray


def _base_dir(base_dir: Optional[Union[str, Path]]) -> Path:
    if base_dir is None:
        return Path(__file__).resolve().parent
    return Path(base_dir).resolve()


def _resolve_path(root: Path, path_or_name: Union[str, Path]) -> Path:
    path = Path(path_or_name)
    if path.is_absolute():
        return path
    return root / path


def _sheet_name(workbook: Any, sheet: Union[int, str]) -> str:
    if isinstance(sheet, int):
        return workbook.sheetnames[sheet - 1]
    return sheet


def list_sheet_names(path: Union[str, Path]) -> List[str]:
    workbook = load_workbook(path, data_only=True, read_only=True)
    try:
        return list(workbook.sheetnames)
    finally:
        workbook.close()


def read_numeric_sheet(path: Union[str, Path], sheet: Union[int, str]) -> List[List[float]]:
    workbook = load_workbook(path, data_only=True, read_only=True)
    try:
        worksheet = workbook[_sheet_name(workbook, sheet)]
        numeric_rows: List[List[float]] = []
        for row in worksheet.iter_rows(values_only=True):
            values: List[float] = []
            for cell in row:
                if cell is None or isinstance(cell, bool):
                    continue
                if isinstance(cell, (int, float)):
                    values.append(float(cell))
            if values:
                numeric_rows.append(values)
        return numeric_rows
    finally:
        workbook.close()


def vector_from_sheet(path: Union[str, Path], sheet: Union[int, str]) -> np.ndarray:
    rows = read_numeric_sheet(path, sheet)
    return np.asarray([row[0] for row in rows], dtype=float)


def matrix_from_sheet(path: Union[str, Path], sheet: Union[int, str]) -> np.ndarray:
    rows = read_numeric_sheet(path, sheet)
    return np.asarray(rows, dtype=float)


# ---------------------------------------------------------------------------
# Разбирает лист List. 5 столбцов Supplier 1-5, где 1 = поставщик доступен, 0 = недоступен.
# ---------------------------------------------------------------------------
def supplier_period_lists_from_availability(
    rows: Sequence[Sequence[float]],
    no_of_suppliers: int,
) -> List[List[int]]:
    supplier_period_lists: List[List[int]] = []
    numeric_rows = [list(row) for row in rows if len(row) > 0]

    is_binary_matrix = (
        len(numeric_rows) > 0
        and all(len(row) == no_of_suppliers for row in numeric_rows)
        and all(value in (0, 1, 0.0, 1.0) for row in numeric_rows for value in row)
    )
    if is_binary_matrix:
        for row in numeric_rows:
            supplier_period_lists.append(
                [
                    supplier_index
                    for supplier_index, is_available in enumerate(row)
                    if int(is_available) == 1
                ]
            )
        return supplier_period_lists

    for row in numeric_rows:
        suppliers = []
        for value in row:
            supplier_number = int(value)
            if supplier_number < 1 or supplier_number > no_of_suppliers:
                raise ValueError(
                    f"Supplier availability references unknown supplier {supplier_number}."
                )
            suppliers.append(supplier_number - 1)
        supplier_period_lists.append(suppliers)
    return supplier_period_lists


def _as_vector(values: Sequence[float]) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    return array.reshape(-1)


def _normalize_cell_value(value: Any) -> CellValue:
    if value is None:
        return None
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        return float(value)
    return str(value)


# ---------------------------------------------------------------------------
# Приводит массив/список/скаляр к списку строк, который удобно записывать в openpyxl.
# ---------------------------------------------------------------------------
def _normalize_write_payload(data: Any) -> List[List[CellValue]]:
    if isinstance(data, np.ndarray):
        if data.ndim == 1:
            return [[_normalize_cell_value(value)] for value in data.tolist()]
        if data.ndim == 2:
            return [[_normalize_cell_value(value) for value in row] for row in data.tolist()]
        raise ValueError("Only one-dimensional or two-dimensional arrays can be written to Excel.")

    if isinstance(data, (int, float, str)):
        return [[_normalize_cell_value(data)]]

    items = list(data)
    if not items:
        return []

    if all(not isinstance(item, (list, tuple, np.ndarray)) for item in items):
        return [[_normalize_cell_value(item)] for item in items]

    normalized: List[List[CellValue]] = []
    for row in items:
        if isinstance(row, np.ndarray):
            normalized.append([_normalize_cell_value(value) for value in row.tolist()])
        else:
            normalized.append([_normalize_cell_value(value) for value in row])
    return normalized


# ---------------------------------------------------------------------------
# Гарантирует, что в книге есть лист с нужным номером; если листов не хватает, создает новые.
# ---------------------------------------------------------------------------
def _ensure_sheet(workbook: Any, sheet_index: int) -> Any:
    if len(workbook.sheetnames) == 1 and workbook.sheetnames[0] == "Sheet":
        workbook.active.title = "Sheet1"

    while len(workbook.sheetnames) < sheet_index:
        workbook.create_sheet(f"Sheet{len(workbook.sheetnames) + 1}")

    expected_name = f"Sheet{sheet_index}"
    if expected_name not in workbook.sheetnames:
        workbook.worksheets[sheet_index - 1].title = expected_name
    return workbook[expected_name]


def _clear_sheet(worksheet: Any) -> None:
    for row in worksheet.iter_rows():
        for cell in row:
            cell.value = None


# ---------------------------------------------------------------------------
# Универсальная запись таблицы в Excel-лист.
# ---------------------------------------------------------------------------
def write_sheet(
    path: Union[str, Path],
    data: Any,
    sheet_index: int = 1,
) -> None:
    path = Path(path)
    if path.exists():
        workbook = load_workbook(path)
    else:
        workbook = Workbook()

    try:
        worksheet = _ensure_sheet(workbook, sheet_index)
        _clear_sheet(worksheet)
        payload = _normalize_write_payload(data)
        for row_idx, row in enumerate(payload, start=1):
            for col_idx, value in enumerate(row, start=1):
                worksheet.cell(row=row_idx, column=col_idx, value=value)
        workbook.save(path)
    finally:
        workbook.close()


# ---------------------------------------------------------------------------
# Проверяет данные до построения модели: размеры спроса/затрат/весов, неотрицательность, суммы WAHP/ALPHA, диапазоны скидок и доступность поставщиков.
# ---------------------------------------------------------------------------
def validate_problem_data(data: ProblemData) -> None:
    if data.demand.ndim != 1 or data.demand.size == 0:
        raise ValueError("Demand must be a non-empty one-dimensional vector.")
    if np.any(data.demand < 0):
        raise ValueError("Demand values must be non-negative.")

    if data.holding_costs.shape[0] != data.no_of_periods:
        raise ValueError("Holding cost vector length must match the number of periods.")
    if data.shortage_costs.shape[0] != data.no_of_periods:
        raise ValueError("Shortage cost vector length must match the number of periods.")
    if np.any(data.holding_costs < 0) or np.any(data.shortage_costs < 0):
        raise ValueError("Holding and shortage costs must be non-negative.")

    if data.fixed_costs.shape != (data.no_of_suppliers, data.no_of_periods):
        raise ValueError("Fixed cost matrix shape must be suppliers x periods.")
    if np.any(data.fixed_costs < 0):
        raise ValueError("Fixed costs must be non-negative.")

    if data.wahp.shape[0] != 2:
        raise ValueError("WAHP must contain exactly two category weights.")
    if np.any(data.wahp < 0) or abs(float(np.sum(data.wahp)) - 1.0) > 1e-6:
        raise ValueError("WAHP values must be non-negative and sum to 1.")

    if data.alpha.shape[0] != 2:
        raise ValueError("ALPHA must contain exactly two objective weights.")
    if np.any(data.alpha < 0) or float(np.sum(data.alpha)) <= 0:
        raise ValueError("ALPHA values must be non-negative and contain a positive total weight.")

    if data.green_weights.shape[0] != data.no_of_suppliers:
        raise ValueError("green_weights length must match the number of suppliers.")
    if data.traditional_weights.shape[0] != data.no_of_suppliers:
        raise ValueError("traditional_weights length must match the number of suppliers.")
    if not np.all(np.isfinite(data.green_weights)) or not np.all(np.isfinite(data.traditional_weights)):
        raise ValueError("Supplier weights must be finite numbers.")
    if np.any(data.green_weights < 0) or np.any(data.traditional_weights < 0):
        raise ValueError("Supplier weights must be non-negative.")

    for supplier_index, (min_values, price_values, max_values) in enumerate(
        zip(data.min_quantity, data.price, data.max_quantity),
        start=1,
    ):
        if not (len(min_values) == len(price_values) == len(max_values)):
            raise ValueError(f"Discount ranges for supplier {supplier_index} have inconsistent lengths.")
        if len(min_values) == 0:
            raise ValueError(f"Supplier {supplier_index} must contain at least one discount range.")
        if np.any(min_values < 0) or np.any(max_values < 0) or np.any(price_values < 0):
            raise ValueError(f"Discount ranges for supplier {supplier_index} must be non-negative.")
        if np.any(min_values > max_values):
            raise ValueError(f"Discount range minimum exceeds maximum for supplier {supplier_index}.")

    for period_index, suppliers in enumerate(data.supplier_period_lists, start=1):
        if not suppliers:
            raise ValueError(f"Period {period_index} must contain at least one available supplier.")
        for supplier_index in suppliers:
            if supplier_index < 0 or supplier_index >= data.no_of_suppliers:
                raise ValueError(f"Period {period_index} references an unknown supplier.")
    if len(data.supplier_period_lists) != data.no_of_periods:
        raise ValueError("Supplier availability period count must match the demand period count.")


# ---------------------------------------------------------------------------
# Читает Input.xlsx и QDiscount.xlsx, применяет override-веса из AHP/TOPSIS, строит списки активных переменных и возвращает ProblemData.
# ---------------------------------------------------------------------------
def load_problem_data(
    base_dir: Optional[Union[str, Path]] = None,
    data_override: Optional[Dict[str, Sequence[float]]] = None,
    input_filename: str = "input/Input.xlsx",
    qdiscount_filename: str = "input/QDiscount.xlsx",
) -> ProblemData:
    root = _base_dir(base_dir)
    input_path = _resolve_path(root, input_filename)
    qdiscount_path = _resolve_path(root, qdiscount_filename)
    override = data_override or {}
    input_sheets = set(list_sheet_names(input_path))

    def vector_input(key: str, sheet_name: str) -> np.ndarray:
        if key in override:
            return _as_vector(override[key])
        if sheet_name not in input_sheets:
            raise ValueError(
                f"{key} must be provided through data_override or the {sheet_name!r} sheet."
            )
        return vector_from_sheet(input_path, sheet_name)

    def matrix_input(key: str, sheet_name: str) -> np.ndarray:
        if key in override:
            return np.asarray(override[key], dtype=float)
        if sheet_name not in input_sheets:
            raise ValueError(
                f"{key} must be provided through data_override or the {sheet_name!r} sheet."
            )
        return matrix_from_sheet(input_path, sheet_name)

    demand = vector_input("Demand", "D")
    holding_costs = vector_input("Holding", "H")
    shortage_costs = vector_input("Shortage", "S")
    fixed_costs = matrix_input("Fixed", "CF")
    wahp = vector_input("WAHP", "WAHP")
    green_weights = vector_input("green_weights", "GW")
    traditional_weights = vector_input("traditional_weights", "TW")
    alpha = _as_vector(override.get("ALPHA", np.asarray([0.5, 0.5], dtype=float)))

    supplier_names = list_sheet_names(qdiscount_path)
    min_quantity: List[np.ndarray] = []
    price: List[np.ndarray] = []
    max_quantity: List[np.ndarray] = []

    for sheet_index in range(1, len(supplier_names) + 1):
        rows = read_numeric_sheet(qdiscount_path, sheet_index)
        array = np.asarray(rows, dtype=float)
        min_quantity.append(array[:, 0])
        price.append(array[:, 1])
        max_quantity.append(array[:, 2])

    if "List" not in input_sheets:
        raise ValueError("Supplier availability must be provided by the 'List' sheet.")
    raw_supplier_period_rows = read_numeric_sheet(input_path, "List")
    supplier_period_lists = supplier_period_lists_from_availability(
        raw_supplier_period_rows,
        no_of_suppliers=len(min_quantity),
    )
    supplier_size_in_each_period = np.asarray(
        [len(row) for row in supplier_period_lists],
        dtype=int,
    )
    no_of_ranges = np.asarray([len(row) for row in min_quantity], dtype=int)

    active_entries: List[Tuple[int, int, int]] = []
    active_groups: List[ActiveGroup] = []
    qty_indices_by_period: List[List[int]] = [[] for _ in range(len(demand))]
    current_index = 0
    for period_index, suppliers in enumerate(supplier_period_lists):
        for supplier_index in suppliers:
            count = int(no_of_ranges[supplier_index])
            active_groups.append(
                ActiveGroup(
                    period_index=period_index,
                    supplier_index=supplier_index,
                    start_index=current_index,
                    count=count,
                )
            )
            for range_index in range(count):
                active_entries.append((period_index, supplier_index, range_index))
                qty_indices_by_period[period_index].append(current_index)
                current_index += 1

    total_all_ranges = int(np.sum(no_of_ranges))
    line_starter = np.zeros(len(no_of_ranges), dtype=int)
    running = 0
    for supplier_index, count in enumerate(no_of_ranges):
        line_starter[supplier_index] = running
        running += int(count)

    data = ProblemData(
        shortage_costs=shortage_costs,
        holding_costs=holding_costs,
        demand=demand,
        fixed_costs=fixed_costs,
        wahp=wahp,
        green_weights=green_weights,
        traditional_weights=traditional_weights,
        alpha=alpha,
        initial_inventory=0.0,
        min_quantity=min_quantity,
        price=price,
        max_quantity=max_quantity,
        supplier_period_lists=supplier_period_lists,
        supplier_size_in_each_period=supplier_size_in_each_period,
        no_of_ranges=no_of_ranges,
        active_entries=active_entries,
        active_groups=active_groups,
        qty_indices_by_period=qty_indices_by_period,
        line_starter=line_starter,
        total_all_ranges=total_all_ranges,
    )
    validate_problem_data(data)
    return data


# ---------------------------------------------------------------------------
# Строит MILP-ограничения: min/max диапазонов скидок, баланс спроса по периодам, общий объем закупки, выбор диапазона и взаимоисключение запасов/дефицита.
# ---------------------------------------------------------------------------
def build_model_spec(data: ProblemData, include_anchor: bool = False) -> ModelSpec:
    total_vars = data.total_solver_vars + (1 if include_anchor else 0)
    qty_start = 0
    binary_start = data.total_q_vars
    hold_start = 2 * data.total_q_vars
    short_start = hold_start + data.no_inventory_vars
    hold_bin_start = short_start + data.no_inventory_vars
    short_bin_start = hold_bin_start + data.no_inventory_vars
    anchor_index = short_bin_start + data.no_inventory_vars if include_anchor else None

    very_large = float(np.sum(data.demand))
    very_small = 0.5

    rows: List[np.ndarray] = []
    rhs: List[float] = []

    for idx, (_, supplier_index, range_index) in enumerate(data.active_entries):
        row = np.zeros(total_vars, dtype=float)
        row[qty_start + idx] = 1.0
        row[binary_start + idx] = -float(data.max_quantity[supplier_index][range_index])
        rows.append(row)
        rhs.append(0.0)

    for idx, (_, supplier_index, range_index) in enumerate(data.active_entries):
        row = np.zeros(total_vars, dtype=float)
        row[qty_start + idx] = -1.0
        row[binary_start + idx] = float(data.min_quantity[supplier_index][range_index])
        rows.append(row)
        rhs.append(0.0)

    for period_index in range(data.no_of_periods):
        row = np.zeros(total_vars, dtype=float)
        for qty_index in data.qty_indices_by_period[period_index]:
            row[qty_start + qty_index] = 1.0
        row[hold_start + period_index] = -1.0
        row[short_start + period_index] = -1.0
        if period_index == 0:
            rows.append(row)
            rhs.append(float(data.demand[period_index] - data.initial_inventory))
        else:
            row[hold_start + period_index - 1] = 1.0
            row[short_start + period_index - 1] = 1.0
            rows.append(row)
            rhs.append(float(data.demand[period_index]))

    for period_index in range(data.no_of_periods):
        row = np.zeros(total_vars, dtype=float)
        for qty_index in data.qty_indices_by_period[period_index]:
            row[qty_start + qty_index] = -1.0
        row[hold_start + period_index] = 1.0
        row[short_start + period_index] = 1.0
        if period_index == 0:
            rows.append(row)
            rhs.append(float(-data.demand[period_index] + data.initial_inventory))
        else:
            row[hold_start + period_index - 1] = -1.0
            row[short_start + period_index - 1] = -1.0
            rows.append(row)
            rhs.append(float(-data.demand[period_index]))

    row = np.zeros(total_vars, dtype=float)
    row[qty_start:qty_start + data.total_q_vars] = 1.0
    rows.append(row)
    rhs.append(float(np.sum(data.demand) - data.initial_inventory))

    row = np.zeros(total_vars, dtype=float)
    row[qty_start:qty_start + data.total_q_vars] = -1.0
    rows.append(row)
    rhs.append(float(-(np.sum(data.demand) - data.initial_inventory)))

    for group in data.active_groups:
        row = np.zeros(total_vars, dtype=float)
        start = binary_start + group.start_index
        stop = start + group.count
        row[start:stop] = 1.0
        rows.append(row)
        rhs.append(1.0)

    for period_index in range(data.no_of_periods):
        row = np.zeros(total_vars, dtype=float)
        row[hold_start + period_index] = 1.0
        row[hold_bin_start + period_index] = -very_large
        rows.append(row)
        rhs.append(0.0)

    for period_index in range(data.no_of_periods):
        row = np.zeros(total_vars, dtype=float)
        row[hold_start + period_index] = -1.0
        row[hold_bin_start + period_index] = very_small
        rows.append(row)
        rhs.append(0.0)

    for period_index in range(data.no_of_periods):
        row = np.zeros(total_vars, dtype=float)
        row[short_start + period_index] = 1.0
        row[short_bin_start + period_index] = very_small
        rows.append(row)
        rhs.append(0.0)

    for period_index in range(data.no_of_periods):
        row = np.zeros(total_vars, dtype=float)
        row[short_start + period_index] = -1.0
        row[short_bin_start + period_index] = -very_large
        rows.append(row)
        rhs.append(0.0)

    for period_index in range(data.no_of_periods):
        row = np.zeros(total_vars, dtype=float)
        row[hold_bin_start + period_index] = 1.0
        row[short_bin_start + period_index] = 1.0
        rows.append(row)
        rhs.append(1.0)

    if include_anchor and anchor_index is not None:
        row = np.zeros(total_vars, dtype=float)
        row[anchor_index] = 1.0
        rows.append(row)
        rhs.append(1.0)

    lower_bounds = np.full(total_vars, -np.inf, dtype=float)
    upper_bounds = np.full(total_vars, np.inf, dtype=float)

    lower_bounds[qty_start:binary_start] = 0.0
    upper_bounds[qty_start:binary_start] = np.inf

    lower_bounds[binary_start:hold_start] = 0.0
    upper_bounds[binary_start:hold_start] = 1.0

    lower_bounds[hold_start:short_start] = 0.0
    upper_bounds[hold_start:short_start] = np.inf

    lower_bounds[short_start:hold_bin_start] = -np.inf
    upper_bounds[short_start:hold_bin_start] = 0.0

    lower_bounds[hold_bin_start:short_bin_start] = 0.0
    upper_bounds[hold_bin_start:short_bin_start] = 1.0

    lower_bounds[short_bin_start:short_bin_start + data.no_inventory_vars] = 0.0
    upper_bounds[short_bin_start:short_bin_start + data.no_inventory_vars] = 1.0

    if include_anchor and anchor_index is not None:
        lower_bounds[anchor_index] = 1.0
        upper_bounds[anchor_index] = 1.0

    integrality = np.ones(total_vars, dtype=int)

    return ModelSpec(
        a_ub=np.vstack(rows),
        b_ub=np.asarray(rhs, dtype=float),
        lower_bounds=lower_bounds,
        upper_bounds=upper_bounds,
        integrality=integrality,
        include_anchor=include_anchor,
    )


# ---------------------------------------------------------------------------
# Формирует две базовые целевые функции: стоимость закупок/хранения/дефицита и отрицательную ценность поставщиков для максимизации через минимизацию.
# ---------------------------------------------------------------------------
def single_objective_vectors(data: ProblemData) -> Tuple[np.ndarray, np.ndarray]:
    total_vars = data.total_solver_vars
    cost = np.zeros(total_vars, dtype=float)
    weights = np.zeros(total_vars, dtype=float)

    for idx, (period_index, supplier_index, range_index) in enumerate(data.active_entries):
        cost[idx] = float(data.price[supplier_index][range_index])
        weights[idx] = -(
            float(data.green_weights[supplier_index]) * float(data.wahp[0])
            + float(data.traditional_weights[supplier_index]) * float(data.wahp[1])
        )
        binary_idx = data.total_q_vars + idx
        cost[binary_idx] = float(data.fixed_costs[supplier_index, period_index])

    hold_start = 2 * data.total_q_vars
    short_start = hold_start + data.no_inventory_vars
    for period_index in range(data.no_of_periods):
        cost[hold_start + period_index] = float(data.holding_costs[period_index])
        cost[short_start + period_index] = -float(data.shortage_costs[period_index])

    return cost, weights


# ---------------------------------------------------------------------------
# Добавляет переменную к целевым векторам, чтобы нормировать смешанную многокритериальную цель относительно отдельных оптимумов.
# ---------------------------------------------------------------------------
def mixed_objective_vectors(
    data: ProblemData,
    separate_values: Sequence[float],
) -> Tuple[np.ndarray, np.ndarray]:
    base_cost, base_weights = single_objective_vectors(data)
    cost = np.zeros(data.total_solver_vars + 1, dtype=float)
    weights = np.zeros(data.total_solver_vars + 1, dtype=float)
    cost[:-1] = base_cost
    weights[:-1] = base_weights
    cost[-1] = -float(separate_values[0])
    weights[-1] = -float(separate_values[1])
    return cost, weights


# ---------------------------------------------------------------------------
# Преобразует плоский вектор решателя обратно в матрицу по периодам: строки Q, бинарные выборы, запасы, дефицит и служебные переменные.
# ---------------------------------------------------------------------------
def format_solution_matrix(data: ProblemData, solution: np.ndarray) -> np.ndarray:
    result = np.zeros((2 * data.total_all_ranges + 4, data.no_of_periods), dtype=float)
    idx = 0
    for period_index, supplier_index, range_index in data.active_entries:
        result[data.line_starter[supplier_index] + range_index, period_index] = solution[idx]
        idx += 1

    for period_index, supplier_index, range_index in data.active_entries:
        row_index = data.total_all_ranges + data.line_starter[supplier_index] + range_index
        result[row_index, period_index] = solution[idx]
        idx += 1

    for period_index in range(data.no_of_periods):
        result[2 * data.total_all_ranges, period_index] = solution[idx]
        idx += 1

    for period_index in range(data.no_of_periods):
        result[2 * data.total_all_ranges + 1, period_index] = solution[idx]
        idx += 1

    for period_index in range(data.no_of_periods):
        result[2 * data.total_all_ranges + 2, period_index] = solution[idx]
        idx += 1

    for period_index in range(data.no_of_periods):
        result[2 * data.total_all_ranges + 3, period_index] = solution[idx]
        idx += 1

    return result


# ---------------------------------------------------------------------------
# Убирает численный шум результата: очень маленькие значения делает нулем, почти целые округляет.
# ---------------------------------------------------------------------------
def _result_cell(value: float, zero_tolerance: float = 1e-7) -> float:
    value = float(value)
    if abs(value) < zero_tolerance:
        return 0.0
    if abs(value - round(value)) < zero_tolerance:
        return float(round(value))
    return value


# ---------------------------------------------------------------------------
# Формирует строки листа Plan в Results.xlsx: объемы закупки Q по поставщикам/диапазонам плюс запасы и дефицит.
# ---------------------------------------------------------------------------
def result_plan_rows(data: ProblemData, formatted_result: np.ndarray) -> List[List[CellValue]]:
    rows: List[List[CellValue]] = [
        ["Decision variable", *[f"Period {period_index + 1}" for period_index in range(data.no_of_periods)]]
    ]

    for supplier_index, range_count in enumerate(data.no_of_ranges, start=1):
        start = int(data.line_starter[supplier_index - 1])
        for range_index in range(int(range_count)):
            source_row = start + range_index
            rows.append(
                [
                    f"S{supplier_index} Range {range_index + 1} Q:",
                    *[_result_cell(value) for value in formatted_result[source_row, :]],
                ]
            )

    rows.append(["", *["" for _ in range(data.no_of_periods)]])

    rows.extend(
        [
            [
                "Inventory Q:",
                *[_result_cell(value) for value in formatted_result[2 * data.total_all_ranges, :]],
            ],
            [
                "Shortage Q:",
                *[_result_cell(value) for value in formatted_result[2 * data.total_all_ranges + 1, :]],
            ],
        ]
    )
    return rows


# ---------------------------------------------------------------------------
# Формирует строки листа Evaluation: только общие затраты, веса групп AHP
# и TOPSIS-показатели поставщиков по green/traditional критериям.
# ---------------------------------------------------------------------------
def result_evaluation_rows(
    data: ProblemData,
    evaluation_total: np.ndarray,
) -> List[List[CellValue]]:
    rows: List[List[CellValue]] = [
        ["Indicator", "Value", "Green", "Traditional"],
        ["Total cost", _result_cell(float(evaluation_total[0])), None, None],
        [
            "AHP criteria group weight",
            None,
            _result_cell(float(data.wahp[0])),
            _result_cell(float(data.wahp[1])),
        ],
    ]
    for supplier_index in range(data.no_of_suppliers):
        rows.append(
            [
                f"Supplier {supplier_index + 1} TOPSIS",
                None,
                _result_cell(float(data.green_weights[supplier_index])),
                _result_cell(float(data.traditional_weights[supplier_index])),
            ]
        )
    return rows


# ---------------------------------------------------------------------------
# Создает Results.xlsx с листами Plan и Evaluation, подбирает ширины колонок и фиксирует верхнюю строку/первый столбец.
# ---------------------------------------------------------------------------
def write_results_workbook(
    path: Union[str, Path],
    data: ProblemData,
    formatted_result: np.ndarray,
    evaluation_total: np.ndarray,
) -> None:
    workbook = Workbook()
    try:
        plan_sheet = workbook.active
        plan_sheet.title = "Plan"
        for row in result_plan_rows(data, formatted_result):
            plan_sheet.append(row)

        evaluation_sheet = workbook.create_sheet("Evaluation")
        for row in result_evaluation_rows(data, evaluation_total):
            evaluation_sheet.append(row)

        for worksheet in workbook.worksheets:
            for column_cells in worksheet.columns:
                max_length = max(len(str(cell.value)) if cell.value is not None else 0 for cell in column_cells)
                worksheet.column_dimensions[column_cells[0].column_letter].width = min(max_length + 2, 32)
            worksheet.freeze_panes = "B2"

        workbook.save(path)
    finally:
        workbook.close()


# ---------------------------------------------------------------------------
# Пересчитывает найденное решение в понятные метрики: total cost, weighted value, green/traditional value и отдельные оптимумы.
# ---------------------------------------------------------------------------
def evaluate_solution(
    data: ProblemData,
    solution: np.ndarray,
    separate_values: Sequence[float],
) -> np.ndarray:
    idx = 0
    z_terms: List[float] = []
    w_terms: List[float] = []
    green_weight_terms: List[float] = []
    traditional_weight_terms: List[float] = []

    for _, supplier_index, range_index in data.active_entries:
        quantity = float(solution[idx])
        z_terms.append(float(data.price[supplier_index][range_index]) * quantity)
        w_terms.append(
            (
                float(data.green_weights[supplier_index]) * float(data.wahp[0])
                + float(data.traditional_weights[supplier_index]) * float(data.wahp[1])
            )
            * quantity
        )
        green_weight_terms.append(float(data.green_weights[supplier_index]) * quantity)
        traditional_weight_terms.append(float(data.traditional_weights[supplier_index]) * quantity)
        idx += 1

    for period_index, supplier_index, _ in data.active_entries:
        z_terms.append(float(data.fixed_costs[supplier_index, period_index]) * float(solution[idx]))
        idx += 1

    for period_index in range(data.no_of_periods):
        z_terms.append(float(data.holding_costs[period_index]) * float(solution[idx]))
        idx += 1

    for period_index in range(data.no_of_periods):
        z_terms.append(-float(data.shortage_costs[period_index]) * float(solution[idx]))
        idx += 1

    idx += data.no_of_periods
    idx += data.no_of_periods

    return np.asarray(
        [
            np.sum(z_terms),
            np.sum(w_terms),
            np.sum(green_weight_terms),
            np.sum(traditional_weight_terms),
            float(separate_values[0]),
            float(separate_values[1]),
        ],
        dtype=float,
    )


# ---------------------------------------------------------------------------
# Запускает две отдельные оптимизации: минимизация затрат и максимизация ценности.
# ---------------------------------------------------------------------------
def run_single_objective_model(
    base_dir: Optional[Union[str, Path]] = None,
    data_override: Optional[Dict[str, Sequence[float]]] = None,
    separate_output: str = "SeparateObjectiveValues.xlsx",
    write_results: bool = False,
    input_filename: str = "input/Input.xlsx",
    qdiscount_filename: str = "input/QDiscount.xlsx",
) -> SingleObjectiveRun:
    root = _base_dir(base_dir)
    data = load_problem_data(
        root,
        data_override=data_override,
        input_filename=input_filename,
        qdiscount_filename=qdiscount_filename,
    )
    model = build_model_spec(data, include_anchor=False)
    cost_vector, weight_vector = single_objective_vectors(data)
    x_cost, fval_cost = solve_milp(cost_vector, model)
    x_weight, fval_weight = solve_milp(weight_vector, model)

    separate_values = np.asarray([fval_cost, fval_weight], dtype=float)
    if write_results:
        write_sheet(root / separate_output, separate_values.reshape(-1, 1), sheet_index=1)

    return SingleObjectiveRun(
        data=data,
        cost_vector=cost_vector,
        weight_vector=weight_vector,
        x_cost=x_cost,
        x_weight=x_weight,
        fval_cost=fval_cost,
        fval_weight=fval_weight,
        cost_result=format_solution_matrix(data, x_cost),
        weight_result=format_solution_matrix(data, x_weight),
    )


# ---------------------------------------------------------------------------
# Основной расчет модели: получает отдельные оптимумы, строит смешанную цель с alpha, решает MILP и при необходимости пишет Results.xlsx.
# ---------------------------------------------------------------------------
def run_multi_objective_model(
    base_dir: Optional[Union[str, Path]] = None,
    data_override: Optional[Dict[str, Sequence[float]]] = None,
    separate_output: str = "SeparateObjectiveValues.xlsx",
    results_output: str = "results/Results.xlsx",
    write_results: bool = True,
    write_intermediate: bool = False,
    input_filename: str = "input/Input.xlsx",
    qdiscount_filename: str = "input/QDiscount.xlsx",
) -> MultiObjectiveRun:
    root = _base_dir(base_dir)
    single_run = run_single_objective_model(
        root,
        data_override=data_override,
        separate_output=separate_output,
        write_results=write_intermediate,
        input_filename=input_filename,
        qdiscount_filename=qdiscount_filename,
    )
    data = single_run.data
    separate_values = np.asarray([single_run.fval_cost, single_run.fval_weight], dtype=float)

    model = build_model_spec(data, include_anchor=True)
    mixed_cost, mixed_weights = mixed_objective_vectors(data, separate_values)
    objective_vector = (
        float(data.alpha[1]) * (mixed_cost / separate_values[0])
        - float(data.alpha[0]) * (mixed_weights / separate_values[1])
    )
    solution, objective_value = solve_milp(objective_vector, model)
    formatted_result = format_solution_matrix(data, solution)
    evaluation_total = evaluate_solution(data, solution, separate_values)

    if write_results:
        results_path = _resolve_path(root, results_output)
        write_results_workbook(
            results_path,
            data,
            formatted_result,
            evaluation_total,
        )

    return MultiObjectiveRun(
        data=data,
        separate_values=separate_values,
        objective_vector=objective_vector,
        solution=solution,
        objective_value=objective_value,
        formatted_result=formatted_result,
        evaluation_total=evaluation_total,
    )
