from __future__ import annotations

import json
import os
import queue
import threading
import traceback
from pathlib import Path
from typing import Any, Iterable, Optional

import tkinter as tk
from tkinter import filedialog, messagebox, ttk


PROJECT_ROOT = Path(__file__).resolve().parent
INPUT_DIR = PROJECT_ROOT / "input"
RESULTS_DIR = PROJECT_ROOT / "results"
CONFIG_PATH = PROJECT_ROOT / "config.json"


# ---------------------------------------------------------------------------
# Главное окно tkinter: хранит выбранные пути, таблицы результата, кнопку запуска, прогресс и очередь фонового потока.
# ---------------------------------------------------------------------------
class SupplierSelectionApp(tk.Tk):
    # ---------------------------------------------------------------------------
    # Инициализирует окно: размеры, заголовок, пути по умолчанию, текст статуса, очередь потока и построение интерфейса.
    # ---------------------------------------------------------------------------
    def __init__(self) -> None:
        super().__init__()
        self.title("Многокритериальный выбор поставщиков")
        self.geometry("980x680")
        self.minsize(860, 560)

        self.input_path = tk.StringVar(value=self._default_file("Input.xlsx"))
        self.discount_path = tk.StringVar(value=self._default_file("QDiscount.xlsx"))
        self.expert_path = tk.StringVar(value=self._default_file("expert_ratings.json"))
        self.status_text = tk.StringVar(value="Выберите файлы и запустите расчёт.")

        self.worker_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self.results_path: Optional[Path] = None

        self._configure_style()
        self._build_layout()

    # ---------------------------------------------------------------------------
    # Возвращает путь к файлу из input, если он существует, чтобы пользователь не выбирал стандартные файлы вручную.
    # ---------------------------------------------------------------------------
    def _default_file(self, filename: str) -> str:
        path = INPUT_DIR / filename
        return str(path) if path.exists() else ""

    # ---------------------------------------------------------------------------
    # Настраивает внешний вид ttk-элементов: заголовок, статус и кнопку расчета.
    # ---------------------------------------------------------------------------
    def _configure_style(self) -> None:
        style = ttk.Style(self)
        style.configure("TFrame", padding=0)
        style.configure("Header.TLabel", font=("Segoe UI", 15, "bold"))
        style.configure("Status.TLabel", foreground="#3f4a5a")
        style.configure("Run.TButton", font=("Segoe UI", 10, "bold"))

    # ---------------------------------------------------------------------------
    # Собирает интерфейс: три строки выбора файлов, кнопки расчета/открытия результата, прогресс и вкладки Plan/Evaluation.
    # ---------------------------------------------------------------------------
    def _build_layout(self) -> None:
        root = ttk.Frame(self, padding=18)
        root.pack(fill=tk.BOTH, expand=True)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(2, weight=1)

        header = ttk.Label(root, text="Расчёт выбора поставщиков", style="Header.TLabel")
        header.grid(row=0, column=0, sticky="w")

        form = ttk.LabelFrame(root, text="Входные файлы", padding=12)
        form.grid(row=1, column=0, sticky="ew", pady=(14, 12))
        form.columnconfigure(1, weight=1)

        self._file_row(
            form,
            row=0,
            label="Входные данные",
            variable=self.input_path,
            filetypes=[("Excel files", "*.xlsx *.xlsm"), ("All files", "*.*")],
        )
        self._file_row(
            form,
            row=1,
            label="Скидки",
            variable=self.discount_path,
            filetypes=[("Excel files", "*.xlsx *.xlsm"), ("All files", "*.*")],
        )
        self._file_row(
            form,
            row=2,
            label="Экспертные оценки",
            variable=self.expert_path,
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
        )

        actions = ttk.Frame(form)
        actions.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(12, 0))
        actions.columnconfigure(2, weight=1)

        self.run_button = ttk.Button(
            actions,
            text="Рассчитать",
            style="Run.TButton",
            command=self.start_calculation,
        )
        self.run_button.grid(row=0, column=0, sticky="w")

        self.open_results_button = ttk.Button(
            actions,
            text="Открыть Results.xlsx",
            command=lambda: self.open_path(self.results_path),
            state=tk.DISABLED,
        )
        self.open_results_button.grid(row=0, column=1, sticky="w", padx=(10, 0))

        output = ttk.Frame(root)
        output.grid(row=2, column=0, sticky="nsew")
        output.rowconfigure(0, weight=1)
        output.columnconfigure(0, weight=1)

        self.notebook = ttk.Notebook(output)
        self.notebook.grid(row=0, column=0, sticky="nsew")

        self.plan_tree = self._tree_tab(
            "План закупок",
            columns=("variable",),
            headings=("Показатель",),
            widths=(260,),
        )
        self.evaluation_tree = self._tree_tab(
            "Итоги",
            columns=("indicator", "value", "green", "traditional"),
            headings=("Показатель", "Значение", "Green", "Traditional"),
            widths=(300, 180, 180, 180),
        )

        status = ttk.Label(root, textvariable=self.status_text, style="Status.TLabel")
        status.grid(row=3, column=0, sticky="ew", pady=(10, 0))

    # ---------------------------------------------------------------------------
    # Создает одну строку выбора файла: подпись, поле пути и кнопку, которая открывает стандартный Windows-диалог.
    # ---------------------------------------------------------------------------
    def _file_row(
        self,
        parent: ttk.Frame,
        row: int,
        label: str,
        variable: tk.StringVar,
        filetypes: list[tuple[str, str]],
    ) -> None:
        parent.rowconfigure(row, pad=6)
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 10))
        entry = ttk.Entry(parent, textvariable=variable)
        entry.grid(row=row, column=1, sticky="ew")
        ttk.Button(
            parent,
            text="Выбрать...",
            command=lambda: self.select_file(variable, filetypes),
        ).grid(row=row, column=2, sticky="e", padx=(10, 0))

    # ---------------------------------------------------------------------------
    # Создает вкладку с таблицей Treeview и полосами прокрутки. Так показываются план закупок и итоги.
    # ---------------------------------------------------------------------------
    def _tree_tab(
        self,
        title: str,
        columns: tuple[str, ...],
        headings: tuple[str, ...],
        widths: tuple[int, ...],
    ) -> ttk.Treeview:
        frame = ttk.Frame(self.notebook, padding=8)
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        self.notebook.add(frame, text=title)

        tree = ttk.Treeview(frame, columns=columns, show="headings", height=12)
        self._configure_tree(tree, columns, headings, widths)

        y_scrollbar = ttk.Scrollbar(frame, orient=tk.VERTICAL, command=tree.yview)
        x_scrollbar = ttk.Scrollbar(frame, orient=tk.HORIZONTAL, command=tree.xview)
        tree.configure(yscrollcommand=y_scrollbar.set, xscrollcommand=x_scrollbar.set)
        tree.grid(row=0, column=0, sticky="nsew")
        y_scrollbar.grid(row=0, column=1, sticky="ns")
        x_scrollbar.grid(row=1, column=0, sticky="ew")
        return tree

    # ---------------------------------------------------------------------------
    # Задает колонки таблицы, заголовки, ширины и центрирование значений.
    # ---------------------------------------------------------------------------
    def _configure_tree(
        self,
        tree: ttk.Treeview,
        columns: tuple[str, ...],
        headings: tuple[str, ...],
        widths: tuple[int, ...],
    ) -> None:
        tree.configure(columns=columns, displaycolumns=columns)
        for column, heading, width in zip(columns, headings, widths):
            tree.heading(column, text=heading)
            tree.column(column, width=width, minwidth=80, anchor=tk.CENTER, stretch=True)

    # ---------------------------------------------------------------------------
    # Открывает filedialog.askopenfilename и записывает выбранный путь в нужное поле.
    # ---------------------------------------------------------------------------
    def select_file(self, variable: tk.StringVar, filetypes: list[tuple[str, str]]) -> None:
        initial = Path(variable.get()).parent if variable.get() else PROJECT_ROOT
        selected = filedialog.askopenfilename(
            title="Выберите файл",
            initialdir=str(initial if initial.exists() else PROJECT_ROOT),
            filetypes=filetypes,
        )
        if selected:
            variable.set(selected)

    # ---------------------------------------------------------------------------
    # Нажатие “Рассчитать”: проверяет существование и структуру файлов, блокирует кнопку, очищает таблицы и запускает поток расчета.
    # ---------------------------------------------------------------------------
    def start_calculation(self) -> None:
        try:
            input_path = self._existing_path(self.input_path.get(), "входных данных")
            discount_path = self._existing_path(self.discount_path.get(), "скидок")
            expert_path = self._existing_path(self.expert_path.get(), "экспертных оценок")
        except ValueError as exc:
            messagebox.showerror("Не выбран файл", str(exc))
            return

        try:
            self._validate_selected_files(input_path, discount_path, expert_path)
        except ValueError as exc:
            messagebox.showerror("Ошибка входных данных", str(exc))
            return

        self.run_button.configure(state=tk.DISABLED)
        self.open_results_button.configure(state=tk.DISABLED)
        self.results_path = None
        self.status_text.set("Расчёт выполняется...")
        self._clear_trees()

        worker = threading.Thread(
            target=self._run_pipeline_worker,
            args=(input_path, discount_path, expert_path),
            daemon=True,
        )
        worker.start()
        self.after(100, self._poll_worker_queue)

    # ---------------------------------------------------------------------------
    # Фоновый поток расчета: вызывает run_pipeline с выбранными файлами и кладет success/error в очередь GUI.
    # ---------------------------------------------------------------------------
    def _run_pipeline_worker(self, input_path: Path, discount_path: Path, expert_path: Path) -> None:
        try:
            from pipeline import run_pipeline

            run = run_pipeline(
                config_path=CONFIG_PATH,
                input_data_path=input_path,
                discount_data_path=discount_path,
                expert_data_path=expert_path,
                output_dir=RESULTS_DIR,
                write_outputs=True,
            )
            self.worker_queue.put(("success", run))
        except Exception:
            self.worker_queue.put(("error", traceback.format_exc()))

    # ---------------------------------------------------------------------------
    # Проверяет очередь фонового потока. Если расчет еще идет, планирует следующую проверку; если завершился, обновляет интерфейс.
    # ---------------------------------------------------------------------------
    def _poll_worker_queue(self) -> None:
        try:
            kind, payload = self.worker_queue.get_nowait()
        except queue.Empty:
            self.after(100, self._poll_worker_queue)
            return

        self.run_button.configure(state=tk.NORMAL)

        if kind == "success":
            self._show_run(payload)
            self.status_text.set("Расчёт завершён. Подробный план сохранён в Excel.")
            return

        self.status_text.set("Расчёт завершился с ошибкой.")
        messagebox.showerror("Ошибка расчёта", str(payload))

    # ---------------------------------------------------------------------------
    # Обрабатывает успешный PipelineRun: запоминает Results.xlsx, включает кнопку открытия и заполняет вкладки результата.
    # ---------------------------------------------------------------------------
    def _show_run(self, run: Any) -> None:
        self.results_path = Path(run.results_path) if getattr(run, "results_path", None) else None

        self.open_results_button.configure(
            state=tk.NORMAL if self.results_path and self.results_path.exists() else tk.DISABLED
        )

        self._fill_plan(run)
        self._fill_evaluation(run)

    # ---------------------------------------------------------------------------
    # Берет строки плана из supplier_selection_core.result_plan_rows и перестраивает таблицу Plan под число периодов.
    # ---------------------------------------------------------------------------
    def _fill_plan(self, run: Any) -> None:
        from supplier_selection_core import result_plan_rows

        plan_rows = result_plan_rows(
            run.optimization_run.data,
            run.optimization_run.formatted_result,
        )
        header = [str(value) for value in plan_rows[0]]
        columns = tuple(f"col_{index}" for index in range(len(header)))
        widths = tuple([260] + [120 for _ in header[1:]])
        self._configure_tree(self.plan_tree, columns, tuple(header), widths)
        self._replace_rows(self.plan_tree, self._format_plan_rows(plan_rows[1:]))

    # ---------------------------------------------------------------------------
    # Показывает на вкладке итогов только общие затраты, веса групп AHP
    # и TOPSIS-показатели ценности поставщиков по green/traditional критериям.
    # ---------------------------------------------------------------------------
    def _fill_evaluation(self, run: Any) -> None:
        optimization_run = run.optimization_run
        evaluation = optimization_run.evaluation_total
        category_weights = run.ahp_result.category_weights
        fuzzy_result = run.fuzzy_result
        suppliers = list(fuzzy_result["suppliers"])
        green_scores = fuzzy_result["green"]["scores"]
        traditional_scores = fuzzy_result["traditional"]["scores"]

        rows = [
            ("Общие затраты", self._fmt(evaluation[0], 2), "", ""),
            (
                "Вес группы критериев AHP",
                "",
                self._fmt(category_weights["green"], 6),
                self._fmt(category_weights["traditional"], 6),
            ),
        ]
        for supplier in suppliers:
            rows.append(
                (
                    f"{supplier} TOPSIS",
                    "",
                    self._fmt(green_scores[supplier], 6),
                    self._fmt(traditional_scores[supplier], 6),
                )
            )
        self._replace_rows(self.evaluation_tree, rows)

    # ---------------------------------------------------------------------------
    # Фильтрует план для интерфейса: убирает нулевые закупки, оставляет запасы/дефицит, вставляет разделители между поставщиками и форматирует числа целыми.
    # ---------------------------------------------------------------------------
    def _format_plan_rows(self, rows: Iterable[Iterable[Any]]) -> list[tuple[str, ...]]:
        formatted_rows: list[tuple[str, ...]] = []
        previous_supplier: Optional[str] = None
        purchase_rows_count = 0
        for row in rows:
            row_values = list(row)
            label = str(row_values[0]) if row_values else ""
            current_supplier = self._supplier_from_plan_label(label)
            is_purchase_row = current_supplier is not None
            if is_purchase_row and not self._row_has_nonzero_values(row_values):
                continue
            if not is_purchase_row and not label.strip():
                continue
            if label.strip() == "Inventory Q:" and formatted_rows:
                formatted_rows.append(tuple(["-" * 28 for _ in row_values]))
            if (
                current_supplier is not None
                and previous_supplier is not None
                and current_supplier != previous_supplier
            ):
                formatted_rows.append(tuple(["-" * 28 for _ in row_values]))
            if current_supplier is not None:
                previous_supplier = current_supplier
                purchase_rows_count += 1
            formatted_rows.append(
                tuple(
                    self._fmt_integer(value)
                    if isinstance(value, (int, float))
                    else str(value)
                    for value in row_values
                )
            )
        if purchase_rows_count == 0:
            formatted_rows.insert(0, ("Нет ненулевых закупок",))
        return formatted_rows

    # ---------------------------------------------------------------------------
    # Определяет номер поставщика по подписи строки вида “S1 Range 1 Q:”. Это нужно для разделителей между поставщиками.
    # ---------------------------------------------------------------------------
    def _supplier_from_plan_label(self, label: str) -> Optional[str]:
        parts = label.split()
        if len(parts) >= 3 and parts[0].startswith("S") and parts[1] == "Range":
            return parts[0]
        return None

    # ---------------------------------------------------------------------------
    # Проверяет строку закупки: если во всех периодах нули, строка не показывается в интерфейсе.
    # ---------------------------------------------------------------------------
    def _row_has_nonzero_values(self, row_values: list[Any]) -> bool:
        for value in row_values[1:]:
            try:
                if abs(float(value)) > 1e-7:
                    return True
            except (TypeError, ValueError):
                continue
        return False

    # ---------------------------------------------------------------------------
    # Форматирует значения плана как целые числа, чтобы пользователь видел объемы закупки без дробного шума.
    # ---------------------------------------------------------------------------
    def _fmt_integer(self, value: Any) -> str:
        try:
            return str(int(round(float(value))))
        except (TypeError, ValueError):
            return str(value)

    # ---------------------------------------------------------------------------
    # Полностью очищает Treeview и вставляет новые строки результата.
    # ---------------------------------------------------------------------------
    def _replace_rows(self, tree: ttk.Treeview, rows: Iterable[tuple[Any, ...]]) -> None:
        for item in tree.get_children():
            tree.delete(item)
        for row in rows:
            tree.insert("", tk.END, values=row)

    # ---------------------------------------------------------------------------
    # Очищает обе вкладки перед новым запуском расчета.
    # ---------------------------------------------------------------------------
    def _clear_trees(self) -> None:
        for tree in (self.plan_tree, self.evaluation_tree):
            for item in tree.get_children():
                tree.delete(item)

    # ---------------------------------------------------------------------------
    # Проверяет, что поле файла заполнено и путь существует; иначе дает понятную ошибку пользователю.
    # ---------------------------------------------------------------------------
    def _existing_path(self, value: str, label: str) -> Path:
        if not value.strip():
            raise ValueError(f"Укажите файл {label}.")
        path = Path(value).expanduser().resolve()
        if not path.exists():
            raise ValueError(f"Файл {label} не найден:\n{path}")
        return path

    # ---------------------------------------------------------------------------
    # Запускает три проверки: входной Excel, Excel со скидками и JSON экспертных оценок.
    # ---------------------------------------------------------------------------
    def _validate_selected_files(self, input_path: Path, discount_path: Path, expert_path: Path) -> None:
        self._validate_input_workbook(input_path)
        self._validate_discount_workbook(discount_path)
        self._validate_expert_json(expert_path)

    # ---------------------------------------------------------------------------
    # Проверяет Input.xlsx: листы D/H/S/CF/List, наличие спроса и новый формат List как 5 столбцов Supplier 1-5 со значениями 0/1.
    # ---------------------------------------------------------------------------
    def _validate_input_workbook(self, input_path: Path) -> None:
        try:
            from openpyxl import load_workbook
        except ImportError as exc:
            raise ValueError("Для проверки Excel-файлов нужен пакет openpyxl.") from exc

        workbook = load_workbook(input_path, read_only=True, data_only=True)
        try:
            required_sheets = {"D", "H", "S", "CF", "List"}
            missing_sheets = required_sheets - set(workbook.sheetnames)
            if missing_sheets:
                raise ValueError(
                    "Во входном Excel-файле не хватает листов: "
                    + ", ".join(sorted(missing_sheets))
                )

            demand_rows = self._numeric_rows(workbook["D"])
            if not demand_rows:
                raise ValueError("Лист D должен содержать спрос по периодам.")

            availability_rows = self._availability_rows(workbook["List"])
            if not availability_rows:
                raise ValueError("Лист List должен содержать матрицу доступности поставщиков 0/1.")
            if len(availability_rows) != len(demand_rows):
                raise ValueError(
                    "Количество строк доступности на листе List должно совпадать "
                    "с количеством периодов на листе D."
                )
            for row_index, row in enumerate(availability_rows, start=1):
                if len(row) != 5:
                    raise ValueError("Лист List должен содержать 5 столбцов Supplier 1-5.")
                if any(value not in (0, 1) for value in row):
                    raise ValueError("На листе List доступность должна задаваться только 0 или 1.")
                if not any(value == 1 for value in row):
                    raise ValueError(f"В периоде {row_index} должен быть доступен хотя бы один поставщик.")
        finally:
            workbook.close()

    # ---------------------------------------------------------------------------
    # Проверяет QDiscount.xlsx: ровно 5 листов поставщиков, минимум три числовых столбца и корректные min/price/max диапазоны.
    # ---------------------------------------------------------------------------
    def _validate_discount_workbook(self, discount_path: Path) -> None:
        try:
            from openpyxl import load_workbook
        except ImportError as exc:
            raise ValueError("Для проверки Excel-файлов нужен пакет openpyxl.") from exc

        workbook = load_workbook(discount_path, read_only=True, data_only=True)
        try:
            if len(workbook.sheetnames) != 5:
                raise ValueError("Файл скидок должен содержать ровно 5 листов поставщиков.")
            for sheet_name in workbook.sheetnames:
                rows = self._numeric_rows(workbook[sheet_name])
                if not rows:
                    raise ValueError(f"Лист {sheet_name} в файле скидок пуст.")
                for row_number, row in enumerate(rows, start=1):
                    if len(row) < 3:
                        raise ValueError(
                            f"Лист {sheet_name}, строка {row_number}: "
                            "нужны минимум, цена и максимум диапазона."
                        )
                    minimum, price, maximum = row[:3]
                    if minimum < 0 or price < 0 or maximum < 0:
                        raise ValueError(f"Лист {sheet_name}, строка {row_number}: значения не должны быть отрицательными.")
                    if minimum > maximum:
                        raise ValueError(f"Лист {sheet_name}, строка {row_number}: минимум диапазона больше максимума.")
        finally:
            workbook.close()

    # ---------------------------------------------------------------------------
    # Проверяет expert_ratings.json до запуска: 5 поставщиков, группы green/traditional, оценки экспертов и AHP-матрицы для групп/критериев.
    # ---------------------------------------------------------------------------
    def _validate_expert_json(self, expert_path: Path) -> None:
        try:
            with expert_path.open("r", encoding="utf-8") as file:
                data = json.load(file)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Файл экспертных оценок содержит некорректный JSON: {exc}") from exc

        required_sections = {"linguistic_scale", "suppliers", "ahp_expert_comparisons", "groups"}
        missing_sections = required_sections - set(data)
        if missing_sections:
            raise ValueError(
                "В JSON экспертных оценок не хватает разделов: "
                + ", ".join(sorted(missing_sections))
            )

        suppliers = data["suppliers"]
        if len(suppliers) != 5:
            raise ValueError("В JSON экспертных оценок должно быть ровно 5 поставщиков.")

        groups = data["groups"]
        for group_name in ("green", "traditional"):
            if group_name not in groups:
                raise ValueError(f"В JSON экспертных оценок нет группы {group_name}.")
            group = groups[group_name]
            if not group.get("criteria"):
                raise ValueError(f"В группе {group_name} должен быть список критериев.")
            if not group.get("experts"):
                raise ValueError(f"В группе {group_name} должны быть оценки экспертов.")
            for expert_name, ratings in group["experts"].items():
                for supplier in suppliers:
                    if supplier not in ratings:
                        raise ValueError(f"{expert_name} не оценил {supplier} в группе {group_name}.")

        if not data["ahp_expert_comparisons"]:
            raise ValueError("В JSON должны быть AHP-матрицы хотя бы одного эксперта.")
        for expert_name, comparison in data["ahp_expert_comparisons"].items():
            if "group_importance" not in comparison:
                raise ValueError(f"{expert_name}: нет AHP-матрицы важности групп.")
            if "criteria_importance" not in comparison:
                raise ValueError(f"{expert_name}: нет AHP-матриц важности критериев.")
            for group_name in ("green", "traditional"):
                if group_name not in comparison["criteria_importance"]:
                    raise ValueError(f"{expert_name}: нет AHP-матрицы критериев для группы {group_name}.")

    # ---------------------------------------------------------------------------
    # Служебное чтение Excel для GUI-валидации: возвращает только числовые значения строк.
    # ---------------------------------------------------------------------------
    def _numeric_rows(self, worksheet: Any) -> list[list[float]]:
        rows: list[list[float]] = []
        for row in worksheet.iter_rows(values_only=True):
            values = [
                float(cell)
                for cell in row
                if isinstance(cell, (int, float)) and not isinstance(cell, bool)
            ]
            if values:
                rows.append(values)
        return rows

    # ---------------------------------------------------------------------------
    # Служебное чтение List: берет последние 5 числовых значений строки и принимает их как доступность Supplier 1-5, если это 0/1.
    # ---------------------------------------------------------------------------
    def _availability_rows(self, worksheet: Any) -> list[list[int]]:
        rows: list[list[int]] = []
        for row in worksheet.iter_rows(values_only=True):
            numeric_values = [
                int(cell)
                for cell in row
                if isinstance(cell, (int, float)) and not isinstance(cell, bool)
            ]
            if len(numeric_values) >= 5:
                candidate = numeric_values[-5:]
                if all(value in (0, 1) for value in candidate):
                    rows.append(candidate)
        return rows

    # ---------------------------------------------------------------------------
    # Открывает Results.xlsx через os.startfile, если результат уже создан.
    # ---------------------------------------------------------------------------
    def open_path(self, path: Optional[Path]) -> None:
        if path is None or not path.exists():
            messagebox.showwarning("Файл не найден", "Сначала выполните расчёт.")
            return
        os.startfile(str(path))

    # ---------------------------------------------------------------------------
    # Форматирует числа вкладки Evaluation с заданным числом знаков и пробелами как разделителями тысяч.
    # ---------------------------------------------------------------------------
    def _fmt(self, value: Any, digits: int = 6) -> str:
        try:
            return f"{float(value):,.{digits}f}".replace(",", " ")
        except (TypeError, ValueError):
            return str(value)


# ---------------------------------------------------------------------------
# Запускает только графический интерфейс. Здесь нет консольных аргументов:
# файл можно открыть через Run в IDE, и сразу появится окно программы.
# ---------------------------------------------------------------------------
def launch_gui() -> None:
    app = SupplierSelectionApp()
    app.mainloop()


if __name__ == "__main__":
    launch_gui()
