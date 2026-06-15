from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union

import numpy as np

from ahp import AhpResult, run_ahp
from fuzzy_topsis import run_fuzzy_topsis
from supplier_selection_core import (
    MultiObjectiveRun,
    run_multi_objective_model,
)


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config.json"


@dataclass
class PipelineRun:
    ahp_result: AhpResult
    fuzzy_result: Dict[str, object]
    optimization_run: MultiObjectiveRun
    results_path: Path


def project_root(base_dir: Optional[Union[str, Path]] = None) -> Path:
    if base_dir is not None:
        return Path(base_dir).resolve()
    return Path(__file__).resolve().parent


def load_pipeline_config(config_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    path = Path(config_path).resolve() if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def output_name(config: Dict[str, Any], key: str, default: str) -> str:
    return str(config.get("outputs", {}).get(key, default))


def resolve_output_path(root: Path, path_or_name: Union[str, Path]) -> Path:
    path = Path(path_or_name)
    if path.is_absolute():
        return path
    return root / path


def resolve_input_path(root: Path, path_or_name: Union[str, Path]) -> Path:
    path = Path(path_or_name)
    if path.is_absolute():
        return path
    return root / path


def fuzzy_override(fuzzy_result: Dict[str, object]) -> Dict[str, Sequence[float]]:
    return {
        "green_weights": np.asarray(fuzzy_result["green_weights"], dtype=float),
        "traditional_weights": np.asarray(fuzzy_result["traditional_weights"], dtype=float),
    }


def ahp_override(ahp_result: AhpResult) -> Dict[str, Sequence[float]]:
    category_weights = ahp_result.category_weights
    return {
        "WAHP": np.asarray(
            [
                category_weights["green"],
                category_weights["traditional"],
            ],
            dtype=float,
        )
    }


def run_pipeline(
    base_dir: Optional[Union[str, Path]] = None,
    config_path: Optional[Union[str, Path]] = None,
    input_data_path: Optional[Union[str, Path]] = None,
    discount_data_path: Optional[Union[str, Path]] = None,
    expert_data_path: Optional[Union[str, Path]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    write_outputs: Optional[bool] = None,
) -> PipelineRun:
    root = project_root(base_dir)
    output_root = Path(output_dir).resolve() if output_dir is not None else root / "results"
    output_root.mkdir(parents=True, exist_ok=True)
    config = load_pipeline_config(config_path)
    pipeline_config = config.get("pipeline", {})

    input_filename = (
        str(Path(input_data_path).resolve())
        if input_data_path is not None
        else str(config.get("input_filename", "input/Input.xlsx"))
    )
    qdiscount_filename = (
        str(Path(discount_data_path).resolve())
        if discount_data_path is not None
        else str(config.get("qdiscount_filename", "input/QDiscount.xlsx"))
    )
    expert_filename = str(config.get("expert_data_filename", "input/expert_ratings.json"))
    expert_path = (
        Path(expert_data_path).resolve()
        if expert_data_path
        else resolve_input_path(root, expert_filename)
    )
    results_path = resolve_output_path(
        output_root,
        output_name(config, "results", "Results.xlsx"),
    )

    should_write_outputs = (
        bool(pipeline_config.get("write_outputs", True))
        if write_outputs is None
        else write_outputs
    )
    ahp_result = run_ahp(expert_path)
    fuzzy_result = run_fuzzy_topsis(
        expert_data_path=expert_path,
        criteria_weights=ahp_result.criteria_weights,
    )
    override = {**fuzzy_override(fuzzy_result), **ahp_override(ahp_result)}

    optimization_run = run_multi_objective_model(
        base_dir=root,
        data_override=override,
        results_output=str(results_path),
        write_results=should_write_outputs,
        write_intermediate=False,
        input_filename=input_filename,
        qdiscount_filename=qdiscount_filename,
    )

    return PipelineRun(
        ahp_result=ahp_result,
        fuzzy_result=fuzzy_result,
        optimization_run=optimization_run,
        results_path=results_path,
    )
