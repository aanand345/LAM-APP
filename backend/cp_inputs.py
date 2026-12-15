from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CpCondition:
    name: str
    upper_x: np.ndarray
    upper_cp: np.ndarray
    lower_x: np.ndarray
    lower_cp: np.ndarray


def _normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame.columns = [str(column).strip().lower() for column in frame.columns]
    aliases = {
        "case": "condition",
        "condition_id": "condition",
        "x": "x_c",
        "x/c": "x_c",
        "cp_value": "cp",
        "c_p": "cp",
    }
    return frame.rename(columns={k: v for k, v in aliases.items() if k in frame.columns})


def _json_frame(path: Path) -> pd.DataFrame:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return pd.DataFrame(data)
    if not isinstance(data, dict):
        raise ValueError("Cp JSON must contain a list of rows or a conditions object.")
    if "conditions" not in data:
        return pd.DataFrame(data.get("pressure_data", data))
    rows = []
    for index, condition in enumerate(data["conditions"], start=1):
        name = condition.get("condition", condition.get("name", index))
        for point in condition.get("pressure_data", condition.get("points", [])):
            row = dict(point)
            row["condition"] = name
            rows.append(row)
    return pd.DataFrame(rows)


def _surface_arrays(group: pd.DataFrame, name: str) -> CpCondition:
    if not {"x_c", "cp"}.issubset(group.columns):
        raise ValueError("Cp data requires x_c and cp columns.")
    clean = group.dropna(subset=["x_c", "cp"]).copy()
    if "surface" in clean.columns:
        surface = clean["surface"].astype(str).str.lower().str.strip()
        upper = clean.loc[surface.str.startswith("u"), ["x_c", "cp"]].to_numpy(float)
        lower = clean.loc[surface.str.startswith("l"), ["x_c", "cp"]].to_numpy(float)
    else:
        points = clean[["x_c", "cp"]].to_numpy(float)
        if len(points) < 5:
            raise ValueError(f"Cp condition '{name}' contains too few points.")
        leading_edge = int(np.argmin(points[:, 0]))
        upper = points[: leading_edge + 1]
        lower = points[leading_edge:]
    if len(upper) < 2 or len(lower) < 2:
        raise ValueError(
            f"Cp condition '{name}' needs upper and lower surface data. "
            "Include a surface column containing upper/lower."
        )

    def sorted_unique(points):
        order = np.argsort(points[:, 0])
        x, cp = points[order, 0], points[order, 1]
        unique_x, inverse = np.unique(x, return_inverse=True)
        sums = np.zeros_like(unique_x)
        counts = np.zeros_like(unique_x)
        np.add.at(sums, inverse, cp)
        np.add.at(counts, inverse, 1)
        return unique_x, sums / counts

    upper_x, upper_cp = sorted_unique(upper)
    lower_x, lower_cp = sorted_unique(lower)
    if upper_x[0] > 0.01 or upper_x[-1] < 0.99 or lower_x[0] > 0.01 or lower_x[-1] < 0.99:
        raise ValueError(f"Cp condition '{name}' must span x/c = 0 to 1 on both surfaces.")
    return CpCondition(str(name), upper_x, upper_cp, lower_x, lower_cp)


def load_cp_file(path_text: str) -> list[CpCondition]:
    path = Path(path_text).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Target Cp file not found: {path}")
    if path.suffix.lower() == ".csv":
        frame = pd.read_csv(path)
    elif path.suffix.lower() == ".json":
        frame = _json_frame(path)
    else:
        raise ValueError("Target Cp data must be a .csv or .json file.")
    frame = _normalize_columns(frame)
    if "condition" not in frame.columns:
        frame["condition"] = "1"
    conditions = [
        _surface_arrays(group, str(name))
        for name, group in frame.groupby("condition", sort=False)
    ]
    if not conditions:
        raise ValueError("No pressure-distribution conditions were found in the file.")
    return conditions


def interpolate_condition(condition: CpCondition, model_x: np.ndarray) -> np.ndarray:
    """Map uploaded upper/lower Cp data to the LAM surface ordering and grid."""
    if len(model_x) % 2:
        raise ValueError("The LAM pressure grid must contain equal upper/lower halves.")
    split = len(model_x) // 2
    upper_x = model_x[:split]
    lower_x = model_x[split:]
    upper = np.interp(upper_x, condition.upper_x, condition.upper_cp)
    lower = np.interp(lower_x, condition.lower_x, condition.lower_cp)
    return np.concatenate([upper, lower])
