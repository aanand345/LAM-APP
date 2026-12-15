from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch


if getattr(sys, "frozen", False):
    RESOURCE_ROOT = Path(sys._MEIPASS)
else:
    RESOURCE_ROOT = Path(__file__).resolve().parents[1]

AIRFOIL_LIBRARY_ROOT = RESOURCE_ROOT / "airfoil_library"
LAM_X = np.array(
    [
        0.0, 0.0025, 0.0075, 0.01, 0.015, 0.02, 0.025, 0.05,
        0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
        0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0,
    ],
    dtype=float,
)

COMMON_AIRFOILS = {
    "SC1095": "sc1095.dat",
    "NACA 64A410": "naca64a410.dat",
    "NASA SC(3)-0712(B)": "nasa_sc3_0712b.dat",
    "NACA 0012": "naca0012.dat",
}

DEFAULT_CST_UPPER = (
    "0.17234771, 0.15459715, 0.16939927, 0.13652311, "
    "0.15903295, 0.13389023, 0.14641684, 0.14400791"
)
DEFAULT_CST_LOWER = DEFAULT_CST_UPPER
NACA_SERIES = ["NACA 4-digit series", "NACA 5-digit series"]


@dataclass
class AirfoilDefinition:
    name: str
    coordinates: torch.Tensor  # 56 values: upper then lower at LAM_X


def _split_selig_coordinates(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if points.ndim != 2 or points.shape[1] < 2 or len(points) < 5:
        raise ValueError("The airfoil coordinate set must contain at least five x/y rows.")
    points = points[:, :2].astype(float)
    leading_edge = int(np.argmin(points[:, 0]))
    upper = points[: leading_edge + 1]
    lower = points[leading_edge:]
    return upper, lower


def _interpolate_surface(points: np.ndarray) -> np.ndarray:
    points = points[np.isfinite(points).all(axis=1)]
    order = np.argsort(points[:, 0])
    x = points[order, 0]
    y = points[order, 1]
    unique_x, inverse = np.unique(x, return_inverse=True)
    unique_y = np.zeros_like(unique_x)
    counts = np.zeros_like(unique_x)
    np.add.at(unique_y, inverse, y)
    np.add.at(counts, inverse, 1)
    unique_y /= counts
    if unique_x[0] > 0.001 or unique_x[-1] < 0.999:
        raise ValueError("Airfoil x/c coordinates must span the chord from 0 to 1.")
    return np.interp(LAM_X, unique_x, unique_y)


def _definition_from_surfaces(name: str, upper: np.ndarray, lower: np.ndarray) -> AirfoilDefinition:
    upper_y = _interpolate_surface(upper)
    lower_y = _interpolate_surface(lower)
    coordinates = torch.tensor(np.concatenate([upper_y, lower_y]), dtype=torch.float64)
    return AirfoilDefinition(name=name, coordinates=coordinates)


def load_common_airfoils(names: list[str]) -> list[AirfoilDefinition]:
    if not names:
        raise ValueError("Select at least one common airfoil.")
    definitions = []
    for name in names:
        if name not in COMMON_AIRFOILS:
            raise ValueError(f"Unknown common airfoil: {name}")
        path = AIRFOIL_LIBRARY_ROOT / COMMON_AIRFOILS[name]
        rows = []
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines()[1:]:
            fields = line.replace(",", " ").split()
            if len(fields) >= 2:
                try:
                    rows.append((float(fields[0]), float(fields[1])))
                except ValueError:
                    continue
        upper, lower = _split_selig_coordinates(np.asarray(rows, dtype=float))
        definitions.append(_definition_from_surfaces(name, upper, lower))
    return definitions


def parse_cst_coefficients(text: str, label: str) -> np.ndarray:
    try:
        values = np.asarray(
            [float(value.strip()) for value in text.split(",") if value.strip()],
            dtype=float,
        )
    except ValueError as exc:
        raise ValueError(f"{label} CST coefficients must be comma-separated numbers.") from exc
    if len(values) < 2:
        raise ValueError(f"Enter at least two {label} CST coefficients.")
    return values


def _cst_surface(x: np.ndarray, coefficients: np.ndarray, trailing_edge: float, sign: float) -> np.ndarray:
    order = len(coefficients) - 1
    bernstein = np.stack(
        [
            math.comb(order, index) * x**index * (1 - x) ** (order - index)
            for index in range(order + 1)
        ],
        axis=1,
    )
    class_function = np.sqrt(x) * (1 - x)
    return sign * class_function * (bernstein @ coefficients) + x * trailing_edge


def airfoil_from_cst(
    name: str,
    upper_text: str,
    lower_text: str,
    upper_trailing_edge: float,
    lower_trailing_edge: float,
) -> AirfoilDefinition:
    upper_coefficients = parse_cst_coefficients(upper_text, "upper-surface")
    lower_coefficients = parse_cst_coefficients(lower_text, "lower-surface")
    upper = _cst_surface(LAM_X, upper_coefficients, float(upper_trailing_edge), 1.0)
    lower = _cst_surface(LAM_X, lower_coefficients, float(lower_trailing_edge), -1.0)
    if np.any(upper < lower):
        raise ValueError("The CST upper surface crosses below the lower surface.")
    return AirfoilDefinition(
        name=(name or "Custom CST").strip(),
        coordinates=torch.tensor(np.concatenate([upper, lower]), dtype=torch.float64),
    )


def _naca_thickness(x: np.ndarray, thickness: float) -> np.ndarray:
    """Closed-trailing-edge NACA thickness distribution."""
    return 5.0 * thickness * (
        0.2969 * np.sqrt(x)
        - 0.1260 * x
        - 0.3516 * x**2
        + 0.2843 * x**3
        - 0.1036 * x**4
    )


def _naca_surfaces_from_camber(
    x: np.ndarray, camber: np.ndarray, slope: np.ndarray, thickness: float
) -> tuple[np.ndarray, np.ndarray]:
    theta = np.arctan(slope)
    yt = _naca_thickness(x, thickness)
    upper = np.column_stack((x - yt * np.sin(theta), camber + yt * np.cos(theta)))
    lower = np.column_stack((x + yt * np.sin(theta), camber - yt * np.cos(theta)))
    return upper, lower


def _naca_four_digit(code: str) -> AirfoilDefinition:
    if len(code) != 4 or not code.isdigit():
        raise ValueError("A NACA 4-digit code must contain exactly four digits, such as 2412.")
    maximum_camber = int(code[0]) / 100.0
    camber_position = int(code[1]) / 10.0
    thickness = int(code[2:]) / 100.0
    if thickness <= 0:
        raise ValueError("The NACA thickness digits must be greater than zero.")

    x = np.linspace(0.0, 1.0, 1201)
    camber = np.zeros_like(x)
    slope = np.zeros_like(x)
    if maximum_camber > 0:
        if camber_position <= 0:
            raise ValueError("A cambered NACA 4-digit airfoil needs a nonzero camber position.")
        front = x < camber_position
        camber[front] = maximum_camber / camber_position**2 * (
            2 * camber_position * x[front] - x[front] ** 2
        )
        slope[front] = 2 * maximum_camber / camber_position**2 * (
            camber_position - x[front]
        )
        rear = ~front
        camber[rear] = maximum_camber / (1 - camber_position) ** 2 * (
            (1 - 2 * camber_position) + 2 * camber_position * x[rear] - x[rear] ** 2
        )
        slope[rear] = 2 * maximum_camber / (1 - camber_position) ** 2 * (
            camber_position - x[rear]
        )
    upper, lower = _naca_surfaces_from_camber(x, camber, slope, thickness)
    return _definition_from_surfaces(f"NACA {code}", upper, lower)


def _naca_five_digit(code: str) -> AirfoilDefinition:
    if len(code) != 5 or not code.isdigit():
        raise ValueError("A NACA 5-digit code must contain exactly five digits, such as 23012.")
    lift_digit = int(code[0])
    position_digit = int(code[1])
    reflex_digit = int(code[2])
    thickness = int(code[3:]) / 100.0
    if lift_digit <= 0:
        raise ValueError("The first digit of a NACA 5-digit code must be greater than zero.")
    if reflex_digit not in (0, 1):
        raise ValueError("The third digit must be 0 for a normal camber line or 1 for reflexed camber.")
    if thickness <= 0:
        raise ValueError("The NACA thickness digits must be greater than zero.")

    normal = {
        1: (0.0580, 361.4),
        2: (0.1260, 51.64),
        3: (0.2025, 15.957),
        4: (0.2900, 6.643),
        5: (0.3910, 3.230),
    }
    reflexed = {
        2: (0.1300, 51.990, 0.000764),
        3: (0.2170, 15.793, 0.00677),
        4: (0.3180, 6.520, 0.0303),
        5: (0.4410, 3.191, 0.1355),
    }
    scale = lift_digit / 2.0
    x = np.linspace(0.0, 1.0, 1201)
    camber = np.zeros_like(x)
    slope = np.zeros_like(x)

    if reflex_digit == 0:
        if position_digit not in normal:
            raise ValueError("Normal NACA 5-digit codes support second digits 1 through 5.")
        m, k1 = normal[position_digit]
        k1 *= scale
        front = x < m
        camber[front] = k1 / 6.0 * (
            x[front] ** 3 - 3 * m * x[front] ** 2 + m**2 * (3 - m) * x[front]
        )
        slope[front] = k1 / 6.0 * (
            3 * x[front] ** 2 - 6 * m * x[front] + m**2 * (3 - m)
        )
        rear = ~front
        camber[rear] = k1 * m**3 / 6.0 * (1 - x[rear])
        slope[rear] = -k1 * m**3 / 6.0
    else:
        if position_digit not in reflexed:
            raise ValueError("Reflexed NACA 5-digit codes support second digits 2 through 5.")
        m, k1, ratio = reflexed[position_digit]
        k1 *= scale
        front = x < m
        camber[front] = k1 / 6.0 * (
            (x[front] - m) ** 3
            - ratio * (1 - m) ** 3 * x[front]
            - m**3 * x[front]
            + m**3
        )
        slope[front] = k1 / 6.0 * (
            3 * (x[front] - m) ** 2 - ratio * (1 - m) ** 3 - m**3
        )
        rear = ~front
        camber[rear] = k1 / 6.0 * (
            ratio * (x[rear] - m) ** 3
            - ratio * (1 - m) ** 3 * x[rear]
            - m**3 * x[rear]
            + m**3
        )
        slope[rear] = k1 / 6.0 * (
            3 * ratio * (x[rear] - m) ** 2 - ratio * (1 - m) ** 3 - m**3
        )

    upper, lower = _naca_surfaces_from_camber(x, camber, slope, thickness)
    return _definition_from_surfaces(f"NACA {code}", upper, lower)


def airfoil_from_naca_series(series: str, code_text: str) -> AirfoilDefinition:
    code = "".join(str(code_text or "").upper().replace("NACA", "").split())
    if series == "NACA 4-digit series":
        return _naca_four_digit(code)
    if series == "NACA 5-digit series":
        return _naca_five_digit(code)
    raise ValueError(f"Unknown NACA number series: {series}")


def _normalize_column_names(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame.columns = [str(column).strip().lower() for column in frame.columns]
    aliases = {
        "name": "airfoil",
        "airfoil_name": "airfoil",
        "x/c": "x_c",
        "x": "x_c",
        "y/c": "z_c",
        "y": "z_c",
        "z": "z_c",
        "surface_name": "surface",
        "upper_y": "z_upper",
        "lower_y": "z_lower",
    }
    return frame.rename(columns={key: value for key, value in aliases.items() if key in frame.columns})


def _json_to_frame(path: Path) -> pd.DataFrame:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return pd.DataFrame(data)
    if not isinstance(data, dict):
        raise ValueError("JSON input must be a list of coordinate records or an object.")
    if "airfoils" not in data:
        return pd.DataFrame(data.get("coordinates", data))
    records = []
    for airfoil in data["airfoils"]:
        name = airfoil.get("name", "Airfoil")
        for coordinate in airfoil.get("coordinates", []):
            record = dict(coordinate)
            record["airfoil"] = name
            records.append(record)
    return pd.DataFrame(records)


def load_coordinate_file(path_text: str) -> list[AirfoilDefinition]:
    path = Path(path_text).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Airfoil coordinate file not found: {path}")
    if path.suffix.lower() == ".csv":
        frame = pd.read_csv(path)
    elif path.suffix.lower() == ".json":
        frame = _json_to_frame(path)
    else:
        raise ValueError("Airfoil input must be a .csv or .json file.")
    frame = _normalize_column_names(frame)
    if "airfoil" not in frame:
        frame["airfoil"] = path.stem

    definitions = []
    for name, group in frame.groupby("airfoil", sort=False):
        if {"x_c", "z_upper", "z_lower"}.issubset(group.columns):
            upper = group[["x_c", "z_upper"]].dropna().to_numpy(float)
            lower = group[["x_c", "z_lower"]].dropna().to_numpy(float)
        elif {"surface", "x_c", "z_c"}.issubset(group.columns):
            surface = group["surface"].astype(str).str.lower().str.strip()
            upper = group.loc[surface.str.startswith("u"), ["x_c", "z_c"]].dropna().to_numpy(float)
            lower = group.loc[surface.str.startswith("l"), ["x_c", "z_c"]].dropna().to_numpy(float)
        elif {"x_c", "z_c"}.issubset(group.columns):
            upper, lower = _split_selig_coordinates(group[["x_c", "z_c"]].dropna().to_numpy(float))
        else:
            raise ValueError(
                "Coordinate files need either airfoil/surface/x_c/z_c columns, "
                "airfoil/x_c/z_upper/z_lower columns, or ordered x_c/z_c rows."
            )
        if len(upper) < 2 or len(lower) < 2:
            raise ValueError(f"Airfoil '{name}' needs both upper and lower surface coordinates.")
        definitions.append(_definition_from_surfaces(str(name), upper, lower))
    if not definitions:
        raise ValueError("No airfoils were found in the coordinate file.")
    return definitions


def resolve_airfoils(
    mode: str,
    common_names,
    naca_series: str,
    naca_code: str,
    cst_name: str,
    cst_upper: str,
    cst_lower: str,
    cst_upper_te: float,
    cst_lower_te: float,
    coordinate_file: str | None,
) -> list[AirfoilDefinition]:
    if mode == "Common airfoils":
        names = common_names if isinstance(common_names, list) else [common_names]
        return load_common_airfoils([name for name in names if name])
    if mode == "NACA number series":
        return [airfoil_from_naca_series(naca_series, naca_code)]
    if mode == "Custom CST":
        return [airfoil_from_cst(cst_name, cst_upper, cst_lower, cst_upper_te, cst_lower_te)]
    if mode == "Coordinate file (CSV or JSON)":
        if not coordinate_file:
            raise ValueError("Select a CSV or JSON airfoil coordinate file.")
        return load_coordinate_file(coordinate_file)
    raise ValueError(f"Unknown airfoil input mode: {mode}")


def definition_to_pca(definition: AirfoilDefinition, transformer) -> torch.Tensor:
    coordinates = definition.coordinates.to(transformer.output_device)
    return transformer.forward(coordinates, from_physical_coords=True).flatten()
