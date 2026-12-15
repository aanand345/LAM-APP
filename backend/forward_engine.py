from __future__ import annotations

import csv
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from ADAPT.math import quadratic_interp

from .airfoil_inputs import AirfoilDefinition, LAM_X, definition_to_pca
from .design_engine import OUTPUT_DIR
from .model_service import ModelService


FORWARD_LOCK = threading.Lock()


@dataclass(frozen=True)
class ForwardSettings:
    alphas: tuple[float, ...]
    machs: tuple[float, ...]
    coefficient_samples: int = 1000


@dataclass
class ForwardAirfoilResult:
    name: str
    pca_design: torch.Tensor
    physical_coordinates: torch.Tensor
    predictions: list
    x_coordinates: list[torch.Tensor]
    coefficients: list[dict]


def run_forward_prediction(
    service: ModelService,
    device_choice: str,
    airfoils: list[AirfoilDefinition],
    settings: ForwardSettings,
):
    if len(settings.alphas) != len(settings.machs):
        raise ValueError("Alpha and Mach lists must have the same length.")
    if not settings.alphas:
        raise ValueError("Enter at least one flight condition.")
    if not airfoils:
        raise ValueError("Select or provide at least one airfoil.")
    if settings.coefficient_samples < 10:
        raise ValueError("Coefficient samples must be at least 10.")

    with FORWARD_LOCK:
        loaded = service.load(device_choice)
        results = []
        for definition in airfoils:
            design = definition_to_pca(definition, loaded.transformer)
            physical_coordinates = definition.coordinates.to(loaded.device)
            predictions = []
            x_coordinates = []
            for alpha, mach in zip(settings.alphas, settings.machs):
                model_input = loaded.transformer.assemble_lam_tensor_from_pcs(
                    design, alpha, mach, 200, normalize=True
                ).to(loaded.device)
                output = loaded.model.predict(
                    model_input, get_coeff=False, get_grad=False
                )["cp_distribution"]
                predictions.append(output)
                x_coordinates.append((model_input[:, -2] + 1.0) / 2.0)

            coefficients = calculate_aerodynamic_coefficients(
                predictions,
                physical_coordinates,
                settings.alphas,
                settings.machs,
                settings.coefficient_samples,
            )
            results.append(
                ForwardAirfoilResult(
                    name=definition.name,
                    pca_design=design.detach().cpu(),
                    physical_coordinates=physical_coordinates.detach().cpu(),
                    predictions=predictions,
                    x_coordinates=[x.detach().cpu() for x in x_coordinates],
                    coefficients=coefficients,
                )
            )
        return results, loaded.device


def calculate_aerodynamic_coefficients(
    predictions,
    physical_coordinates: torch.Tensor,
    alphas,
    machs,
    num_samples: int,
):
    """Integrate sampled Cp curves into CL, quarter-chord CM, and pressure CD."""
    device = physical_coordinates.device
    dtype = physical_coordinates.dtype
    lam_x = torch.tensor(LAM_X, device=device, dtype=dtype)
    x = (
        torch.flip(
            -2
            * (
                torch.sin(
                    torch.linspace(0, 1, 200, device=device, dtype=dtype)
                    * torch.pi
                    / 2
                )
                - 0.5
            ),
            [0],
        )
        + 1
    ) / 2
    yu = quadratic_interp(x, lam_x, physical_coordinates[:28]).flatten()
    yl = quadratic_interp(x, lam_x, physical_coordinates[28:]).flatten()

    dx = torch.gradient(x)[0]
    dyu = torch.gradient(yu)[0]
    dyl = torch.gradient(yl)[0]
    dsu = torch.sqrt(dx**2 + dyu**2)
    dsl = torch.sqrt(dx**2 + dyl**2)
    nxu, nyu = -dyu / dsu, dx / dsu
    nxl, nyl = dyl / dsl, -dx / dsl

    rows = []
    for prediction, alpha, mach in zip(predictions, alphas, machs):
        cp = prediction.rsample(torch.Size([num_samples])).to(device)
        cpu, cpl = cp[:, :200], cp[:, 200:]
        d_fy_u = -cpu * nyu * dsu
        d_fy_l = -cpl * nyl * dsl
        d_fx_u = -cpu * nxu * dsu
        d_fx_l = -cpl * nxl * dsl
        normal_force = d_fy_u.sum(dim=1) + d_fy_l.sum(dim=1)
        axial_force = d_fx_u.sum(dim=1) + d_fx_l.sum(dim=1)

        alpha_rad = torch.deg2rad(torch.tensor(alpha, device=device, dtype=dtype))
        cl = normal_force * torch.cos(alpha_rad) - axial_force * torch.sin(alpha_rad)
        cd = normal_force * torch.sin(alpha_rad) + axial_force * torch.cos(alpha_rad)
        rx = x - 0.25
        d_m_u = rx.unsqueeze(0) * d_fy_u - yu.unsqueeze(0) * d_fx_u
        d_m_l = rx.unsqueeze(0) * d_fy_l - yl.unsqueeze(0) * d_fx_l
        cm = -(d_m_u.sum(dim=1) + d_m_l.sum(dim=1))

        rows.append(
            {
                "alpha_deg": float(alpha),
                "mach": float(mach),
                "cl_mean": cl.mean().item(),
                "cl_std": cl.std(unbiased=False).item(),
                "cm_mean": cm.mean().item(),
                "cm_std": cm.std(unbiased=False).item(),
                "cd_pressure_mean": cd.mean().item(),
                "cd_pressure_std": cd.std(unbiased=False).item(),
            }
        )
    return rows


def coefficient_table_rows(results: list[ForwardAirfoilResult]):
    rows = []
    for result in results:
        for coefficient in result.coefficients:
            rows.append(
                [
                    result.name,
                    coefficient["alpha_deg"],
                    coefficient["mach"],
                    coefficient["cl_mean"],
                    coefficient["cl_std"],
                    coefficient["cm_mean"],
                    coefficient["cm_std"],
                    coefficient["cd_pressure_mean"],
                    coefficient["cd_pressure_std"],
                ]
            )
    return rows


def forward_geometry_figure(results: list[ForwardAirfoilResult]):
    fig, ax = plt.subplots(figsize=(8, 5.2))
    for result in results:
        coordinates = result.physical_coordinates.numpy()
        ax.plot(LAM_X, coordinates[:28], linewidth=2, label=f"{result.name} upper")
        ax.plot(
            LAM_X,
            coordinates[28:],
            linewidth=2,
            linestyle="--",
            label=f"{result.name} lower",
        )
    ax.set_xlabel("Chordwise location, x/c")
    ax.set_ylabel("Airfoil coordinate, z/c")
    ax.set_title("Input airfoil geometries")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    return fig


def forward_cp_figure(results: list[ForwardAirfoilResult], alphas, machs):
    count = len(results) * len(alphas)
    fig, axes = plt.subplots(
        count, 1, figsize=(8.5, max(5, 4.2 * count)), squeeze=False
    )
    plot_index = 0
    for result in results:
        for condition_index, (prediction, x_coord) in enumerate(
            zip(result.predictions, result.x_coordinates)
        ):
            ax = axes[plot_index, 0]
            mean = prediction.mean.detach().cpu()
            std = prediction.stddev.detach().cpu()
            x = x_coord.detach().cpu()
            for surface, color, label in (
                (slice(0, 200), "tab:blue", "Upper surface"),
                (slice(200, None), "tab:orange", "Lower surface"),
            ):
                ax.plot(x[surface], mean[surface], color=color, linewidth=2, label=label)
                ax.fill_between(
                    x[surface],
                    mean[surface] - 2 * std[surface],
                    mean[surface] + 2 * std[surface],
                    color=color,
                    alpha=0.18,
                )
            ax.invert_yaxis()
            ax.set_xlabel("Chordwise location, x/c")
            ax.set_ylabel("Pressure coefficient, Cp")
            ax.set_title(
                f"{result.name}: alpha = {alphas[condition_index]:g} deg, "
                f"Mach = {machs[condition_index]:g}"
            )
            ax.grid(alpha=0.25)
            ax.legend(loc="best")
            plot_index += 1
    fig.tight_layout()
    return fig


def save_forward_outputs(
    results: list[ForwardAirfoilResult],
    settings: ForwardSettings,
    device: torch.device,
    cp_figure,
) -> tuple[Path, Path]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = OUTPUT_DIR / f"forward_predictions_{stamp}.csv"
    plot_path = OUTPUT_DIR / f"forward_cp_plots_{stamp}.png"
    fieldnames = [
        "airfoil",
        "alpha_deg",
        "mach",
        "surface",
        "x_c",
        "z_c",
        "cp_mean",
        "cp_std",
        "cl_mean",
        "cl_std",
        "cm_quarter_chord_mean",
        "cm_quarter_chord_std",
        "cd_pressure_mean",
        "cd_pressure_std",
        "device",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            physical = result.physical_coordinates.numpy()
            for condition_index, (prediction, x_tensor, coefficient) in enumerate(
                zip(result.predictions, result.x_coordinates, result.coefficients)
            ):
                x_values = x_tensor.numpy()
                cp_mean = prediction.mean.detach().cpu().numpy()
                cp_std = prediction.stddev.detach().cpu().numpy()
                z_upper = np.interp(x_values[:200], LAM_X, physical[:28])
                z_lower = np.interp(x_values[200:], LAM_X, physical[28:])
                for surface, start, z_values in (
                    ("upper", 0, z_upper),
                    ("lower", 200, z_lower),
                ):
                    for local_index, z_value in enumerate(z_values):
                        index = start + local_index
                        writer.writerow(
                            {
                                "airfoil": result.name,
                                "alpha_deg": settings.alphas[condition_index],
                                "mach": settings.machs[condition_index],
                                "surface": surface,
                                "x_c": x_values[index],
                                "z_c": z_value,
                                "cp_mean": cp_mean[index],
                                "cp_std": cp_std[index],
                                "cl_mean": coefficient["cl_mean"],
                                "cl_std": coefficient["cl_std"],
                                "cm_quarter_chord_mean": coefficient["cm_mean"],
                                "cm_quarter_chord_std": coefficient["cm_std"],
                                "cd_pressure_mean": coefficient["cd_pressure_mean"],
                                "cd_pressure_std": coefficient["cd_pressure_std"],
                                "device": str(device),
                            }
                        )
    cp_figure.savefig(plot_path, dpi=220, bbox_inches="tight")
    return csv_path, plot_path

