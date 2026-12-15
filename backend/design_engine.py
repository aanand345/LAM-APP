from __future__ import annotations

import csv
import sys
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import gpytorch
import matplotlib.pyplot as plt
import pyro
import torch

from ADAPT import visualize
from ADAPT.design import inverse

from .airfoil_inputs import AirfoilDefinition, definition_to_pca
from .cp_inputs import CpCondition, interpolate_condition
from .model_service import LoadedModel, ModelService


if getattr(sys, "frozen", False):
    RESOURCE_ROOT = Path(sys._MEIPASS)
    APP_ROOT = Path(sys.executable).resolve().parent
else:
    RESOURCE_ROOT = Path(__file__).resolve().parents[1]
    APP_ROOT = RESOURCE_ROOT

OUTPUT_DIR = APP_ROOT / "outputs"

INITIAL_GUESS_VALUES = [
    -0.0814, -0.3764, -0.1992, 0.1521, 0.0569,
    0.3042, -0.1685, -0.0229, 0.2169, 0.0393,
    -0.0023, -0.0827, -0.0960, -0.0170, 0.0750,
]

RUN_LOCK = threading.Lock()


@dataclass(frozen=True)
class DesignSettings:
    alphas: tuple[float, ...]
    machs: tuple[float, ...]
    max_iters: int
    num_particles: int
    gradient_samples: int
    tolerance: float
    cp_sigma: float
    seed: int


class LargeAirfoilEvaluationModel(inverse.evaluation_model):
    def __init__(self, loaded: LoadedModel):
        super().__init__(loaded.model)
        self.pca_transformer = loaded.transformer
        self.output_device = loaded.device

    def predict(self, candidate_design, sample_tensor, get_grad=True):
        if len(candidate_design.alpha) != len(candidate_design.mach):
            raise ValueError("Alpha and Mach must contain the same number of values.")

        batches = [
            self.pca_transformer.assemble_lam_tensor_from_pcs(
                sample_tensor, alpha, mach, 200, normalize=True
            ).to(self.output_device)
            for alpha, mach in zip(candidate_design.alpha, candidate_design.mach)
        ]
        model_input = torch.cat(batches, dim=0)
        output = self.model.predict(
            model_input, get_coeff=False, get_grad=get_grad
        )
        return output if get_grad else output["cp_distribution"]


def parse_number_list(text: str, label: str) -> tuple[float, ...]:
    try:
        values = tuple(float(item.strip()) for item in text.split(",") if item.strip())
    except ValueError as exc:
        raise ValueError(f"{label} must be a comma-separated list of numbers.") from exc
    if not values:
        raise ValueError(f"Enter at least one {label} value.")
    return values


def build_target_cp(conditions: list[CpCondition], settings: DesignSettings, loaded: LoadedModel):
    targets = []
    for condition, alpha, mach in zip(conditions, settings.alphas, settings.machs):
        model_input = loaded.transformer.assemble_lam_tensor_from_pcs(
            torch.tensor(INITIAL_GUESS_VALUES, device=loaded.device),
            alpha, mach, 200, normalize=True
        ).to(loaded.device)
        model_x = ((model_input[:, -2] + 1.0) / 2.0).detach().cpu().numpy()
        mean = torch.tensor(
            interpolate_condition(condition, model_x),
            device=loaded.device,
            dtype=model_input.dtype,
        )
        covariance = torch.eye(
            mean.numel(), device=mean.device, dtype=mean.dtype,
        ) * settings.cp_sigma**2
        targets.append(
            gpytorch.distributions.MultivariateNormal(mean, covariance)
        )
    return targets


def run_design(
    service: ModelService,
    device_choice: str,
    target_conditions: list[CpCondition],
    initial_airfoil: AirfoilDefinition,
    settings: DesignSettings,
):
    if len(settings.alphas) != len(settings.machs):
        raise ValueError("Alpha and Mach lists must have the same length.")
    if len(target_conditions) != len(settings.alphas):
        raise ValueError(
            "The number of Cp conditions must match the number of alpha/Mach pairs."
        )
    if settings.max_iters < 1 or settings.num_particles < 1:
        raise ValueError("Iterations and particles must both be at least 1.")

    with RUN_LOCK:
        loaded = service.load(device_choice)
        initial_design = definition_to_pca(initial_airfoil, loaded.transformer).to(
            loaded.device
        )
        targets = build_target_cp(target_conditions, settings, loaded)

        initial_guess = initial_design.detach().clone().requires_grad_(True)
        user_input = inverse.airfoil_design_input(
            alpha=list(settings.alphas),
            mach=list(settings.machs),
            initial_design=initial_guess,
            num_active_dims="auto",
            num_gradient_samples=settings.gradient_samples,
            target_cp=targets,
            target_cl=None,
            target_cm=None,
            target_cd=None,
            target_design=None,
            pca_transformer=loaded.transformer,
            tolerance=settings.tolerance,
        )
        designer = inverse.probabilistic_designer(
            evaluation_model=LargeAirfoilEvaluationModel(loaded),
            user_input=user_input,
            max_iters=settings.max_iters,
            output_device=loaded.device,
            verbose=True,
        )

        pyro.clear_param_store()
        pyro.set_rng_seed(settings.seed)
        design, history = designer.run_design(num_particles=settings.num_particles)
        return design, history, loaded.device


def geometry_figure(design):
    designed = inverse.helper_airfoil_plotting(design, return_dict=True)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    fig, ax, legend = visualize.plot_airfoil(
        fig,
        ax,
        plotting_elements=[designed],
        kwargs_list=[[{"color": "tab:red", "linewidth": 2.0},
                      {"color": "tab:red", "alpha": 0.3}, {}]],
        legend_handle=[("tab:red", "tab:red", "-", "None", 1.0)],
        legend_labels=["Designed airfoil"],
    )
    ax.set_ylim(-0.12, 0.12)
    ax.set_title("Inverse-designed geometry")
    legend.set_loc("lower right")
    fig.tight_layout()
    return fig


def _as_plot_list(value):
    return value if isinstance(value, list) else [value]


def cp_figure(design, alphas, machs):
    designed = _as_plot_list(
        inverse.helper_cp_plotting(design.design_cp_distrib, return_dict=True, num_samples=100)
    )
    target = _as_plot_list(
        inverse.helper_cp_plotting(design.target_cp, return_dict=True, num_samples=100)
    )
    count = len(designed)
    fig, axes = plt.subplots(count, 1, figsize=(8, max(5, 4.2 * count)), squeeze=False)
    for index, ax in enumerate(axes[:, 0]):
        _, _, legend = visualize.plot_cp(
            fig,
            ax,
            plotting_elements=[designed[index], target[index]],
            kwargs_list=[
                [{"color": "tab:red", "linewidth": 2.0},
                 {"color": "tab:red", "alpha": 0.25}],
                [{"color": "black", "linestyle": "--"},
                 {"color": "gray", "alpha": 0.2}],
            ],
            legend_handle=[
                ("tab:red", "tab:red", "-", "None", 1.0),
                ("gray", "black", "--", "None", 1.0),
            ],
            legend_labels=["Design + tolerance", "Target Cp ± 2σ"],
        )
        ax.set_title(f"α = {alphas[index]:g}°, M∞ = {machs[index]:g}")
        legend.set_loc("lower right")
    fig.tight_layout()
    return fig


def history_figure(history):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    losses = history.get("loss", [])
    iterations = history.get("iters", list(range(1, len(losses) + 1)))
    if losses:
        ax.plot(iterations[: len(losses)], losses, color="tab:blue")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Loss")
    ax.set_title("Optimization history")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def inverse_coefficient_table_rows(design, alphas, machs):
    """Format the final inverse-design coefficient distributions for the UI."""
    distributions = (design.mean_cl, design.mean_cm, design.mean_cd)
    if any(distribution is None for distribution in distributions):
        return []
    cl, cm, cd = distributions
    rows = []
    for index, (alpha, mach) in enumerate(zip(alphas, machs)):
        rows.append(
            [
                float(alpha),
                float(mach),
                cl.mean[index].detach().cpu().item(),
                cl.stddev[index].detach().cpu().item(),
                cm.mean[index].detach().cpu().item(),
                cm.stddev[index].detach().cpu().item(),
                cd.mean[index].detach().cpu().item(),
                cd.stddev[index].detach().cpu().item(),
            ]
        )
    return rows


def save_result(design) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    geometry_path = OUTPUT_DIR / f"designed_airfoil_{stamp}.csv"
    geometry = design.design_airfoil_distrib
    mean = geometry.mean.detach().cpu()
    std = geometry.stddev.detach().cpu()
    x_c = design.lam_xc.detach().cpu()
    with geometry_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["surface", "x_c", "z_c_mean", "z_c_std"])
        for index, x_value in enumerate(x_c):
            writer.writerow(
                ["upper", float(x_value), float(mean[index]), float(std[index])]
            )
        for index, x_value in enumerate(x_c):
            offset = len(x_c) + index
            writer.writerow(
                ["lower", float(x_value), float(mean[offset]), float(std[offset])]
            )
    return geometry_path
