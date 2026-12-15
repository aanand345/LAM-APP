from __future__ import annotations

import os
import traceback

import gradio as gr
import torch

from ADAPT.utils import initialize_plot_settings
from backend.airfoil_inputs import (
    COMMON_AIRFOILS,
    DEFAULT_CST_LOWER,
    DEFAULT_CST_UPPER,
    NACA_SERIES,
    resolve_airfoils,
)
from backend.design_engine import (
    OUTPUT_DIR,
    DesignSettings,
    cp_figure,
    geometry_figure,
    history_figure,
    inverse_coefficient_table_rows,
    parse_number_list,
    run_design,
    save_result,
)
from backend.cp_inputs import load_cp_file
from backend.forward_engine import (
    ForwardSettings,
    coefficient_table_rows,
    forward_cp_figure,
    forward_geometry_figure,
    run_forward_prediction,
    save_forward_outputs,
)
from backend.model_service import ModelService


torch.set_default_dtype(torch.float64)
initialize_plot_settings(line_width=2, tick_size=12, label_size=14, legend_size=11)
MODEL_SERVICE = ModelService()
INPUT_MODES = [
    "Common airfoils", "NACA number series", "Custom CST",
    "Coordinate file (CSV or JSON)",
]
COEFFICIENT_HEADERS = [
    "Airfoil", "Alpha (deg)", "Mach", "CL mean", "CL std",
    "CM mean", "CM std", "CD pressure mean", "CD pressure std",
]

APP_CSS = """
footer {
    display: none !important;
}
"""


def initial_device_choice() -> str:
    requested = os.environ.get("AIRFOIL_DEVICE_DEFAULT", "Automatic")
    return requested if requested in {"Automatic", "CPU", "NVIDIA GPU"} else "Automatic"


def refresh_device_status(choice: str) -> str:
    try:
        resolved = MODEL_SERVICE.resolve_device(choice)
        return f"{MODEL_SERVICE.device_report()} | Selected runtime: {resolved}"
    except Exception as exc:
        return f"Device error: {exc}"


def airfoil_input_visibility(mode: str):
    """Show only the controls used by the selected airfoil input mode."""
    return (
        gr.update(visible=mode == "Common airfoils"),
        gr.update(visible=mode == "NACA number series"),
        gr.update(visible=mode == "Custom CST"),
        gr.update(visible=mode == "Coordinate file (CSV or JSON)"),
    )


def _resolve_from_gui(mode, common_names, naca_series, naca_code,
                      cst_name, cst_upper, cst_lower,
                      cst_upper_te, cst_lower_te, coordinate_file):
    return resolve_airfoils(
        mode, common_names, naca_series, naca_code, cst_name, cst_upper, cst_lower,
        cst_upper_te, cst_lower_te, coordinate_file,
    )


def run_inverse_from_gui(
    device_choice, cp_file, input_mode, common_airfoil, naca_series, naca_code,
    cst_name, cst_upper, cst_lower,
    cst_upper_te, cst_lower_te, coordinate_file, alpha_text, mach_text,
    max_iters, num_particles, gradient_samples, tolerance, cp_sigma, seed,
    progress=gr.Progress(),
):
    try:
        if not cp_file:
            raise ValueError("Upload a CSV or JSON file containing the target Cp data.")
        target_conditions = load_cp_file(cp_file)
        initial_airfoils = _resolve_from_gui(
            input_mode, [common_airfoil] if common_airfoil else [], naca_series,
            naca_code, cst_name,
            cst_upper, cst_lower, cst_upper_te, cst_lower_te, coordinate_file,
        )
        if len(initial_airfoils) != 1:
            raise ValueError(
                "Select exactly one initial airfoil guess."
            )
        settings = DesignSettings(
            alphas=parse_number_list(alpha_text, "alpha"),
            machs=parse_number_list(mach_text, "Mach"),
            max_iters=int(max_iters),
            num_particles=int(num_particles),
            gradient_samples=int(gradient_samples),
            tolerance=float(tolerance),
            cp_sigma=float(cp_sigma),
            seed=int(seed),
        )
        progress(0.05, desc="Loading the model")
        design, history, device = run_design(
            MODEL_SERVICE, device_choice, target_conditions, initial_airfoils[0], settings
        )
        progress(0.9, desc="Preparing plots and result file")
        geometry = geometry_figure(design)
        cp_plot = cp_figure(design, settings.alphas, settings.machs)
        loss_plot = history_figure(history)
        coefficient_rows = inverse_coefficient_table_rows(
            design, settings.alphas, settings.machs
        )
        coefficient_rows = [["Designed airfoil", *row] for row in coefficient_rows]
        geometry_path = save_result(design)
        runtime = history.get("run_time")
        runtime_text = f" | Runtime: {runtime:.1f} s" if isinstance(runtime, (int, float)) else ""
        status = (
            f"Completed on {device} using {len(target_conditions)} target Cp condition(s) "
            f"and initial guess {initial_airfoils[0].name}."
            f"{runtime_text} Saved to {geometry_path.name}."
        )
        progress(1.0, desc="Complete")
        return (
            geometry, cp_plot, loss_plot, coefficient_rows, status,
            str(geometry_path),
        )
    except Exception as exc:
        traceback.print_exc()
        raise gr.Error(str(exc)) from exc


def run_forward_from_gui(
    device_choice, input_mode, common_airfoils, naca_series, naca_code,
    cst_name, cst_upper, cst_lower,
    cst_upper_te, cst_lower_te, coordinate_file, alpha_text, mach_text,
    coefficient_samples, progress=gr.Progress(),
):
    try:
        airfoils = _resolve_from_gui(
            input_mode, common_airfoils or [], naca_series, naca_code,
            cst_name, cst_upper, cst_lower,
            cst_upper_te, cst_lower_te, coordinate_file,
        )
        settings = ForwardSettings(
            alphas=parse_number_list(alpha_text, "alpha"),
            machs=parse_number_list(mach_text, "Mach"),
            coefficient_samples=int(coefficient_samples),
        )
        progress(0.1, desc="Loading the LAM model")
        results, device = run_forward_prediction(
            MODEL_SERVICE, device_choice, airfoils, settings
        )
        progress(0.8, desc="Preparing plots and combined CSV")
        geometry = forward_geometry_figure(results)
        cp_plot = forward_cp_figure(results, settings.alphas, settings.machs)
        csv_path, plot_path = save_forward_outputs(results, settings, device, cp_plot)
        status = (
            f"Completed {len(results)} airfoil(s) on {device}. "
            f"Saved one combined CSV and the Cp plot image."
        )
        progress(1.0, desc="Complete")
        return (
            geometry, cp_plot, coefficient_table_rows(results), status,
            str(csv_path), str(plot_path),
        )
    except Exception as exc:
        traceback.print_exc()
        raise gr.Error(str(exc)) from exc


def add_airfoil_input_controls(multiple_common: bool, label: str = "Airfoil input format"):
    input_mode = gr.Radio(
        INPUT_MODES, value="Common airfoils", label=label
    )
    with gr.Group(visible=True) as common_group:
        common = gr.Dropdown(
            choices=list(COMMON_AIRFOILS),
            value=["NACA 0012"] if multiple_common else "NACA 0012",
            multiselect=multiple_common,
            label="Common airfoil selection",
        )
    with gr.Group(visible=False) as naca_group:
        gr.Markdown("**NACA number-series generator**")
        with gr.Row():
            naca_series = gr.Dropdown(
                choices=NACA_SERIES,
                value="NACA 4-digit series",
                label="Choose a number series",
            )
            naca_code = gr.Textbox(
                value="2412",
                placeholder="Enter 2412 or 23012",
                label="NACA code",
            )
    with gr.Accordion("Custom CST definition", open=True, visible=False) as cst_group:
        cst_name = gr.Textbox(value="Custom CST", label="Airfoil name")
        cst_upper = gr.Textbox(
            value=DEFAULT_CST_UPPER, label="Upper-surface CST coefficients", lines=3
        )
        cst_lower = gr.Textbox(
            value=DEFAULT_CST_LOWER, label="Lower-surface CST coefficients", lines=3
        )
        with gr.Row():
            cst_upper_te = gr.Number(value=0.0, label="Upper trailing-edge z/c")
            cst_lower_te = gr.Number(value=0.0, label="Lower trailing-edge z/c")
    with gr.Group(visible=False) as coordinate_group:
        coordinate_file = gr.File(
            label="Airfoil coordinate file",
            file_types=[".csv", ".json"],
            type="filepath",
        )
        gr.Markdown(
            "CSV columns: airfoil, surface, x_c, z_c or "
            "airfoil, x_c, z_upper, z_lower. A single file may contain multiple airfoils."
        )

    input_mode.change(
        airfoil_input_visibility,
        inputs=input_mode,
        outputs=[common_group, naca_group, cst_group, coordinate_group],
    )
    return (
        input_mode, common, naca_series, naca_code, cst_name, cst_upper, cst_lower,
        cst_upper_te, cst_lower_te, coordinate_file,
    )


with gr.Blocks(
    title="LAM Airfoil Prediction App",
    css=APP_CSS,
    analytics_enabled=False,
) as app:
    gr.Markdown(
        "# LAM Airfoil Prediction App\n"
        "Forward prediction and inverse airfoil design using this computer's "
        "CPU or NVIDIA GPU."
    )
    device = gr.Radio(
        ["Automatic", "CPU", "NVIDIA GPU"],
        value=initial_device_choice(),
        label="Compute device",
    )
    device_status = gr.Textbox(
        value=refresh_device_status(initial_device_choice()),
        label="Detected hardware",
        interactive=False,
    )

    with gr.Tabs():
        with gr.Tab("Inverse prediction"):
            gr.Markdown(
                "Upload target pressure-distribution data. The optimizer finds an airfoil "
                "whose predicted Cp matches the uploaded target at the specified conditions."
            )
            with gr.Row():
                with gr.Column(scale=1):
                    inverse_cp_file = gr.File(
                        label="Target Cp data (CSV or JSON)",
                        file_types=[".csv", ".json"],
                        type="filepath",
                    )
                    gr.Markdown(
                        "Required columns: **condition, surface, x_c, cp**. "
                        "Use one condition for each alpha/Mach pair."
                    )
                    inverse_alphas = gr.Textbox(
                        value="6.2, 6.2, 6.2", label="Angles of attack (deg)"
                    )
                    inverse_machs = gr.Textbox(
                        value="0.40, 0.60, 0.81", label="Mach numbers"
                    )
                    with gr.Accordion("Optimization settings", open=False):
                        gr.Markdown("### Initial airfoil guess")
                        inverse_inputs = add_airfoil_input_controls(
                            multiple_common=False,
                            label="Initial-guess format",
                        )
                        max_iters = gr.Slider(
                            1, 2000, value=5, step=1, label="Maximum iterations"
                        )
                        particles = gr.Slider(1, 100, value=4, step=1, label="Particles")
                        gradient_samples = gr.Slider(
                            1, 1000, value=50, step=1, label="Gradient samples"
                        )
                        tolerance = gr.Number(value=5e-4, label="Tolerance")
                        cp_sigma = gr.Number(
                            value=0.02, label="Target Cp standard deviation"
                        )
                        seed = gr.Number(value=4, precision=0, label="Random seed")
                    inverse_button = gr.Button("Run inverse prediction", variant="primary")
                with gr.Column(scale=2):
                    inverse_status = gr.Textbox(label="Run status", interactive=False)
                    inverse_geometry = gr.Plot(label="Designed geometry")
                    inverse_cp = gr.Plot(label="Pressure distributions")
                    inverse_loss = gr.Plot(label="Optimization history")
                    inverse_coefficients = gr.Dataframe(
                        headers=COEFFICIENT_HEADERS,
                        datatype=["str"] + ["number"] * 8,
                        label="Final designed-airfoil coefficients",
                        interactive=False,
                    )
                    inverse_geometry_csv = gr.File(
                        label="Designed airfoil coordinates (CSV)"
                    )

        with gr.Tab("Forward prediction"):
            gr.Markdown(
                "Choose one or more physical airfoils. The LAM predicts Cp, CL, "
                "quarter-chord CM, and pressure CD directly; no optimization is run."
            )
            with gr.Row():
                with gr.Column(scale=1):
                    forward_inputs = add_airfoil_input_controls(multiple_common=True)
                    forward_alphas = gr.Textbox(
                        value="6.2, 6.2, 6.2", label="Angles of attack (deg)"
                    )
                    forward_machs = gr.Textbox(
                        value="0.40, 0.60, 0.81", label="Mach numbers"
                    )
                    with gr.Accordion("Prediction settings", open=False):
                        coefficient_samples = gr.Slider(
                            100, 5000, value=1000, step=100,
                            label="Coefficient Monte Carlo samples",
                        )
                    forward_button = gr.Button("Run forward prediction", variant="primary")
                with gr.Column(scale=2):
                    forward_status = gr.Textbox(label="Run status", interactive=False)
                    forward_geometry = gr.Plot(label="Input airfoil geometries")
                    forward_cp = gr.Plot(label="Predicted pressure distributions")
                    forward_coefficients = gr.Dataframe(
                        headers=COEFFICIENT_HEADERS,
                        datatype=["str"] + ["number"] * 8,
                        label="Predicted aerodynamic coefficients",
                        interactive=False,
                    )
                    forward_csv = gr.File(label="Combined forward results CSV")
                    forward_plot_file = gr.File(label="Saved forward Cp plot (PNG)")

    device.change(refresh_device_status, inputs=device, outputs=device_status)
    inverse_button.click(
        run_inverse_from_gui,
        inputs=[
            device, inverse_cp_file, *inverse_inputs, inverse_alphas, inverse_machs, max_iters,
            particles, gradient_samples, tolerance, cp_sigma, seed,
        ],
        outputs=[
            inverse_geometry, inverse_cp, inverse_loss, inverse_coefficients,
            inverse_status, inverse_geometry_csv,
        ],
    )
    forward_button.click(
        run_forward_from_gui,
        inputs=[
            device, *forward_inputs, forward_alphas, forward_machs,
            coefficient_samples,
        ],
        outputs=[
            forward_geometry, forward_cp, forward_coefficients, forward_status,
            forward_csv, forward_plot_file,
        ],
    )

