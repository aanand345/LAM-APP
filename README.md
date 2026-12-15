# LAM Airfoil Prediction App

This Windows desktop application runs the Large Airfoil Model (LAM) locally on
the computer's CPU or a compatible NVIDIA GPU. The interface opens in its own
desktop window. Calculations and files remain on the local computer.

## 1. Installation

### Requirements

- Windows 10 or Windows 11
- 64-bit Python 3.11
- Internet access during first-time setup
- Optional: NVIDIA GPU with a current driver for CUDA acceleration

### First-time setup

1. Extract the complete `AirfoilDesigner` folder from the ZIP file.
2. Install 64-bit Python 3.11 from <https://www.python.org/downloads/>.
3. During Python installation, enable **Add Python to PATH**.
4. Double-click `setup_windows.bat`.
5. Choose the PyTorch installation:
   - Enter `1` for an NVIDIA GPU with CUDA 12.6 support. This installation can
     still run in CPU mode.
   - Enter `2` for CPU only.
6. Wait for setup and diagnostics to complete.
7. Open the **Airfoil Designer** shortcut created on the desktop.

Do not run the application from inside the ZIP file. Keep the entire extracted
folder together.

## 2. Starting the application

- `launch_auto.bat`: uses the NVIDIA GPU when available; otherwise uses CPU.
- `launch_cpu.bat`: starts with CPU selected.
- `launch_gpu.bat`: starts with the NVIDIA GPU selected.

The compute device can also be changed at the top of the application. A model
is loaded on the selected device when a prediction begins.

If the app reports a FastAPI telemetry, `get_logger()`, or dependency error,
close it and run `repair_windows.bat`. This repairs the interface dependencies
without reinstalling PyTorch or CUDA.

## 3. Forward-prediction airfoil input formats

The Forward Prediction tab provides four ways to define the airfoil geometry.
Only the controls for the selected mode are shown. The coordinate-file upload
on this tab contains **airfoil geometry**, not pressure data.

### Common airfoils

Select one or more built-in airfoils:

- SC1095
- NACA 64A410
- NASA SC(3)-0712(B)
- NACA 0012

Forward prediction can process multiple common airfoils in one run. The same
geometry choices are available under **Initial airfoil guess** in the inverse
tab, where exactly one airfoil must be selected.

### NACA number series

1. Select **NACA number series**.
2. Choose the 4-digit or 5-digit series.
3. Enter only the numeric code.

Examples:

- `0012` or `2412` for the 4-digit series
- `23012` for a normal 5-digit camber line
- `23112` for a reflexed 5-digit camber line

### Custom CST

Enter comma-separated CST coefficients for the upper and lower surfaces. The
number of upper and lower coefficients may differ, but each surface needs at
least two values. The lower-surface coefficients are entered as positive
magnitudes; the app applies the lower-surface sign internally.

The trailing-edge fields specify the upper and lower `z/c` values at `x/c = 1`.
Use zero for a closed trailing edge.

### Coordinate file (CSV or JSON)

Coordinates must be nondimensionalized by chord:

- `x_c`: chordwise position, normally from 0 at the leading edge to 1 at the
  trailing edge
- `z_c`: vertical coordinate divided by chord

Each upper and lower surface must contain at least two points and span the chord
from approximately `x/c = 0` to `x/c = 1`. The app interpolates the supplied
coordinates onto the LAM geometry grid.

Ready-to-copy files are provided in the `input_templates` folder.

#### CSV format A: separate upper and lower rows

Required columns:

```text
airfoil,surface,x_c,z_c
Example Airfoil,upper,0.0,0.0
Example Airfoil,upper,0.5,0.05
Example Airfoil,upper,1.0,0.0
Example Airfoil,lower,0.0,0.0
Example Airfoil,lower,0.5,-0.04
Example Airfoil,lower,1.0,0.0
```

`surface` values beginning with `u` are treated as upper-surface points. Values
beginning with `l` are treated as lower-surface points.

#### CSV format B: upper and lower columns

Required columns:

```text
airfoil,x_c,z_upper,z_lower
Example Airfoil,0.0,0.0,0.0
Example Airfoil,0.5,0.05,-0.04
Example Airfoil,1.0,0.0,0.0
```

#### CSV format C: ordered Selig-style coordinates

Required columns:

```text
x_c,z_c
1.0,0.0
0.5,0.05
0.0,0.0
0.5,-0.04
1.0,0.0
```

For this format, list the upper surface from trailing edge to leading edge,
followed by the lower surface from leading edge to trailing edge. The filename
is used as the airfoil name when no `airfoil` column is present.

#### Multiple airfoils in one CSV

Add multiple groups of rows and assign each group a different value in the
`airfoil` column. Multiple airfoils are supported by Forward Prediction. An
initial-guess coordinate file on the inverse tab must contain one airfoil.

#### JSON format

```json
{
  "airfoils": [
    {
      "name": "Example Airfoil",
      "coordinates": [
        {"surface": "upper", "x_c": 0.0, "z_c": 0.0},
        {"surface": "upper", "x_c": 1.0, "z_c": 0.0},
        {"surface": "lower", "x_c": 0.0, "z_c": 0.0},
        {"surface": "lower", "x_c": 1.0, "z_c": 0.0}
      ]
    }
  ]
}
```

JSON may contain one or more named airfoils. Coordinate records use the same
field names as the CSV formats.

## 4. Forward Prediction

Forward Prediction evaluates known airfoil geometries without optimization.

1. Open the **Forward prediction** tab.
2. Choose the compute device.
3. Choose an airfoil input format and enter or select the geometry.
4. Enter comma-separated angles of attack in degrees.
5. Enter the matching comma-separated Mach numbers.
6. The number of angles of attack and Mach numbers must be equal.
7. Optionally change the coefficient Monte Carlo sample count.
8. Click **Run forward prediction**.

The tab displays:

- Input airfoil geometry
- Predicted Cp distributions and uncertainty bands
- Mean and standard deviation of CL
- Mean and standard deviation of quarter-chord CM
- Mean and standard deviation of pressure CD

Pressure CD is calculated from the pressure distribution. It does not include
viscous skin-friction drag.

### Forward output files

Files are saved in the `outputs` folder and are also downloadable from the app:

- `forward_predictions_YYYYMMDD_HHMMSS.csv`
- `forward_cp_plots_YYYYMMDD_HHMMSS.png`

The combined CSV contains every selected airfoil and operating condition. Its
columns are:

| Column | Meaning |
| --- | --- |
| `airfoil` | Airfoil name |
| `alpha_deg` | Angle of attack in degrees |
| `mach` | Mach number |
| `surface` | Upper or lower surface |
| `x_c` | Chordwise coordinate |
| `z_c` | Airfoil vertical coordinate |
| `cp_mean`, `cp_std` | Cp mean and standard deviation |
| `cl_mean`, `cl_std` | CL mean and standard deviation |
| `cm_quarter_chord_mean`, `cm_quarter_chord_std` | Quarter-chord CM statistics |
| `cd_pressure_mean`, `cd_pressure_std` | Pressure-drag statistics |
| `device` | CPU or GPU device used |

## 5. Inverse Prediction

Inverse Prediction finds a geometry whose predicted Cp distributions match
uploaded target pressure data. It does not require the geometry that produced
the target data.

1. Open the **Inverse prediction** tab.
2. Upload a target Cp CSV or JSON file.
3. Enter equal-length lists of angles of attack and Mach numbers. Their order
   must match the conditions in the uploaded file.
4. Under **Optimization settings**, select one initial airfoil guess. This only
   sets the optimizer's starting point; it is not treated as the target.
5. Start with the default optimization settings for the first test.
6. Click **Run inverse prediction**.

The tab displays the designed geometry, predicted and target Cp distributions,
optimization history, and final aerodynamic coefficient statistics.

The default settings use five iterations, four particles, and 50 gradient
samples for a quick functional test. Larger values can improve the search but
increase runtime and CPU/GPU memory use.

### Target Cp CSV format

Use `input_templates/target_cp_template.csv` as a starting point. Required
columns are:

```text
condition,surface,x_c,cp
1,upper,0.00,-0.40
1,upper,0.50,-0.55
1,upper,1.00,0.00
1,lower,0.00,-0.40
1,lower,0.50,0.12
1,lower,1.00,0.00
```

- `condition` identifies an operating condition. Conditions are used in their
  first-appearance order and must match the alpha/Mach lists.
- `surface` values beginning with `u` or `l` identify the upper and lower side.
- `x_c` is chordwise position normalized by chord.
- `cp` is the target pressure coefficient.
- Each surface must include at least two points and span approximately
  `x/c = 0` to `x/c = 1`.

For multiple conditions, append another set of upper/lower rows with condition
`2`, then condition `3`, and so on.

### Target Cp JSON format

Use `input_templates/target_cp_template.json`. The supported structure is:

```json
{
  "conditions": [
    {
      "condition": "1",
      "pressure_data": [
        {"surface": "upper", "x_c": 0.0, "cp": -0.4},
        {"surface": "upper", "x_c": 1.0, "cp": 0.0},
        {"surface": "lower", "x_c": 0.0, "cp": -0.4},
        {"surface": "lower", "x_c": 1.0, "cp": 0.0}
      ]
    }
  ]
}
```

The app interpolates each uploaded surface onto the existing LAM pressure grid.
It then constructs the same Gaussian target distributions used by the original
inverse-design code, with the selected target Cp standard deviation.

### Inverse output files

The `outputs` folder receives one inverse result file:

- `designed_airfoil_YYYYMMDD_HHMMSS.csv`: designed upper and lower surface
  coordinates with geometry uncertainty

Its columns are `surface`, `x_c`, `z_c_mean`, and `z_c_std`. Here,
`z_c_mean` is the designed airfoil's y/c coordinate. The application does not
save a PyTorch `.pt` file.

The native desktop window supports downloading these files. Every result is
also saved automatically in the application's `outputs` folder, so a completed
run is not lost if a Windows download is cancelled.

## 6. Troubleshooting

### Run diagnostics

Open Command Prompt inside the `AirfoilDesigner` folder and run:

```bat
.venv\Scripts\python.exe diagnostics.py
```

### GPU is not detected

1. Confirm the computer has an NVIDIA GPU.
2. Update the NVIDIA graphics driver.
3. Run `setup_windows.bat` again and select option `1`.
4. Use CPU mode if CUDA remains unavailable.

### GPU memory error

- Reduce inverse particles and gradient samples.
- Reduce the forward coefficient sample count.
- Run fewer airfoils or operating conditions at once.
- Close other GPU-intensive applications.
- Select CPU mode when the GPU does not have enough memory.

### Desktop window does not open

Run `repair_windows.bat`, then try `launch_auto.bat`. Windows 10 and 11 normally
include the Microsoft Edge WebView2 Runtime required by the desktop window.

## 7. Notes

- The user interface works with physical coordinates and CST definitions.
- PCA remains an internal representation required by the trained LAM model.
- The application does not upload prediction inputs or results to a cloud
  service.
