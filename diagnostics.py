from pathlib import Path
import platform
import sys

import fastapi
import gradio
import torch


root = Path(__file__).resolve().parent
required = [
    root / "ADAPT" / "__init__.py",
    root / "ADAPT" / "model" / "airfoil_pca.pkl",
    root / "ADAPT" / "model" / "svdkl_pcaInput_weights_params.pt",
    root / "ADAPT" / "model" / "svdkl_pcaInput_weights.pt",
    root / "airfoil_library" / "sc1095.dat",
    root / "airfoil_library" / "naca64a410.dat",
    root / "airfoil_library" / "nasa_sc3_0712b.dat",
    root / "airfoil_library" / "naca0012.dat",
]

print(f"Python: {sys.version.split()[0]} ({platform.architecture()[0]})")
print(f"PyTorch: {torch.__version__}")
print(f"Gradio: {gradio.__version__}")
print(f"FastAPI: {fastapi.__version__}")
print(f"CUDA build: {torch.version.cuda}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

missing = [str(path.relative_to(root)) for path in required if not path.is_file()]
if missing:
    print("Missing required files:")
    for path in missing:
        print(f"  - {path}")
    raise SystemExit(1)

if gradio.__version__ != "5.49.1" or fastapi.__version__ != "0.119.0":
    print("Incompatible interface dependencies detected.")
    print("Run repair_windows.bat, then launch the app again.")
    raise SystemExit(1)

print("All required application files are present.")
