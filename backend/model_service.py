from __future__ import annotations

import gc
import threading
from dataclasses import dataclass

import torch

from ADAPT import adapt
from ADAPT.geometry import lam_pca_transformer


@dataclass
class LoadedModel:
    model: object
    transformer: lam_pca_transformer
    device: torch.device


class ModelService:
    """Load one LAM model at a time and move it to the requested device."""

    def __init__(self) -> None:
        self._loaded: LoadedModel | None = None
        self._lock = threading.RLock()

    @staticmethod
    def cuda_available() -> bool:
        return bool(torch.cuda.is_available())

    @staticmethod
    def device_report() -> str:
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            return f"CUDA available: Yes | GPU: {name} | CUDA: {torch.version.cuda}"
        return "CUDA available: No | CPU mode is available"

    @staticmethod
    def resolve_device(choice: str) -> torch.device:
        if choice == "CPU":
            return torch.device("cpu")
        if choice == "NVIDIA GPU":
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "NVIDIA GPU was selected, but this PyTorch installation cannot use CUDA. "
                    "Run setup_windows.bat again and choose the NVIDIA GPU option."
                )
            return torch.device("cuda:0")
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    def load(self, choice: str) -> LoadedModel:
        target = self.resolve_device(choice)
        with self._lock:
            if self._loaded is not None and self._loaded.device == target:
                return self._loaded

            self.unload()
            model, likelihood = adapt.unpack_model(
                model_version="pca", output_device=target, verbose=False
            )
            model.load_weights(likelihood)

            # ADAPT initializes some lazy model state on the first prediction.
            dummy = adapt.input_data(
                "NACA 0012",
                0.0,
                0.0,
                200,
                output_device=target,
                model_version="pca",
            )
            _ = model.predict(dummy, get_coeff=False, get_grad=False)["cp_distribution"]

            self._loaded = LoadedModel(
                model=model,
                transformer=lam_pca_transformer(target),
                device=target,
            )
            return self._loaded

    def unload(self) -> None:
        if self._loaded is not None:
            del self._loaded
            self._loaded = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
