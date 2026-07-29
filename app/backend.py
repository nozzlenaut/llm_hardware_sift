from __future__ import annotations

import platform
from dataclasses import dataclass

from .models import HardwareInfo


@dataclass(frozen=True)
class BackendChoice:
    backend_id: str
    label: str
    reason: str


BACKEND_LABELS = {
    "vulkan": "Vulkan — AMD / Intel graphics",
    "cuda12": "CUDA 12 — NVIDIA graphics",
    "cuda13": "CUDA 13 — newer NVIDIA drivers",
    "hip": "HIP — AMD Radeon",
    "metal": "Metal — Apple Silicon",
    "cpu": "CPU only",
}


def available_backends(system: str | None = None) -> list[str]:
    current = system or platform.system()
    if current == "Darwin":
        return ["metal"]
    if current == "Windows":
        return ["vulkan", "cuda12", "cuda13", "hip", "cpu"]
    if current == "Linux":
        return ["vulkan", "cpu"]
    return ["cpu"]


def recommend_backend(
    hardware: HardwareInfo,
    system: str | None = None,
) -> BackendChoice:
    current = system or platform.system()
    gpu_text = " ".join(hardware.gpu).lower()

    if current == "Darwin":
        backend = "metal"
        reason = "Apple Silicon uses the Metal accelerator."
    elif "nvidia" in gpu_text or "geforce" in gpu_text or "quadro" in gpu_text:
        backend = "cuda12"
        reason = (
            "An NVIDIA GPU was detected; CUDA 12 is the broad compatibility choice."
        )
    elif any(marker in gpu_text for marker in ("amd", "radeon", "intel", "arc")):
        backend = "vulkan"
        reason = "Integrated or non-NVIDIA graphics were detected; Vulkan is the portable choice."
    else:
        backend = "cpu"
        reason = "No supported graphics accelerator was identified, so CPU is the safe default."

    if backend not in available_backends(current):
        backend = "cpu"
        reason = (
            "This operating system does not support the detected accelerator backend."
        )
    return BackendChoice(backend, BACKEND_LABELS[backend], reason)


def backend_label(backend_id: str) -> str:
    return BACKEND_LABELS.get(backend_id, backend_id)
