from app.backend import available_backends, recommend_backend
from app.models import HardwareInfo


def hardware(gpu: str) -> HardwareInfo:
    return HardwareInfo(
        cpu="Example CPU",
        gpu=[gpu],
        ram_gb=16,
        os="Windows 11",
        architecture="AMD64",
    )


def test_rog_ally_style_amd_graphics_recommends_vulkan() -> None:
    choice = recommend_backend(
        hardware("AMD Radeon Graphics"),
        system="Windows",
    )
    assert choice.backend_id == "vulkan"


def test_nvidia_windows_recommends_cuda12() -> None:
    choice = recommend_backend(
        hardware("NVIDIA GeForce RTX 3060"),
        system="Windows",
    )
    assert choice.backend_id == "cuda12"


def test_macos_only_offers_metal() -> None:
    assert available_backends("Darwin") == ["metal"]
