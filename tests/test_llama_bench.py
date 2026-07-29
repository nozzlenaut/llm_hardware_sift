from pathlib import Path

from app.llama_bench import build_standard_command, parse_cases, select_case


SAMPLE_ROWS = [
    {
        "n_prompt": 2048,
        "n_gen": 0,
        "n_depth": 0,
        "avg_ts": 100.0,
        "stddev_ts": 5.0,
        "samples_ts": [90.0, 100.0, 110.0],
    },
    {
        "n_prompt": 0,
        "n_gen": 128,
        "n_depth": 0,
        "avg_ts": 20.0,
        "stddev_ts": 1.0,
        "samples_ts": [19.0, 20.0, 22.0],
    },
]


def test_parse_cases_uses_sample_median():
    cases = parse_cases(SAMPLE_ROWS)
    prompt = select_case(cases, "prompt_processing", 2048)
    generation = select_case(cases, "text_generation", 128)
    assert prompt.median_tokens_per_second == 100.0
    assert generation.median_tokens_per_second == 20.0


def test_auto_gpu_layers_uses_fit_target_without_literal_auto_ngl():
    command = build_standard_command(
        Path("llama-bench.exe"),
        Path("model.gguf"),
        gpu_layers="auto",
    )
    assert "-fitt" in command
    assert "-ngl" not in command


def test_explicit_gpu_layers_are_preserved():
    command = build_standard_command(
        Path("llama-bench.exe"),
        Path("model.gguf"),
        gpu_layers=12,
    )
    ngl_index = command.index("-ngl")
    assert command[ngl_index + 1] == "12"


def test_macos_arm64_selects_metal_archive(monkeypatch):
    import app.llama_bench as module

    monkeypatch.setattr(module.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(module.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(module, "is_rosetta_translated", lambda: False)
    assert module._asset_suffix("metal") == "bin-macos-arm64.tar.gz"


def test_rosetta_is_rejected(monkeypatch):
    import pytest
    import app.llama_bench as module

    monkeypatch.setattr(module.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(module.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(module, "is_rosetta_translated", lambda: True)
    with pytest.raises(module.LlamaBenchError, match="Rosetta"):
        module.validate_native_runtime()



def test_macos_local_build_is_metal_and_pins_deployment_target(monkeypatch, tmp_path):
    import app.llama_bench as module

    monkeypatch.setattr(module.platform, "mac_ver", lambda: ("15.4.1", ("", "", ""), ""))
    configure, build = module._macos_build_commands(
        Path("/venv/bin/cmake"),
        tmp_path / "source",
        tmp_path / "build",
        8,
    )
    assert "-DGGML_METAL=ON" in configure
    assert "-DGGML_METAL_EMBED_LIBRARY=ON" in configure
    assert "-DCMAKE_OSX_DEPLOYMENT_TARGET=15.4" in configure
    assert "-DBUILD_SHARED_LIBS=OFF" in configure
    assert build[-2:] == ["-j", "8"]
    assert "llama-bench" in build


def test_find_cmake_prefers_virtual_environment(monkeypatch, tmp_path):
    import app.llama_bench as module

    fake_python = tmp_path / "bin" / "python"
    fake_cmake = tmp_path / "bin" / "cmake"
    fake_cmake.parent.mkdir(parents=True)
    fake_python.write_text("")
    fake_cmake.write_text("")
    monkeypatch.setattr(module.sys, "executable", str(fake_python))
    monkeypatch.setattr(module.shutil, "which", lambda name: None)
    assert module._find_cmake() == fake_cmake


def test_find_cmake_uses_unresolved_venv_python_path(monkeypatch, tmp_path):
    import app.llama_bench as module

    venv_bin = tmp_path / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    fake_python = venv_bin / "python"
    fake_cmake = venv_bin / "cmake"
    fake_python.write_text("")
    fake_cmake.write_text("")
    monkeypatch.setattr(module.sys, "executable", str(fake_python))
    monkeypatch.setattr(module.sys, "prefix", str(tmp_path / ".venv"))
    monkeypatch.setattr(module.shutil, "which", lambda _name: None)

    assert module._find_cmake() == fake_cmake.absolute()


def test_cuda_release_requires_three_assets():
    import app.llama_bench as module

    assert module._cuda_asset_names("b10172", "cuda12") == (
        "llama-b10172-bin-win-cpu-x64.zip",
        "llama-b10172-bin-win-cuda-12.4-x64.zip",
        "cudart-llama-bin-win-cuda-12.4-x64.zip",
    )


def test_cuda_device_validation_rejects_cpu_only_output():
    import app.llama_bench as module

    assert module._backend_output_matches(
        "cuda12", "CUDA0: NVIDIA GeForce RTX 3060 (12288 MiB)"
    )
    assert not module._backend_output_matches("cuda12", "BLAS: CPU")


def test_result_backend_validation_rejects_cpu_for_cuda():
    import app.llama_bench as module

    assert module._rows_match_backend("cuda12", [{"backends": "CUDA,CPU"}])
    assert not module._rows_match_backend("cuda12", [{"backends": "CPU"}])


def test_linux_arm64_selects_cpu_archive(monkeypatch):
    import app.llama_bench as module

    monkeypatch.setattr(module.platform, "system", lambda: "Linux")
    monkeypatch.setattr(module.platform, "machine", lambda: "aarch64")
    assert module._asset_suffix("cpu") == "bin-ubuntu-arm64.tar.gz"
    assert module._asset_suffix("vulkan") == "bin-ubuntu-vulkan-arm64.tar.gz"


def test_linux_x64_selects_cpu_archive(monkeypatch):
    import app.llama_bench as module

    monkeypatch.setattr(module.platform, "system", lambda: "Linux")
    monkeypatch.setattr(module.platform, "machine", lambda: "x86_64")
    assert module._asset_suffix("cpu") == "bin-ubuntu-x64.tar.gz"


def test_linux_cpu_build_uses_native_optimizations(tmp_path):
    import app.llama_bench as module

    configure, build = module._linux_build_commands(
        Path("/usr/bin/cmake"),
        tmp_path / "source",
        tmp_path / "build",
        4,
        "cpu",
    )
    assert "-DGGML_NATIVE=ON" in configure
    assert "-DGGML_VULKAN=ON" not in configure
    assert build[-2:] == ["-j", "4"]


def test_linux_vulkan_build_enables_vulkan(tmp_path):
    import app.llama_bench as module

    configure, _ = module._linux_build_commands(
        Path("/usr/bin/cmake"),
        tmp_path / "source",
        tmp_path / "build",
        4,
        "vulkan",
    )
    assert "-DGGML_VULKAN=ON" in configure
