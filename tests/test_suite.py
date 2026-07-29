from __future__ import annotations

import hashlib
from pathlib import Path

from app.llama_bench import LlamaBenchRun
from app.model_ladder import LadderModel, ModelLadder
from app.models import HardwareInfo
from app.suite import SuiteControl, run_suite


def ladder_model(model_id: str, order: int, name: str) -> LadderModel:
    content = name.encode()
    return LadderModel(
        model_id=model_id,
        order=order,
        display_name=name,
        family="Test",
        parameters_billion=float(order),
        quantization="Q4_K_M",
        repository="example/test",
        file_name=f"{model_id}.gguf",
        sha256=hashlib.sha256(content).hexdigest(),
        size_bytes=len(content),
        license="MIT",
    )


def fake_hardware() -> HardwareInfo:
    return HardwareInfo(
        cpu="AMD Ryzen Z1 Extreme",
        gpu=["AMD Radeon Graphics"],
        ram_gb=16,
        os="Windows 11",
        architecture="AMD64",
        device_model="ASUSTeK COMPUTER INC. ROG Ally",
        memory_type="shared",
    )


def fake_bench_run(executable: Path, model_path: Path) -> LlamaBenchRun:
    common = {
        "backends": "Vulkan,CPU",
        "build_number": 9999,
        "n_gpu_layers": 99,
        "n_threads": 8,
        "n_batch": 2048,
        "n_ubatch": 512,
        "devices": "Vulkan0",
    }
    rows = [
        {
            **common,
            "n_prompt": 128,
            "n_gen": 0,
            "avg_ts": 200,
            "samples_ts": [190, 200, 210],
        },
        {
            **common,
            "n_prompt": 2048,
            "n_gen": 0,
            "avg_ts": 100,
            "samples_ts": [95, 100, 105],
        },
        {
            **common,
            "n_prompt": 0,
            "n_gen": 128,
            "avg_ts": 20,
            "samples_ts": [19, 20, 21],
        },
        {
            **common,
            "n_prompt": 0,
            "n_gen": 512,
            "avg_ts": 18,
            "samples_ts": [17, 18, 19],
        },
    ]
    return LlamaBenchRun(
        rows=rows,
        command=[str(executable), "-m", str(model_path)],
        stdout="[]",
        stderr="",
    )


def install_fakes(monkeypatch, tmp_path: Path) -> None:
    import app.suite as module

    monkeypatch.setattr(module, "detect_hardware", fake_hardware)

    def download(model, model_dir, **kwargs):
        path = Path(model_dir) / model.file_name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(model.display_name.encode())
        kwargs["progress"](
            f"Downloading {model.display_name} ({model.size_bytes} bytes)..."
        )
        kwargs["progress_status"]("100.0%")
        kwargs["progress_bytes"](model.size_bytes, model.size_bytes)
        return path

    def benchmark(*, executable, model_path, **_kwargs):
        return fake_bench_run(executable, model_path)

    monkeypatch.setattr(module, "download_model", download)
    monkeypatch.setattr(module, "run_standard_benchmark", benchmark)


def test_suite_saves_result_and_deletes_completed_model(
    monkeypatch, tmp_path: Path
) -> None:
    install_fakes(monkeypatch, tmp_path)
    model = ladder_model("test-1b", 1, "Test 1B")
    ladder = ModelLadder(
        ladder_id="test",
        version="1",
        title="Test ladder",
        description="Test",
        models=[model],
    )

    outcome = run_suite(
        executable=tmp_path / "llama-bench.exe",
        ladder=ladder,
        models=[model],
        model_dir=tmp_path / "models",
        output_dir=tmp_path / "results",
    )

    assert outcome.status == "completed"
    assert outcome.completed_models == 1
    assert outcome.suite_file.is_file()
    assert outcome.suite.selected_model_ids == [model.model_id]
    assert not (tmp_path / "models" / model.file_name).exists()
    assert len(list((tmp_path / "results").glob("*.json"))) == 1


def test_suite_emits_structured_download_progress_without_status_log(
    monkeypatch, tmp_path: Path
) -> None:
    install_fakes(monkeypatch, tmp_path)
    model = ladder_model("test-1b", 1, "Test 1B")
    ladder = ModelLadder(
        ladder_id="test",
        version="1",
        title="Test ladder",
        description="Test",
        models=[model],
    )
    events = []

    run_suite(
        executable=tmp_path / "llama-bench.exe",
        ladder=ladder,
        models=[model],
        model_dir=tmp_path / "models",
        output_dir=tmp_path / "results",
        event_callback=events.append,
    )

    log_messages = [event.message for event in events if event.kind == "log"]
    progress_events = [
        event for event in events if event.kind == "download_progress"
    ]
    assert not any("100.0%" in message for message in log_messages)
    assert len(progress_events) == 1
    assert progress_events[0].payload["downloaded"] == model.size_bytes
    assert "bytes_per_second" in progress_events[0].payload
    assert "eta_seconds" in progress_events[0].payload


def test_stop_after_current_finishes_one_model(monkeypatch, tmp_path: Path) -> None:
    install_fakes(monkeypatch, tmp_path)
    first = ladder_model("test-1b", 1, "Test 1B")
    second = ladder_model("test-2b", 2, "Test 2B")
    ladder = ModelLadder(
        ladder_id="test",
        version="1",
        title="Test ladder",
        description="Test",
        models=[first, second],
    )
    control = SuiteControl()
    control.stop_after_current()

    outcome = run_suite(
        executable=tmp_path / "llama-bench.exe",
        ladder=ladder,
        models=[first, second],
        model_dir=tmp_path / "models",
        output_dir=tmp_path / "results",
        control=control,
    )

    assert outcome.status == "stopped"
    assert outcome.completed_models == 1
    assert outcome.suite.stop_reason == "stopped_after_current"
