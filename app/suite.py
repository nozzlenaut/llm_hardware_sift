from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .hardware import detect_hardware
from .llama_bench import (
    LlamaBenchCancelled,
    LlamaBenchError,
    LlamaBenchRun,
    parse_cases,
    run_standard_benchmark,
    select_case,
)
from .model_ladder import (
    LadderModel,
    ModelDownloadCancelled,
    ModelDownloadError,
    ModelLadder,
    download_model,
)
from .models import (
    BenchmarkFailure,
    BenchmarkMetrics,
    BenchmarkResult,
    HardwareInfo,
    ModelInfo,
    RuntimeInfo,
    SuiteAttempt,
    SuiteRun,
)
from .version import VERSION

RUNNER_VERSION = VERSION
OOM_PATTERNS = (
    "out of memory",
    "cannot allocate memory",
    "failed to allocate",
    "error_out_of_device_memory",
    "vk_error_out_of_device_memory",
    "hiperroroutofmemory",
    "cuda error: out of memory",
    "ggml_backend_buffer_type_alloc_buffer: failed",
    "failed to create buffer",
    "unable to allocate",
)
DISK_PATTERNS = ("not enough free disk space", "no space left on device")
HASH_PATTERNS = ("sha-256 mismatch", "hash mismatch")
DOWNLOAD_PATTERNS = (
    "download failed",
    "download was interrupted",
    "downloaded size mismatch",
)
UNSUPPORTED_PATTERNS = (
    "unsupported backend",
    "no devices found",
    "failed to initialize",
)


@dataclass(frozen=True)
class SuiteEvent:
    kind: str
    message: str = ""
    model_id: str | None = None
    overall_progress: float | None = None
    model_progress: float | None = None
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SuiteOutcome:
    status: str
    suite: SuiteRun
    suite_file: Path
    completed_models: int


class SuiteControl:
    def __init__(self) -> None:
        self._cancel = threading.Event()
        self._stop_after_current = threading.Event()

    def cancel_now(self) -> None:
        self._cancel.set()

    def stop_after_current(self) -> None:
        self._stop_after_current.set()

    def cancel_requested(self) -> bool:
        return self._cancel.is_set()

    def stop_requested(self) -> bool:
        return self._stop_after_current.is_set()


EventCallback = Callable[[SuiteEvent], None]


def _emit(callback: EventCallback | None, event: SuiteEvent) -> None:
    if callback:
        callback(event)


def _clean_command(command: list[str], model_path: Path, executable: Path) -> list[str]:
    cleaned: list[str] = []
    model_value = str(model_path.resolve())
    executable_value = str(executable.resolve())
    for value in command:
        if value == model_value:
            cleaned.append(f"<MODEL_FILE>/{model_path.name}")
        elif value == executable_value:
            cleaned.append(executable.name)
        else:
            cleaned.append(value)
    return cleaned


def _write_json(payload: object, output_file: Path) -> Path:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(payload, "model_dump"):
        data = payload.model_dump(mode="json")  # type: ignore[attr-defined]
    else:
        data = payload
    output_file.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return output_file


def _write_result(
    result: BenchmarkResult,
    output_dir: Path,
    raw_output: str | None = None,
    raw_stderr: str | None = None,
) -> Path:
    output_file = _write_json(result, output_dir / f"{result.result_id}.json")
    if raw_output is not None or raw_stderr:
        raw_dir = output_dir / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        if raw_output is not None:
            (raw_dir / f"{result.result_id}-llama-bench.json").write_text(
                raw_output, encoding="utf-8"
            )
        if raw_stderr:
            (raw_dir / f"{result.result_id}-llama-bench.stderr.txt").write_text(
                raw_stderr, encoding="utf-8"
            )
    return output_file


def _write_failure(failure: BenchmarkFailure, output_dir: Path) -> Path:
    return _write_json(failure, output_dir / "failures" / f"{failure.failure_id}.json")


def _write_suite(suite: SuiteRun, output_dir: Path) -> Path:
    return _write_json(suite, output_dir / "suites" / f"{suite.suite_id}.json")


def _model_info(model: LadderModel) -> ModelInfo:
    return ModelInfo(
        name=model.display_name,
        file_name=model.file_name,
        file_sha256=model.sha256,
        quantization=model.quantization,
        parameters_billion=model.parameters_billion,
        file_size_bytes=model.size_bytes,
        ladder_model_id=model.model_id,
        source_repository=model.repository,
        source_revision=model.revision,
        source_page=model.source_page,
        license=model.license,
    )


def _build_result(
    bench_run: LlamaBenchRun,
    model_path: Path,
    executable: Path,
    repetitions: int,
    fit_target_mib: int,
    model: LadderModel,
    ladder_id: str,
    hardware: HardwareInfo,
) -> BenchmarkResult:
    cases = parse_cases(bench_run.rows)
    prompt_case = select_case(cases, "prompt_processing", 2048)
    generation_case = select_case(cases, "text_generation", 128)
    first = bench_run.rows[0]
    n_gpu_layers = first.get("n_gpu_layers")
    gpu_layers = int(n_gpu_layers) if n_gpu_layers is not None else None

    return BenchmarkResult(
        hardware=hardware,
        model=_model_info(model),
        runtime=RuntimeInfo(
            backend=f"llama.cpp/{first.get('backends') or 'unknown'}",
            backend_version=(
                f"b{first.get('build_number')}"
                if first.get("build_number")
                else "unknown"
            ),
            runner_version=RUNNER_VERSION,
            context_length=4096,
            gpu_layers=gpu_layers,
            gpu_layer_policy="auto-fit",
            fit_target_mib=fit_target_mib,
            threads=int(first.get("n_threads")) if first.get("n_threads") else None,
            batch_size=int(first.get("n_batch")) if first.get("n_batch") else None,
            ubatch_size=int(first.get("n_ubatch")) if first.get("n_ubatch") else None,
            devices=str(first.get("devices"))
            if first.get("devices") is not None
            else None,
            build_commit=str(first.get("build_commit"))
            if first.get("build_commit")
            else None,
            build_number=int(first.get("build_number"))
            if first.get("build_number")
            else None,
            command=_clean_command(bench_run.command, model_path, executable),
        ),
        metrics=BenchmarkMetrics(
            prompt_tokens_per_second=prompt_case.median_tokens_per_second,
            generation_tokens_per_second=generation_case.median_tokens_per_second,
            prompt_tokens=prompt_case.tokens,
            generated_tokens=generation_case.tokens,
            repetitions=repetitions,
            aggregation="median",
            tests=cases,
        ),
        source="standardized",
        notes=f"Automated ladder run: {ladder_id}",
    )


def classify_failure(message: str, stage_hint: str = "benchmark") -> tuple[str, str]:
    normalized = re.sub(r"\s+", " ", message).strip().lower()
    if any(pattern in normalized for pattern in OOM_PATTERNS):
        return "model_load", "out_of_memory"
    if any(pattern in normalized for pattern in DISK_PATTERNS):
        return "download", "insufficient_disk_space"
    if any(pattern in normalized for pattern in HASH_PATTERNS):
        return "verification", "hash_mismatch"
    if any(pattern in normalized for pattern in UNSUPPORTED_PATTERNS):
        return "model_load", "unsupported_backend"
    if any(pattern in normalized for pattern in DOWNLOAD_PATTERNS):
        return "download", "download_error"
    if stage_hint == "download":
        return "download", "download_error"
    return "benchmark", "benchmark_error"


def _summary(message: str, max_length: int = 1900) -> str:
    compact = re.sub(r"\s+", " ", message).strip()
    return compact[:max_length] or "No diagnostic text was returned."


def _log(
    callback: EventCallback | None, message: str, model_id: str | None = None
) -> None:
    _emit(callback, SuiteEvent("log", message=message, model_id=model_id))


def run_suite(
    *,
    executable: Path,
    ladder: ModelLadder,
    models: Iterable[LadderModel],
    model_dir: Path,
    output_dir: Path,
    keep_models: bool = False,
    repetitions: int = 3,
    threads: int | None = None,
    fit_target_mib: int = 1024,
    backend: str | None = None,
    control: SuiteControl | None = None,
    event_callback: EventCallback | None = None,
) -> SuiteOutcome:
    selected = list(models)
    if not selected:
        raise ValueError("No ladder models were selected")
    active_control = control or SuiteControl()
    hardware = detect_hardware()
    suite = SuiteRun(
        runner_version=RUNNER_VERSION,
        ladder_id=ladder.ladder_id,
        ladder_version=ladder.version,
        hardware=hardware,
        keep_models=keep_models,
        selected_model_ids=[model.model_id for model in selected],
    )
    suite_file = _write_suite(suite, output_dir)
    total = len(selected)
    status = "completed"

    _emit(
        event_callback,
        SuiteEvent(
            "suite_started",
            message=f"Starting {ladder.title}",
            overall_progress=0.0,
            payload={
                "hardware": hardware.model_dump(mode="json"),
                "total_models": total,
            },
        ),
    )
    _log(event_callback, f"Device: {hardware.device_model or 'Unknown device'}")
    _log(event_callback, f"CPU: {hardware.cpu}")
    _log(event_callback, f"GPU: {', '.join(hardware.gpu)}")
    _log(event_callback, f"RAM: {hardware.ram_gb:.2f} GB")

    for index, model in enumerate(selected, start=1):
        if active_control.cancel_requested():
            suite.stop_reason = "cancelled"
            status = "cancelled"
            break

        base_progress = (index - 1) / total * 100
        _emit(
            event_callback,
            SuiteEvent(
                "model_started",
                message=f"{model.display_name} ({model.size_bytes / 1024**3:.2f} GiB)",
                model_id=model.model_id,
                overall_progress=base_progress,
                model_progress=0.0,
                payload={"index": index, "total": total},
            ),
        )
        _log(event_callback, f"[{index}/{total}] {model.display_name}", model.model_id)
        model_path: Path | None = None
        benchmark_completed = False
        current_model_id = model.model_id
        current_base_progress = base_progress
        download_started_at: float | None = None
        download_start_bytes = 0
        download_last_emit = 0.0

        def download_text(message: str, model_id: str = current_model_id) -> None:
            _log(event_callback, message, model_id)

        def download_bytes(
            downloaded: int,
            expected: int,
            model_id: str = current_model_id,
            progress_base: float = current_base_progress,
        ) -> None:
            nonlocal download_last_emit, download_start_bytes, download_started_at
            fraction = min(1.0, downloaded / expected) if expected else 0.0
            now = time.monotonic()
            if download_started_at is None:
                download_started_at = now
                download_start_bytes = downloaded
            elapsed = now - download_started_at
            transferred = max(0, downloaded - download_start_bytes)
            bytes_per_second = transferred / elapsed if elapsed >= 0.25 else None
            eta_seconds = (
                max(0.0, (expected - downloaded) / bytes_per_second)
                if bytes_per_second
                else None
            )
            first_update = download_last_emit == 0.0
            finished = bool(expected and downloaded >= expected)
            if not first_update and not finished and now - download_last_emit < 0.2:
                return
            download_last_emit = now
            _emit(
                event_callback,
                SuiteEvent(
                    "download_progress",
                    model_id=model_id,
                    overall_progress=progress_base + (fraction * 0.7 / total * 100),
                    model_progress=fraction * 70,
                    payload={
                        "downloaded": downloaded,
                        "expected": expected,
                        "bytes_per_second": bytes_per_second,
                        "eta_seconds": eta_seconds,
                    },
                ),
            )

        try:
            model_path = download_model(
                model,
                model_dir,
                progress=download_text,
                progress_status=lambda _message: None,
                progress_bytes=download_bytes,
                cancel_requested=active_control.cancel_requested,
            )
        except ModelDownloadCancelled as exc:
            suite.attempts.append(
                SuiteAttempt(
                    model_id=model.model_id,
                    display_name=model.display_name,
                    status="skipped",
                    reason="cancelled",
                )
            )
            suite.stop_reason = "cancelled"
            status = "cancelled"
            _log(event_callback, str(exc), model.model_id)
            _emit(
                event_callback,
                SuiteEvent(
                    "model_cancelled",
                    message=str(exc),
                    model_id=model.model_id,
                    overall_progress=base_progress,
                ),
            )
            _write_suite(suite, output_dir)
            break
        except ModelDownloadError as exc:
            stage, reason = classify_failure(str(exc), stage_hint="download")
            failure = BenchmarkFailure(
                ladder_id=ladder.ladder_id,
                hardware=hardware,
                model=_model_info(model),
                backend=backend,
                stage=stage,  # type: ignore[arg-type]
                reason=reason,  # type: ignore[arg-type]
                error_summary=_summary(str(exc)),
            )
            failure_file = _write_failure(failure, output_dir)
            suite.attempts.append(
                SuiteAttempt(
                    model_id=model.model_id,
                    display_name=model.display_name,
                    status="failed",
                    record_file=str(failure_file),
                    reason=reason,
                )
            )
            suite.stop_reason = reason
            status = "failed"
            _write_suite(suite, output_dir)
            _emit(
                event_callback,
                SuiteEvent(
                    "model_failed",
                    message=f"{reason}: {exc}",
                    model_id=model.model_id,
                    overall_progress=index / total * 100,
                    model_progress=100.0,
                    payload={"reason": reason, "record_file": str(failure_file)},
                ),
            )
            break

        try:
            _emit(
                event_callback,
                SuiteEvent(
                    "benchmark_started",
                    message="Running pp128, pp2048, tg128, and tg512",
                    model_id=model.model_id,
                    overall_progress=base_progress + (0.7 / total * 100),
                    model_progress=70.0,
                ),
            )
            _log(
                event_callback,
                "Running pp128, pp2048, tg128, and tg512 "
                f"({repetitions} repetitions each)...",
                model.model_id,
            )
            bench_run = run_standard_benchmark(
                executable=executable,
                model_path=model_path,
                repetitions=repetitions,
                threads=threads,
                gpu_layers="auto",
                fit_target_mib=fit_target_mib,
                cancel_requested=active_control.cancel_requested,
                output=lambda line, model_id=current_model_id: _log(
                    event_callback, line, model_id
                ),
            )
            result = _build_result(
                bench_run,
                model_path,
                executable,
                repetitions,
                fit_target_mib,
                model,
                ladder.ladder_id,
                hardware,
            )
            result_file = _write_result(
                result, output_dir, bench_run.stdout, bench_run.stderr
            )
            suite.attempts.append(
                SuiteAttempt(
                    model_id=model.model_id,
                    display_name=model.display_name,
                    status="completed",
                    record_file=str(result_file),
                )
            )
            benchmark_completed = True
            _emit(
                event_callback,
                SuiteEvent(
                    "model_completed",
                    message=(
                        f"{result.metrics.generation_tokens_per_second:.2f} tok/s generation"
                    ),
                    model_id=model.model_id,
                    overall_progress=index / total * 100,
                    model_progress=100.0,
                    payload={
                        "prompt_tps": result.metrics.prompt_tokens_per_second,
                        "generation_tps": result.metrics.generation_tokens_per_second,
                        "record_file": str(result_file),
                    },
                ),
            )
            _log(
                event_callback,
                "Completed — "
                f"prompt {result.metrics.prompt_tokens_per_second:.2f} tok/s; "
                f"generation {result.metrics.generation_tokens_per_second:.2f} tok/s",
                model.model_id,
            )
        except LlamaBenchCancelled as exc:
            suite.attempts.append(
                SuiteAttempt(
                    model_id=model.model_id,
                    display_name=model.display_name,
                    status="skipped",
                    reason="cancelled",
                )
            )
            suite.stop_reason = "cancelled"
            status = "cancelled"
            _log(event_callback, str(exc), model.model_id)
            _emit(
                event_callback,
                SuiteEvent(
                    "model_cancelled",
                    message=str(exc),
                    model_id=model.model_id,
                    overall_progress=base_progress + (0.7 / total * 100),
                ),
            )
            break
        except LlamaBenchError as exc:
            diagnostic = exc.diagnostics or str(exc)
            stage, reason = classify_failure(diagnostic)
            failure = BenchmarkFailure(
                ladder_id=ladder.ladder_id,
                hardware=hardware,
                model=_model_info(model),
                backend=backend,
                stage=stage,  # type: ignore[arg-type]
                reason=reason,  # type: ignore[arg-type]
                error_summary=_summary(diagnostic),
            )
            failure_file = _write_failure(failure, output_dir)
            suite.attempts.append(
                SuiteAttempt(
                    model_id=model.model_id,
                    display_name=model.display_name,
                    status="failed",
                    record_file=str(failure_file),
                    reason=reason,
                )
            )
            suite.stop_reason = reason
            status = "failed"
            _emit(
                event_callback,
                SuiteEvent(
                    "model_failed",
                    message=f"{reason}: {_summary(diagnostic, 500)}",
                    model_id=model.model_id,
                    overall_progress=index / total * 100,
                    model_progress=100.0,
                    payload={"reason": reason, "record_file": str(failure_file)},
                ),
            )
        finally:
            if model_path is not None and model_path.exists():
                if benchmark_completed and not keep_models:
                    try:
                        model_path.unlink()
                        _log(
                            event_callback,
                            f"Deleted {model_path.name} before continuing.",
                            model.model_id,
                        )
                    except OSError as exc:
                        _log(
                            event_callback,
                            f"Warning: could not delete {model_path.name}: {exc}",
                            model.model_id,
                        )
                elif not benchmark_completed:
                    _log(
                        event_callback,
                        f"Kept {model_path.name} so this tier can be retried without downloading.",
                        model.model_id,
                    )

        _write_suite(suite, output_dir)
        if status in {"failed", "cancelled"}:
            break
        if active_control.stop_requested():
            suite.stop_reason = "stopped_after_current"
            status = "stopped"
            _write_suite(suite, output_dir)
            _log(event_callback, "Stopped after the current model as requested.")
            break

    suite_file = _write_suite(suite, output_dir)
    completed = sum(attempt.status == "completed" for attempt in suite.attempts)
    _emit(
        event_callback,
        SuiteEvent(
            "suite_finished",
            message=suite.stop_reason or "All selected models completed.",
            overall_progress=(completed / total * 100) if status == "stopped" else None,
            payload={
                "status": status,
                "completed": completed,
                "suite_file": str(suite_file),
                "stop_reason": suite.stop_reason,
            },
        ),
    )
    return SuiteOutcome(status, suite, suite_file, completed)
