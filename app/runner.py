from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from typing import Iterable

import requests

from .hardware import detect_hardware
from .llama_bench import (
    configured_backend_details,
    LlamaBenchError,
    LlamaBenchRun,
    list_devices,
    parse_cases,
    resolve_llama_bench,
    run_standard_benchmark,
    select_case,
    setup_llama_cpp,
)
from .model_ladder import (
    DEFAULT_LADDER_FILE,
    DEFAULT_MODEL_DIR,
    LadderModel,
    ModelDownloadError,
    ModelLadder,
    download_model,
    load_ladder,
    sha256_file,
)
from .models import (
    BenchmarkFailure,
    BenchmarkMetrics,
    BenchmarkResult,
    ModelInfo,
    RuntimeInfo,
    SuiteAttempt,
    SuiteRun,
)
from .version import VERSION


RUNNER_VERSION = VERSION
DEFAULT_OUTPUT_DIR = Path("results")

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
DOWNLOAD_PATTERNS = ("download failed", "download was interrupted", "downloaded size mismatch")
UNSUPPORTED_PATTERNS = ("unsupported backend", "no devices found", "failed to initialize")


def infer_quantization(file_name: str) -> str | None:
    known = (
        "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ2_M",
        "Q2_K", "Q3_K_S", "Q3_K_M", "Q3_K_L", "Q4_0", "Q4_K_S",
        "Q4_K_M", "Q5_0", "Q5_K_S", "Q5_K_M", "Q6_K", "Q8_0",
        "FP16", "BF16", "FP8", "FP4",
    )
    upper_name = file_name.upper()
    return next((quant for quant in known if quant in upper_name), None)


def choose_model_file() -> Path | None:
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError:
        return None
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    selected = filedialog.askopenfilename(
        title="Choose a GGUF model to benchmark",
        filetypes=[("GGUF models", "*.gguf"), ("All files", "*.*")],
    )
    root.destroy()
    return Path(selected) if selected else None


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


def _model_info_from_ladder(model: LadderModel) -> ModelInfo:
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
    *,
    bench_run: LlamaBenchRun,
    model_path: Path,
    executable: Path,
    repetitions: int,
    fit_target_mib: int,
    model_info: ModelInfo,
    notes: str | None = None,
) -> BenchmarkResult:
    cases = parse_cases(bench_run.rows)
    prompt_case = select_case(cases, "prompt_processing", 2048)
    generation_case = select_case(cases, "text_generation", 128)
    first = bench_run.rows[0]

    n_gpu_layers = first.get("n_gpu_layers")
    gpu_layers = int(n_gpu_layers) if n_gpu_layers is not None else None

    return BenchmarkResult(
        hardware=detect_hardware(),
        model=model_info,
        runtime=RuntimeInfo(
            backend=f"llama.cpp/{first.get('backends') or 'unknown'}",
            backend_version=(
                f"b{first.get('build_number')}" if first.get("build_number") else "unknown"
            ),
            runner_version=RUNNER_VERSION,
            context_length=4096,
            gpu_layers=gpu_layers,
            gpu_layer_policy="auto-fit",
            fit_target_mib=fit_target_mib,
            threads=int(first.get("n_threads")) if first.get("n_threads") else None,
            batch_size=int(first.get("n_batch")) if first.get("n_batch") else None,
            ubatch_size=int(first.get("n_ubatch")) if first.get("n_ubatch") else None,
            devices=str(first.get("devices")) if first.get("devices") is not None else None,
            build_commit=str(first.get("build_commit")) if first.get("build_commit") else None,
            build_number=int(first.get("build_number")) if first.get("build_number") else None,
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
        notes=notes,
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


def _filter_ladder_models(
    ladder: ModelLadder,
    start_at: str | None,
    max_model: str | None,
) -> list[LadderModel]:
    all_models = ladder.ordered_models()
    ids = {model.model_id for model in all_models}
    if start_at and start_at not in ids:
        raise ValueError(f"Unknown --start-at model id: {start_at}")
    if max_model and max_model not in ids:
        raise ValueError(f"Unknown --max-model model id: {max_model}")

    start_order = (
        next(model.order for model in all_models if model.model_id == start_at)
        if start_at
        else all_models[0].order
    )
    default_max_order = ladder.default_models()[-1].order
    max_order = (
        next(model.order for model in all_models if model.model_id == max_model)
        if max_model
        else max(default_max_order, start_order)
    )
    if start_order > max_order:
        raise ValueError("--start-at cannot come after --max-model in the ladder")
    return [model for model in all_models if start_order <= model.order <= max_order]


def _confirm_suite(ladder: ModelLadder, models: Iterable[LadderModel], keep_models: bool) -> bool:
    selected = list(models)
    print(f"\nBenchmark ladder: {ladder.title} ({ladder.version})")
    print("Models will be downloaded and tested strictly in this order:")
    for model in selected:
        gib = model.size_bytes / 1024**3
        suffix = " — optional homelab extension" if model.optional else ""
        print(f"  {model.order}. {model.display_name} ({gib:.2f} GiB){suffix}")
    print("\nEach exact file is SHA-256 verified before it runs.")
    print("The suite stops after the first download, verification, load, or benchmark failure.")
    if keep_models:
        print("Downloaded models will be kept.")
    else:
        print("Each completed model is deleted before the next one downloads.")
    print(f"Nothing is uploaded automatically in v{VERSION}; results are saved locally.")
    answer = input("\nStart the suite? [y/N]: ").strip().lower()
    return answer in {"y", "yes"}


def setup_command(args: argparse.Namespace) -> int:
    try:
        executable = setup_llama_cpp(args.backend, force=args.force)
        devices = list_devices(executable)
    except LlamaBenchError as exc:
        print(f"Setup failed: {exc}", file=sys.stderr)
        return 1
    print(f"llama-bench ready: {executable}")
    print("\nDetected llama.cpp devices:")
    print(devices)
    return 0


def doctor_command(args: argparse.Namespace) -> int:
    print(f"LLM Hardware Sift runner: {RUNNER_VERSION}")
    hardware = detect_hardware()
    print(f"CPU: {hardware.cpu}")
    print(f"GPU: {', '.join(hardware.gpu)}")
    if hardware.device_model:
        print(f"Device: {hardware.device_model}")
    if hardware.chipset:
        print(f"Chipset: {hardware.chipset}")
    print(f"RAM: {hardware.ram_gb:.2f} GB")
    try:
        executable = resolve_llama_bench(args.llama_bench)
        print(f"llama-bench: {executable}")
        print(list_devices(executable))
    except LlamaBenchError as exc:
        print(f"llama-bench: NOT READY ({exc})")
        return 1
    return 0


def show_ladder_command(args: argparse.Namespace) -> int:
    try:
        ladder = load_ladder(args.ladder)
        models = _filter_ladder_models(ladder, args.start_at, args.max_model)
    except (ModelDownloadError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print(f"{ladder.title} ({ladder.ladder_id}, {ladder.version})")
    print(ladder.description)
    for model in models:
        print(
            f"{model.order}. {model.model_id}: {model.display_name} | "
            f"{model.size_bytes / 1024**3:.2f} GiB | {model.repository}@{model.revision}"
        )
        print(f"   SHA-256: {model.sha256}")
    return 0


def benchmark_command(args: argparse.Namespace) -> int:
    model_path = Path(args.model_file).expanduser() if args.model_file else choose_model_file()
    if model_path is None:
        print("No model was selected.", file=sys.stderr)
        return 1
    model_path = model_path.resolve()
    if not model_path.is_file():
        print(f"Model file was not found: {model_path}", file=sys.stderr)
        return 1
    if model_path.suffix.lower() != ".gguf":
        print("The selected model must be a .gguf file.", file=sys.stderr)
        return 1

    try:
        executable = resolve_llama_bench(args.llama_bench)
    except LlamaBenchError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print(f"Model: {model_path.name}")
    print("Running standardized tests: pp128, pp2048, tg128, tg512")
    print("llama.cpp will automatically fit as many layers as practical on the device.")
    try:
        bench_run = run_standard_benchmark(
            executable=executable,
            model_path=model_path,
            repetitions=args.repetitions,
            threads=args.threads,
            gpu_layers=args.gpu_layers,
            fit_target_mib=args.fit_target_mib,
        )
    except LlamaBenchError as exc:
        print(f"Benchmark failed: {exc}", file=sys.stderr)
        return 1

    first = bench_run.rows[0]
    model_name = args.model or str(first.get("model_type") or model_path.stem)
    file_hash = None
    if not args.skip_hash:
        print("Hashing model file for exact-match verification...")
        file_hash = sha256_file(model_path)

    result = _build_result(
        bench_run=bench_run,
        model_path=model_path,
        executable=executable,
        repetitions=args.repetitions,
        fit_target_mib=args.fit_target_mib,
        model_info=ModelInfo(
            name=model_name,
            file_name=model_path.name,
            file_sha256=file_hash,
            quantization=args.quant or infer_quantization(model_path.name),
            parameters_billion=(
                float(first.get("model_n_params")) / 1_000_000_000
                if first.get("model_n_params")
                else None
            ),
            file_size_bytes=model_path.stat().st_size,
        ),
        notes=args.notes,
    )

    output_file = _write_result(
        result,
        Path(args.output_dir),
        bench_run.stdout,
        bench_run.stderr,
    )
    print("\nBenchmark complete")
    print(f"Prompt processing: {result.metrics.prompt_tokens_per_second:.2f} tok/s")
    print(f"Text generation: {result.metrics.generation_tokens_per_second:.2f} tok/s")
    print(f"Saved result: {output_file}")
    if file_hash is None:
        print("Note: hashing was skipped, so this manual-file result is not exact-file verified.")
    return 0


def benchmark_suite_command(args: argparse.Namespace) -> int:
    output_dir = Path(args.output_dir)
    model_dir = Path(args.model_dir)
    try:
        executable = resolve_llama_bench(args.llama_bench)
        ladder = load_ladder(args.ladder)
        selected_models = _filter_ladder_models(ladder, args.start_at, args.max_model)
    except (LlamaBenchError, ModelDownloadError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    if not selected_models:
        print("No ladder models were selected.", file=sys.stderr)
        return 1

    configured = configured_backend_details() or {}
    configured_path = Path(str(configured.get("llama_bench") or ""))
    backend = (
        str(configured.get("backend"))
        if configured_path.is_file()
        and configured_path.resolve() == executable.resolve()
        and configured.get("backend")
        else None
    )

    if not args.yes and not _confirm_suite(ladder, selected_models, args.keep_models):
        print("Suite cancelled. Nothing was downloaded.")
        return 0

    hardware = detect_hardware()
    suite = SuiteRun(
        ladder_id=ladder.ladder_id,
        ladder_version=ladder.version,
        hardware=hardware,
        keep_models=args.keep_models,
        selected_model_ids=[model.model_id for model in selected_models],
    )

    print("\nStarting ordered benchmark suite.")
    if hardware.device_model:
        print(f"Device: {hardware.device_model}")
    if hardware.chipset:
        print(f"Chipset: {hardware.chipset}")
    print(f"CPU: {hardware.cpu}")
    print(f"GPU: {', '.join(hardware.gpu)}")
    print(f"RAM: {hardware.ram_gb:.2f} GB")
    if hardware.memory_type:
        print(f"Memory type: {hardware.memory_type}")

    exit_code = 0
    try:
        for index, model in enumerate(selected_models, start=1):
            print("\n" + "=" * 72)
            print(f"[{index}/{len(selected_models)}] {model.display_name}")
            print("=" * 72)
            model_path: Path | None = None
            benchmark_completed = False

            try:
                model_path = download_model(model, model_dir)
            except ModelDownloadError as exc:
                stage, reason = classify_failure(str(exc), stage_hint="download")
                failure = BenchmarkFailure(
                    ladder_id=ladder.ladder_id,
                    hardware=hardware,
                    model=_model_info_from_ladder(model),
                    backend=backend,
                    stage=stage,
                    reason=reason,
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
                print(f"Stopped: {reason}. Failure record: {failure_file}", file=sys.stderr)
                exit_code = 1
                break

            try:
                print("Running pp128, pp2048, tg128, and tg512 (3 repetitions each)...")
                bench_run = run_standard_benchmark(
                    executable=executable,
                    model_path=model_path,
                    repetitions=args.repetitions,
                    threads=args.threads,
                    gpu_layers="auto",
                    fit_target_mib=args.fit_target_mib,
                )
                result = _build_result(
                    bench_run=bench_run,
                    model_path=model_path,
                    executable=executable,
                    repetitions=args.repetitions,
                    fit_target_mib=args.fit_target_mib,
                    model_info=_model_info_from_ladder(model),
                    notes=f"Automated ladder run: {ladder.ladder_id}",
                )
                result_file = _write_result(
                    result,
                    output_dir,
                    bench_run.stdout,
                    bench_run.stderr,
                )
                suite.attempts.append(
                    SuiteAttempt(
                        model_id=model.model_id,
                        display_name=model.display_name,
                        status="completed",
                        record_file=str(result_file),
                    )
                )
                print("\nCompleted")
                print(f"  Prompt processing: {result.metrics.prompt_tokens_per_second:.2f} tok/s")
                print(f"  Text generation:   {result.metrics.generation_tokens_per_second:.2f} tok/s")
                if result.runtime.gpu_layers is None or result.runtime.gpu_layers < 0:
                    print("  GPU offload:       automatic (exact layer count not reported)")
                else:
                    print(f"  GPU layers used:   {result.runtime.gpu_layers}")
                print(f"  Result:            {result_file}")
                benchmark_completed = True
            except LlamaBenchError as exc:
                diagnostic = exc.diagnostics or str(exc)
                stage, reason = classify_failure(diagnostic)
                failure = BenchmarkFailure(
                    ladder_id=ladder.ladder_id,
                    hardware=hardware,
                    model=_model_info_from_ladder(model),
                    backend=backend,
                    stage=stage,
                    reason=reason,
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
                print(f"\nStopped: {reason}. Failure record: {failure_file}", file=sys.stderr)
                exit_code = 1
                break
            finally:
                if model_path is not None and model_path.exists():
                    if benchmark_completed and not args.keep_models:
                        try:
                            model_path.unlink()
                            print(f"Deleted {model_path.name} before continuing.")
                        except OSError as exc:
                            print(
                                f"Warning: could not delete {model_path.name}: {exc}",
                                file=sys.stderr,
                            )
                    elif not benchmark_completed:
                        print(
                            f"Kept {model_path.name} so the failed tier can be retried "
                            "without downloading it again."
                        )
    except KeyboardInterrupt:
        suite.stop_reason = "cancelled"
        print("\nSuite cancelled by user. Any partial download was kept for resume.", file=sys.stderr)
        exit_code = 130

    suite_file = _write_suite(suite, output_dir)
    completed = sum(attempt.status == "completed" for attempt in suite.attempts)
    print("\n" + "=" * 72)
    print(f"Suite summary: {completed} model(s) completed")
    if suite.stop_reason:
        print(f"Stop reason: {suite.stop_reason}")
    else:
        print("All selected models completed.")
    print(f"Suite record: {suite_file}")
    print("Results remain local until you explicitly submit or open a pull request.")
    return exit_code


def run_command(args: argparse.Namespace) -> int:
    model_path = Path(args.model_file)
    file_hash = sha256_file(model_path) if model_path.exists() and model_path.is_file() else None
    result = BenchmarkResult(
        hardware=detect_hardware(),
        model=ModelInfo(
            name=args.model,
            file_name=model_path.name,
            file_sha256=file_hash,
            quantization=args.quant or infer_quantization(model_path.name),
            file_size_bytes=model_path.stat().st_size if model_path.exists() else None,
        ),
        runtime=RuntimeInfo(
            backend=args.backend,
            backend_version=args.backend_version,
            context_length=args.context,
            gpu_layers=args.gpu_layers,
            gpu_layer_policy="manual",
            threads=args.threads,
        ),
        metrics=BenchmarkMetrics(
            prompt_tokens_per_second=args.prompt_tps,
            generation_tokens_per_second=args.generation_tps,
            prompt_tokens=args.prompt_tokens,
            generated_tokens=args.generated_tokens,
            repetitions=args.repetitions,
            aggregation="single" if args.repetitions == 1 else "median",
        ),
        source="manual",
        notes=args.notes,
    )
    output_file = _write_result(result, Path(args.output_dir))
    print(f"Created manual result: {output_file}")
    return 0


def submit_command(args: argparse.Namespace) -> int:
    result_path = Path(args.result_file)
    try:
        result = BenchmarkResult.model_validate_json(result_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"Could not read or validate result: {exc}", file=sys.stderr)
        return 1

    endpoint = args.server.rstrip("/") + "/results"
    try:
        response = requests.post(endpoint, json=result.model_dump(mode="json"), timeout=20)
        response.raise_for_status()
    except requests.RequestException as exc:
        print(f"Submission failed: {exc}", file=sys.stderr)
        return 1
    print(f"Submitted result {result.result_id} to {endpoint}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="llm-sift")
    subparsers = parser.add_subparsers(dest="command", required=True)

    setup_parser = subparsers.add_parser("setup-llama", help="Download an official llama.cpp build")
    setup_parser.add_argument(
        "--backend",
        choices=["vulkan", "cpu", "cuda12", "cuda13", "hip", "metal"],
        default="vulkan",
    )
    setup_parser.add_argument("--force", action="store_true")
    setup_parser.set_defaults(handler=setup_command)

    doctor_parser = subparsers.add_parser("doctor", help="Check hardware and llama-bench")
    doctor_parser.add_argument("--llama-bench")
    doctor_parser.set_defaults(handler=doctor_command)

    ladder_parser = subparsers.add_parser("show-ladder", help="Show exact standardized model files")
    ladder_parser.add_argument("--ladder", default=str(DEFAULT_LADDER_FILE))
    ladder_parser.add_argument("--start-at")
    ladder_parser.add_argument("--max-model")
    ladder_parser.set_defaults(handler=show_ladder_command)

    suite_parser = subparsers.add_parser(
        "benchmark-suite",
        help="Download and benchmark the exact model ladder one file at a time",
    )
    suite_parser.add_argument("--ladder", default=str(DEFAULT_LADDER_FILE))
    suite_parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    suite_parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    suite_parser.add_argument("--llama-bench")
    suite_parser.add_argument("--threads", type=int)
    suite_parser.add_argument("--repetitions", type=int, default=3)
    suite_parser.add_argument("--fit-target-mib", type=int, default=1024)
    suite_parser.add_argument("--start-at")
    suite_parser.add_argument("--max-model")
    suite_parser.add_argument("--keep-models", action="store_true")
    suite_parser.add_argument("--yes", action="store_true", help="Skip the confirmation prompt")
    suite_parser.set_defaults(handler=benchmark_suite_command)

    benchmark_parser = subparsers.add_parser(
        "benchmark", help="Benchmark one manually supplied GGUF (not the standard ladder)"
    )
    benchmark_parser.add_argument("--model-file")
    benchmark_parser.add_argument("--model")
    benchmark_parser.add_argument("--quant")
    benchmark_parser.add_argument("--llama-bench")
    benchmark_parser.add_argument("--threads", type=int)
    benchmark_parser.add_argument("--gpu-layers", default="auto")
    benchmark_parser.add_argument("--fit-target-mib", type=int, default=1024)
    benchmark_parser.add_argument("--repetitions", type=int, default=3)
    benchmark_parser.add_argument("--skip-hash", action="store_true")
    benchmark_parser.add_argument("--notes")
    benchmark_parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    benchmark_parser.set_defaults(handler=benchmark_command)

    run_parser = subparsers.add_parser("run", help="Create a manual benchmark result")
    run_parser.add_argument("--model", required=True)
    run_parser.add_argument("--model-file", required=True)
    run_parser.add_argument("--quant")
    run_parser.add_argument("--backend", default="llama.cpp")
    run_parser.add_argument("--backend-version", default="unknown")
    run_parser.add_argument("--context", type=int, default=4096)
    run_parser.add_argument("--gpu-layers", type=int)
    run_parser.add_argument("--threads", type=int)
    run_parser.add_argument("--prompt-tps", type=float, required=True)
    run_parser.add_argument("--generation-tps", type=float, required=True)
    run_parser.add_argument("--prompt-tokens", type=int, default=2048)
    run_parser.add_argument("--generated-tokens", type=int, default=128)
    run_parser.add_argument("--repetitions", type=int, default=1)
    run_parser.add_argument("--notes")
    run_parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    run_parser.set_defaults(handler=run_command)

    submit_parser = subparsers.add_parser("submit", help="Submit one result to an API")
    submit_parser.add_argument("result_file")
    submit_parser.add_argument("--server", default="http://127.0.0.1:8000")
    submit_parser.set_defaults(handler=submit_command)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    raise SystemExit(args.handler(args))


if __name__ == "__main__":
    main()
