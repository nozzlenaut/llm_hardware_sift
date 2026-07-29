from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from pydantic import ValidationError

from .model_ladder import LadderModel, ModelLadder, load_ladder
from .models import BenchmarkFailure, BenchmarkResult
from .submission import privacy_warnings

README_TABLE_START = "<!-- BEGIN GENERATED RESULTS TABLE -->"
README_TABLE_END = "<!-- END GENERATED RESULTS TABLE -->"
DEFAULT_PROFILE_FILE = Path("benchmark_profiles/standard-v1.json")
DEFAULT_LADDER_FILE = Path("model_ladders/qwen3-dense-q4km-v1.json")
DEFAULT_BASELINE_FILE = Path("data/validation-baseline-v0.4.4.json")
DEFAULT_RESULT_DIR = Path("data/results")
DEFAULT_FAILURE_DIR = Path("data/failures")


class DatasetError(ValueError):
    """Raised when a submitted record is unsafe or not comparable."""


@dataclass(frozen=True)
class Observation:
    machine_key: str
    machine_label: str
    machine_order: int
    model_id: str
    result_id: str
    generation_tps: float | None = None
    status: str | None = None


@dataclass
class MachineSummary:
    key: str
    label: str
    order: int
    observations: dict[str, list[Observation]] = field(
        default_factory=lambda: defaultdict(list)
    )


def repository_root(start: Path | None = None) -> Path:
    candidate = (start or Path(__file__).resolve()).resolve()
    if candidate.is_file():
        candidate = candidate.parent
    for directory in (candidate, *candidate.parents):
        if (directory / "pyproject.toml").is_file() and (
            directory / "model_ladders"
        ).is_dir():
            return directory
    raise DatasetError("Could not locate the LLM Hardware Sift repository root")


def _load_json_object(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetError(f"{path.name} is not readable JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise DatasetError(f"{path.name} must contain one JSON object")
    return payload


def _normalized(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value or "").lower()).strip()


def _backend_name(value: str) -> str:
    backend = value.rsplit("/", 1)[-1].strip()
    aliases = {
        "cuda12": "CUDA",
        "cuda": "CUDA",
        "vulkan": "Vulkan",
        "metal": "Metal",
        "cpu": "CPU",
    }
    return aliases.get(backend.lower(), backend or "Unknown")


def _ram_bucket(hardware: dict[str, Any]) -> str:
    value = (
        hardware.get("usable_ram_gb")
        or hardware.get("ram_gb")
        or hardware.get("installed_ram_gb")
    )
    try:
        amount = float(value)
    except (TypeError, ValueError):
        return "unknown"
    # Hardware tools often report 15.7 or 15.9 GiB for a nominal 16 GB system.
    common_sizes = (4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 512)
    closest = min(common_sizes, key=lambda candidate: abs(candidate - amount))
    if abs(closest - amount) <= max(0.5, closest * 0.08):
        return str(closest)
    return f"{amount:.1f}"


def machine_key(hardware: dict[str, Any], backend: str, profile_id: str) -> str:
    """Return a stable hardware grouping key.

    Device identifiers are preferred because generic integrated GPU names do
    not distinguish handhelds and mini PCs. CPU, GPU, installed-memory bucket,
    backend, and profile remain part of the key so materially different
    usable-memory bucket, backend, and profile remain part of the key so
    materially different configurations are never silently merged.
    """

    device = (
        hardware.get("device_identifier")
        or hardware.get("device_model")
        or hardware.get("chipset")
        or hardware.get("cpu")
    )
    gpu = "|".join(sorted(_normalized(item) for item in hardware.get("gpu") or []))
    parts = (
        _normalized(device),
        _normalized(hardware.get("cpu")),
        gpu,
        _ram_bucket(hardware),
        _normalized(_backend_name(backend)),
        _normalized(profile_id),
    )
    return "::".join(parts)


def machine_label(hardware: dict[str, Any], backend: str) -> str:
    device = str(
        hardware.get("device_model")
        or hardware.get("device_identifier")
        or hardware.get("chipset")
        or hardware.get("cpu")
        or "Unknown machine"
    ).strip()
    cpu = str(hardware.get("cpu") or "").strip()
    combined = f"{device} {cpu}".lower()
    if "rog ally" in combined and "z1 extreme" in combined:
        device = "ROG Ally Z1 Extreme"
    elif device.lower() in {"unknown", "unknown machine"} and cpu:
        device = cpu
    return f"{device} ({_backend_name(backend)})"


def _profile(root: Path) -> dict[str, Any]:
    return _load_json_object(root / DEFAULT_PROFILE_FILE)


def _model_by_id(ladder: ModelLadder, model_id: str | None) -> LadderModel:
    for model in ladder.ordered_models():
        if model.model_id == model_id:
            return model
    raise DatasetError(f"Unknown ladder model id: {model_id or '<missing>'}")


def _validate_model(model_payload: dict[str, Any], model: LadderModel) -> None:
    checks = {
        "file_sha256": model.sha256,
        "quantization": model.quantization,
        "file_size_bytes": model.size_bytes,
    }
    for field_name, expected in checks.items():
        actual = model_payload.get(field_name)
        if actual != expected:
            raise DatasetError(
                f"{model.model_id} has {field_name}={actual!r}; expected {expected!r}"
            )


def validate_comparable_result(
    payload: dict[str, Any],
    *,
    ladder: ModelLadder,
    profile: dict[str, Any],
) -> BenchmarkResult:
    warnings = privacy_warnings(payload)
    if warnings:
        raise DatasetError("Privacy review failed: " + " ".join(warnings))
    try:
        result = BenchmarkResult.model_validate(payload)
    except ValidationError as exc:
        raise DatasetError(f"Invalid result record: {exc}") from exc

    if result.source != "standardized":
        raise DatasetError("Only standardized results can enter the comparison table")
    if result.profile_id != profile.get("profile_id"):
        raise DatasetError(
            f"Unsupported profile {result.profile_id!r}; "
            f"expected {profile.get('profile_id')!r}"
        )
    model = _model_by_id(ladder, result.model.ladder_model_id)
    _validate_model(result.model.model_dump(mode="json"), model)

    expected = {
        "context_length": profile.get("context_length"),
        "batch_size": profile.get("batch_size"),
        "ubatch_size": profile.get("ubatch_size"),
        "fit_target_mib": profile.get("fit_target_mib"),
        "gpu_layer_policy": "auto-fit",
    }
    runtime_payload = result.runtime.model_dump(mode="json")
    for field_name, expected_value in expected.items():
        if runtime_payload.get(field_name) != expected_value:
            raise DatasetError(
                f"{model.model_id} has runtime {field_name}="
                f"{runtime_payload.get(field_name)!r}; expected {expected_value!r}"
            )
    metric_checks = {
        "prompt_tokens": profile.get("summary_prompt_tokens"),
        "generated_tokens": profile.get("summary_generation_tokens"),
        "repetitions": profile.get("repetitions"),
        "aggregation": profile.get("aggregation"),
    }
    metrics_payload = result.metrics.model_dump(mode="json")
    for field_name, expected_value in metric_checks.items():
        if metrics_payload.get(field_name) != expected_value:
            raise DatasetError(
                f"{model.model_id} has metric {field_name}="
                f"{metrics_payload.get(field_name)!r}; expected {expected_value!r}"
            )
    expected_cases = {
        ("prompt_processing", int(tokens))
        for tokens in profile.get("prompt_processing_tokens") or []
    } | {
        ("text_generation", int(tokens))
        for tokens in profile.get("text_generation_tokens") or []
    }
    actual_cases = {
        (case.test_type, case.tokens): case for case in result.metrics.tests
    }
    missing_cases = sorted(expected_cases - set(actual_cases))
    if missing_cases:
        raise DatasetError(
            f"{model.model_id} is missing standardized benchmark cases: "
            + ", ".join(f"{kind}:{tokens}" for kind, tokens in missing_cases)
        )
    prompt_case = actual_cases[
        ("prompt_processing", int(profile["summary_prompt_tokens"]))
    ]
    generation_case = actual_cases[
        ("text_generation", int(profile["summary_generation_tokens"]))
    ]
    if not math.isclose(
        result.metrics.prompt_tokens_per_second,
        prompt_case.median_tokens_per_second,
        rel_tol=1e-9,
    ):
        raise DatasetError("Headline prompt result does not match its median test case")
    if not math.isclose(
        result.metrics.generation_tokens_per_second,
        generation_case.median_tokens_per_second,
        rel_tol=1e-9,
    ):
        raise DatasetError(
            "Headline generation result does not match its median test case"
        )
    if not result.runtime.backend.lower().startswith("llama.cpp/"):
        raise DatasetError("Comparable results must identify their llama.cpp backend")
    return result


def validate_failure(
    payload: dict[str, Any],
    *,
    ladder: ModelLadder,
    profile: dict[str, Any],
) -> BenchmarkFailure:
    warnings = privacy_warnings(payload)
    if warnings:
        raise DatasetError("Privacy review failed: " + " ".join(warnings))
    try:
        failure = BenchmarkFailure.model_validate(payload)
    except ValidationError as exc:
        raise DatasetError(f"Invalid failure record: {exc}") from exc
    if failure.profile_id != profile.get("profile_id"):
        raise DatasetError(
            f"Unsupported profile {failure.profile_id!r}; "
            f"expected {profile.get('profile_id')!r}"
        )
    if failure.ladder_id != ladder.ladder_id:
        raise DatasetError(
            f"Unsupported ladder {failure.ladder_id!r}; expected {ladder.ladder_id!r}"
        )
    model = _model_by_id(ladder, failure.model.ladder_model_id)
    _validate_model(failure.model.model_dump(mode="json"), model)
    return failure


def _copy_idempotently(source: Path, destination: Path) -> bool:
    source_payload = json.loads(source.read_text(encoding="utf-8"))
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if json.loads(destination.read_text(encoding="utf-8")) == source_payload:
            return False
        raise DatasetError(
            f"{destination.name} already exists with different contents"
        )
    destination.write_text(
        json.dumps(source_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return True


def import_records(paths: Iterable[Path], root: Path) -> list[Path]:
    ladder = load_ladder(root / DEFAULT_LADDER_FILE)
    profile = _profile(root)
    imported: list[Path] = []
    for source in paths:
        path = Path(source).resolve()
        payload = _load_json_object(path)
        if "result_id" in payload:
            result = validate_comparable_result(
                payload,
                ladder=ladder,
                profile=profile,
            )
            destination = root / DEFAULT_RESULT_DIR / f"{result.result_id}.json"
        elif "failure_id" in payload:
            failure = validate_failure(payload, ladder=ladder, profile=profile)
            destination = root / DEFAULT_FAILURE_DIR / f"{failure.failure_id}.json"
        else:
            raise DatasetError(
                f"{path.name} is not a normalized result or failure record"
            )
        if _copy_idempotently(path, destination):
            imported.append(destination)
    return imported


def _baseline_observations(root: Path) -> list[Observation]:
    payload = _load_json_object(root / DEFAULT_BASELINE_FILE)
    observations: list[Observation] = []
    for machine_order, machine in enumerate(payload.get("machines") or []):
        hardware = machine.get("hardware") or {}
        backend = str(machine.get("backend") or "unknown")
        profile_id = str(machine.get("profile_id") or "standard-v1")
        key = machine_key(hardware, backend, profile_id)
        label = str(machine.get("display_name") or machine_label(hardware, backend))
        run_id = str(machine.get("run_id") or f"baseline-{machine_order}")
        for model_id, value in (machine.get("results") or {}).items():
            if isinstance(value, (int, float)):
                generation_tps = float(value)
                status = None
            elif isinstance(value, dict):
                raw_tps = value.get("generation_tps")
                generation_tps = (
                    float(raw_tps) if isinstance(raw_tps, (int, float)) else None
                )
                status = str(value.get("status")) if value.get("status") else None
            else:
                generation_tps = None
                status = str(value)
            observations.append(
                Observation(
                    machine_key=key,
                    machine_label=label,
                    machine_order=machine_order,
                    model_id=str(model_id),
                    result_id=f"{run_id}:{model_id}",
                    generation_tps=generation_tps,
                    status=status,
                )
            )
    return observations


def _submitted_observations(root: Path) -> list[Observation]:
    observations: list[Observation] = []
    ladder = load_ladder(root / DEFAULT_LADDER_FILE)
    profile = _profile(root)
    for path in sorted((root / DEFAULT_RESULT_DIR).glob("*.json")):
        payload = _load_json_object(path)
        result = validate_comparable_result(payload, ladder=ladder, profile=profile)
        hardware = result.hardware.model_dump(mode="json")
        backend = result.runtime.backend
        observations.append(
            Observation(
                machine_key=machine_key(hardware, backend, result.profile_id),
                machine_label=machine_label(hardware, backend),
                machine_order=10_000,
                model_id=str(result.model.ladder_model_id),
                result_id=str(result.result_id),
                generation_tps=result.metrics.generation_tokens_per_second,
            )
        )
    for path in sorted((root / DEFAULT_FAILURE_DIR).glob("*.json")):
        payload = _load_json_object(path)
        failure = validate_failure(payload, ladder=ladder, profile=profile)
        if not failure.backend:
            continue
        hardware = failure.hardware.model_dump(mode="json")
        backend = failure.backend
        if "/" not in backend:
            backend = f"llama.cpp/{backend}"
        observations.append(
            Observation(
                machine_key=machine_key(hardware, backend, failure.profile_id),
                machine_label=machine_label(hardware, backend),
                machine_order=10_000,
                model_id=str(failure.model.ladder_model_id),
                result_id=str(failure.failure_id),
                status=failure.reason,
            )
        )
    return observations


def load_observations(root: Path) -> list[Observation]:
    return _baseline_observations(root) + _submitted_observations(root)


def summarize_machines(observations: Iterable[Observation]) -> list[MachineSummary]:
    machines: OrderedDict[str, MachineSummary] = OrderedDict()
    for observation in observations:
        summary = machines.get(observation.machine_key)
        if summary is None:
            summary = MachineSummary(
                key=observation.machine_key,
                label=observation.machine_label,
                order=observation.machine_order,
            )
            machines[observation.machine_key] = summary
        elif observation.machine_order < summary.order:
            summary.order = observation.machine_order
            summary.label = observation.machine_label
        summary.observations[observation.model_id].append(observation)
    return sorted(machines.values(), key=lambda item: (item.order, item.label.lower()))


def _friendly_status(value: str | None) -> str:
    labels = {
        "out_of_memory": "Out of device memory",
        "benchmark_error": "Standard benchmark failed",
        "system_reboot": "System reboot during benchmark",
        "not_reached": "Not reached",
        "unsupported_backend": "Unsupported backend",
    }
    return labels.get(str(value), str(value or "—").replace("_", " ").capitalize())


def _cell(observations: list[Observation]) -> str:
    values = [
        item.generation_tps
        for item in observations
        if item.generation_tps is not None
    ]
    if values:
        value = statistics.median(values)
        suffix = f" · n={len(values)}" if len(values) > 1 else ""
        return f"{value:.2f} tok/s{suffix}"
    statuses = [item.status for item in observations if item.status]
    suffix = f" · n={len(statuses)}" if len(statuses) > 1 else ""
    return _friendly_status(statuses[-1] if statuses else None) + suffix


def generated_table(root: Path) -> str:
    ladder = load_ladder(root / DEFAULT_LADDER_FILE)
    machines = summarize_machines(load_observations(root))
    observed_models = {
        model_id
        for machine in machines
        for model_id in machine.observations
    }
    models = [
        model
        for model in ladder.ordered_models()
        if model.model_id in observed_models
    ]
    header = "| Model | " + " | ".join(machine.label for machine in machines) + " |"
    divider = "|---|" + "|".join("---:" for _ in machines) + "|"
    rows = [header, divider]
    for model in models:
        label = f"{model.parameters_billion:g}B"
        cells = [
            _cell(machine.observations.get(model.model_id, []))
            for machine in machines
        ]
        rows.append("| " + " | ".join([label, *cells]) + " |")
    return "\n".join(rows)


def rebuild_readme(root: Path) -> Path:
    readme = root / "README.md"
    content = readme.read_text(encoding="utf-8")
    if README_TABLE_START not in content or README_TABLE_END not in content:
        raise DatasetError("README generated-table markers are missing")
    before, remainder = content.split(README_TABLE_START, 1)
    _, after = remainder.split(README_TABLE_END, 1)
    generated = generated_table(root)
    updated = (
        before
        + README_TABLE_START
        + "\n"
        + generated
        + "\n"
        + README_TABLE_END
        + after
    )
    readme.write_text(updated, encoding="utf-8")
    return readme


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Import reviewed benchmark JSON and rebuild the comparison table"
    )
    parser.add_argument("paths", nargs="*", type=Path, help="Reviewed JSON files")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Repository root (normally detected automatically)",
    )
    parser.add_argument(
        "--rebuild-only",
        action="store_true",
        help="Only regenerate README from the existing dataset",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = repository_root(args.repo_root)
    if not args.rebuild_only and not args.paths:
        raise SystemExit("Provide at least one reviewed JSON file or --rebuild-only")
    imported = [] if args.rebuild_only else import_records(args.paths, root)
    rebuild_readme(root)
    print(f"Imported {len(imported)} new record(s); rebuilt README comparison table.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
