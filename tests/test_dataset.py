from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import pytest

from app.dataset import (
    DatasetError,
    generated_table,
    import_records,
    machine_key,
    rebuild_readme,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def dataset_root(tmp_path: Path) -> Path:
    for relative in (
        Path("benchmark_profiles/standard-v1.json"),
        Path("model_ladders/qwen3-dense-q4km-v1.json"),
        Path("data/validation-baseline-v0.4.4.json"),
    ):
        destination = tmp_path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(PROJECT_ROOT / relative, destination)
    (tmp_path / "pyproject.toml").write_text("[project]\nname='test'\n", encoding="utf-8")
    (tmp_path / "README.md").write_text(
        "# Test\n\n"
        "<!-- BEGIN GENERATED RESULTS TABLE -->\n"
        "old\n"
        "<!-- END GENERATED RESULTS TABLE -->\n",
        encoding="utf-8",
    )
    return tmp_path


def ally_result() -> dict:
    payload = json.loads(
        (PROJECT_ROOT / "examples/example-result.json").read_text(encoding="utf-8")
    )
    payload["result_id"] = "22222222-2222-4222-8222-222222222222"
    payload["hardware"].update(
        {
            "device_model": "ASUSTeK COMPUTER INC. ROG Ally RC71L_RC71L",
            "device_identifier": "ROG Ally RC71L_RC71L",
            "installed_ram_gb": 16.0,
            "usable_ram_gb": 7.7,
            "memory_type": "shared",
        }
    )
    payload["metrics"]["generation_tokens_per_second"] = 29.9721
    payload["metrics"]["tests"] = [
        {
            "test_type": "prompt_processing",
            "tokens": 128,
            "context_depth": 0,
            "average_tokens_per_second": 520.0,
            "median_tokens_per_second": 520.0,
            "standard_deviation_tokens_per_second": 1.0,
            "samples_tokens_per_second": [519.0, 520.0, 521.0],
        },
        {
            "test_type": "prompt_processing",
            "tokens": 2048,
            "context_depth": 0,
            "average_tokens_per_second": 500.0,
            "median_tokens_per_second": 500.0,
            "standard_deviation_tokens_per_second": 1.0,
            "samples_tokens_per_second": [499.0, 500.0, 501.0],
        },
        {
            "test_type": "text_generation",
            "tokens": 128,
            "context_depth": 0,
            "average_tokens_per_second": 29.9721,
            "median_tokens_per_second": 29.9721,
            "standard_deviation_tokens_per_second": 0.1,
            "samples_tokens_per_second": [29.9, 29.9721, 30.0],
        },
        {
            "test_type": "text_generation",
            "tokens": 512,
            "context_depth": 0,
            "average_tokens_per_second": 29.0,
            "median_tokens_per_second": 29.0,
            "standard_deviation_tokens_per_second": 0.1,
            "samples_tokens_per_second": [28.9, 29.0, 29.1],
        },
    ]
    return payload


def write_payload(path: Path, payload: dict) -> Path:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def test_import_groups_matching_ally_runs_and_uses_median(tmp_path: Path) -> None:
    root = dataset_root(tmp_path)
    source = write_payload(tmp_path / "ally.json", ally_result())

    imported = import_records([source], root)
    rebuild_readme(root)

    assert len(imported) == 1
    assert "30.32 tok/s · n=2" in generated_table(root)
    assert "30.32 tok/s · n=2" in (root / "README.md").read_text(encoding="utf-8")


def test_import_is_idempotent_for_the_exact_same_record(tmp_path: Path) -> None:
    root = dataset_root(tmp_path)
    source = write_payload(tmp_path / "ally.json", ally_result())

    assert len(import_records([source], root)) == 1
    assert import_records([source], root) == []


def test_import_rejects_wrong_model_hash(tmp_path: Path) -> None:
    root = dataset_root(tmp_path)
    payload = ally_result()
    payload["model"]["file_sha256"] = "0" * 64
    source = write_payload(tmp_path / "wrong-hash.json", payload)

    with pytest.raises(DatasetError, match="file_sha256"):
        import_records([source], root)


def test_import_rejects_private_fields(tmp_path: Path) -> None:
    root = dataset_root(tmp_path)
    payload = ally_result()
    payload["username"] = "private-user"
    source = write_payload(tmp_path / "private.json", payload)

    with pytest.raises(DatasetError, match="Privacy review failed"):
        import_records([source], root)


def test_grouping_uses_usable_memory_after_windows_detection_fix() -> None:
    before_fix = ally_result()["hardware"]
    before_fix["ram_gb"] = 7.7
    before_fix["installed_ram_gb"] = 7.7
    after_fix = copy.deepcopy(before_fix)
    after_fix["ram_gb"] = 16.0
    after_fix["installed_ram_gb"] = 16.0

    assert machine_key(
        before_fix,
        "llama.cpp/Vulkan",
        "standard-v1",
    ) == machine_key(
        after_fix,
        "llama.cpp/Vulkan",
        "standard-v1",
    )


def test_failure_records_remain_visible_and_counted(tmp_path: Path) -> None:
    root = dataset_root(tmp_path)
    result = ally_result()
    model = copy.deepcopy(result["model"])
    ladder = json.loads(
        (root / "model_ladders/qwen3-dense-q4km-v1.json").read_text(encoding="utf-8")
    )
    tier = next(item for item in ladder["models"] if item["model_id"] == "qwen3-32b-q4km")
    model.update(
        {
            "name": tier["display_name"],
            "file_name": tier["file_name"],
            "file_sha256": tier["sha256"],
            "quantization": tier["quantization"],
            "parameters_billion": tier["parameters_billion"],
            "file_size_bytes": tier["size_bytes"],
            "ladder_model_id": tier["model_id"],
        }
    )
    failure = {
        "schema_version": "1.0",
        "failure_id": "33333333-3333-4333-8333-333333333333",
        "created_at": "2026-07-29T12:00:00Z",
        "profile_id": "standard-v1",
        "ladder_id": "qwen3-dense-q4km-v1",
        "hardware": result["hardware"],
        "model": model,
        "backend": "vulkan",
        "stage": "model_load",
        "reason": "out_of_memory",
        "error_summary": "Device memory exhausted",
    }
    source = write_payload(tmp_path / "failure.json", failure)

    import_records([source], root)

    assert "Out of device memory · n=2" in generated_table(root)
