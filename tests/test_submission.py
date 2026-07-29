from __future__ import annotations

import json
from pathlib import Path

from app.submission import (
    create_submission_folder,
    github_submission_url,
    privacy_warnings,
    validate_normalized_record,
)


def normalized_result() -> dict[str, object]:
    return {
        "schema_version": "1.2",
        "result_id": "00000000-0000-0000-0000-000000000001",
        "hardware": {"cpu": "AMD Ryzen Z1 Extreme", "gpu": ["AMD Radeon Graphics"]},
        "runtime": {"command": ["llama-bench.exe", "-m", "<MODEL_FILE>/model.gguf"]},
    }


def test_normalized_result_has_no_privacy_warning() -> None:
    assert privacy_warnings(normalized_result()) == []


def test_windows_user_path_is_flagged() -> None:
    payload = normalized_result()
    payload["runtime"] = {"command": [r"C:\Users\Dalton\models\model.gguf"]}
    assert "personal local path" in privacy_warnings(payload)[0]


def test_private_field_is_flagged() -> None:
    payload = normalized_result()
    payload["hostname"] = "DESKTOP-EXAMPLE"
    assert "private field" in privacy_warnings(payload)[0]


def test_submission_folder_copies_only_valid_records(tmp_path: Path) -> None:
    record = tmp_path / "result.json"
    record.write_text(json.dumps(normalized_result()), encoding="utf-8")

    destination = create_submission_folder([record], tmp_path / "submissions")

    copied, warnings = validate_normalized_record(destination / "result.json")
    assert copied["schema_version"] == "1.2"
    assert warnings == []
    assert (destination / "README.txt").is_file()


def test_github_submission_url_uses_repo_issue_template() -> None:
    url = github_submission_url("ASUS ROG Ally")
    assert "nozzlenaut/llm_hardware_sift/issues/new" in url
    assert "result-submission.yml" in url
