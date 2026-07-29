from __future__ import annotations

import json
from pathlib import Path

from app.model_ladder import load_ladder
from app.recovery import find_resume_model_id


def write_suite(path: Path, stop_reason, attempts: list[dict[str, str]]) -> None:
    path.write_text(
        json.dumps({"stop_reason": stop_reason, "attempts": attempts}),
        encoding="utf-8",
    )


def test_cancelled_model_resumes_same_tier(tmp_path: Path) -> None:
    ladder = load_ladder()
    suite = tmp_path / "suite.json"
    write_suite(
        suite,
        "cancelled",
        [
            {
                "model_id": "qwen3-4b-q4km",
                "status": "skipped",
            }
        ],
    )

    assert find_resume_model_id(ladder, suite, tmp_path) == "qwen3-4b-q4km"


def test_stop_after_current_resumes_next_tier(tmp_path: Path) -> None:
    ladder = load_ladder()
    suite = tmp_path / "suite.json"
    write_suite(
        suite,
        "stopped_after_current",
        [
            {
                "model_id": "qwen3-4b-q4km",
                "status": "completed",
            }
        ],
    )

    assert find_resume_model_id(ladder, suite, tmp_path) == "qwen3-8b-q4km"


def test_hard_interruption_uses_partial_download(tmp_path: Path) -> None:
    ladder = load_ladder()
    suite = tmp_path / "suite.json"
    write_suite(
        suite,
        None,
        [
            {
                "model_id": "qwen3-4b-q4km",
                "status": "completed",
            }
        ],
    )
    partial_model = next(
        model for model in ladder.models if model.model_id == "qwen3-14b-q4km"
    )
    (tmp_path / f"{partial_model.file_name}.part").write_text(
        "partial", encoding="utf-8"
    )

    assert find_resume_model_id(ladder, suite, tmp_path) == "qwen3-14b-q4km"


def test_capacity_boundary_is_not_offered_as_interrupted_run(tmp_path: Path) -> None:
    ladder = load_ladder()
    suite = tmp_path / "suite.json"
    write_suite(
        suite,
        "out_of_memory",
        [
            {
                "model_id": "qwen3-32b-q4km",
                "status": "failed",
            }
        ],
    )

    assert find_resume_model_id(ladder, suite, tmp_path) is None
