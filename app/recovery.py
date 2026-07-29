from __future__ import annotations

import json
from pathlib import Path

from .model_ladder import ModelLadder

RESUMABLE_STOP_REASONS = {None, "cancelled", "stopped_after_current"}


def find_resume_model_id(
    ladder: ModelLadder,
    suite_file: Path,
    model_dir: Path,
) -> str | None:
    """Choose the tier an interrupted or deliberately stopped run should resume at."""

    try:
        payload = json.loads(suite_file.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    if not isinstance(payload, dict):
        return None
    if payload.get("stop_reason") not in RESUMABLE_STOP_REASONS:
        return None

    models = ladder.ordered_models()
    by_id = {model.model_id: model for model in models}
    attempts = payload.get("attempts")
    if not isinstance(attempts, list):
        attempts = []
    selected_ids = payload.get("selected_model_ids")
    if isinstance(selected_ids, list):
        selected = [
            by_id[str(model_id)]
            for model_id in selected_ids
            if str(model_id) in by_id
        ]
    else:
        # Older checkpoints did not record their selected range. Keep their
        # recovery behavior on the standard tiers so a completed 32B run does
        # not unexpectedly opt into a very large extension download.
        selected = ladder.default_models()
    selected_ids_set = {model.model_id for model in selected}

    candidate = None
    if attempts:
        last = attempts[-1] if isinstance(attempts[-1], dict) else {}
        last_model = by_id.get(str(last.get("model_id") or ""))
        if last_model:
            if last.get("status") == "completed":
                candidate = next(
                    (
                        model
                        for model in selected
                        if model.order > last_model.order
                    ),
                    None,
                )
            elif last_model.model_id in selected_ids_set:
                candidate = last_model

    partial_models = [
        model for model in models if (model_dir / f"{model.file_name}.part").is_file()
    ]
    if partial_models:
        partial = min(partial_models, key=lambda model: model.order)
        if candidate is None or partial.order >= candidate.order:
            candidate = partial

    if candidate is None and not attempts:
        return None
    return candidate.model_id if candidate else None
