from __future__ import annotations

import json
import re
import shutil
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

PUBLIC_REPOSITORY = "nozzlenaut/llm_hardware_sift"
ISSUE_TEMPLATE = "result-submission.yml"
PRIVATE_KEYS = {
    "computer_name",
    "email",
    "host",
    "hostname",
    "ip",
    "ip_address",
    "mac",
    "mac_address",
    "serial",
    "serial_number",
    "user",
    "username",
}
PRIVATE_PATH_PATTERNS = (
    re.compile(r"^[A-Za-z]:[\\/](?:Users|Documents and Settings)[\\/]", re.IGNORECASE),
    re.compile(r"^/(?:home|Users)/[^/]+/"),
)


def _walk(value: Any, location: str = "$") -> Iterable[tuple[str, str, Any]]:
    if isinstance(value, dict):
        for key, child in value.items():
            child_location = f"{location}.{key}"
            yield child_location, str(key), child
            yield from _walk(child, child_location)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            child_location = f"{location}[{index}]"
            yield child_location, str(index), child
            yield from _walk(child, child_location)


def privacy_warnings(payload: dict[str, Any]) -> list[str]:
    warnings: list[str] = []
    for location, key, value in _walk(payload):
        if key.lower() in PRIVATE_KEYS and value not in (None, "", [], {}):
            warnings.append(f"{location} uses the private field '{key}'.")
        if isinstance(value, str) and any(
            pattern.search(value) for pattern in PRIVATE_PATH_PATTERNS
        ):
            warnings.append(f"{location} appears to contain a personal local path.")
    return warnings


def validate_normalized_record(path: Path) -> tuple[dict[str, Any], list[str]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"{path.name} is not a JSON object")
    schema_version = payload.get("schema_version")
    if schema_version not in {"1.0", "1.2"}:
        raise ValueError(f"{path.name} has an unsupported schema version")
    if "result_id" not in payload and "failure_id" not in payload:
        raise ValueError(f"{path.name} is not a normalized result or failure record")
    return payload, privacy_warnings(payload)


def suite_record_paths(suite_file: Path) -> list[Path]:
    payload = json.loads(suite_file.read_text(encoding="utf-8"))
    paths: list[Path] = []
    for attempt in payload.get("attempts") or []:
        raw_path = attempt.get("record_file")
        if not raw_path:
            continue
        candidate = Path(raw_path)
        if not candidate.is_absolute():
            candidate = (Path.cwd() / candidate).resolve()
        if candidate.is_file():
            paths.append(candidate)
    return paths


def create_submission_folder(
    record_paths: Iterable[Path],
    destination_root: Path,
) -> Path:
    timestamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    destination = destination_root / f"submission-{timestamp}"
    suffix = 1
    while destination.exists():
        destination = destination_root / f"submission-{timestamp}-{suffix}"
        suffix += 1
    destination.mkdir(parents=True, exist_ok=False)

    copied = 0
    for record_path in record_paths:
        validate_normalized_record(record_path)
        shutil.copy2(record_path, destination / record_path.name)
        copied += 1
    if not copied:
        destination.rmdir()
        raise ValueError("No normalized result or failure files were selected")

    instructions = (
        "LLM Hardware Sift submission files\n\n"
        "1. Review the JSON files in this folder.\n"
        "2. Open the GitHub result-submission form from the app.\n"
        "3. Drag only these JSON files into the form.\n"
        "4. Confirm the privacy checkboxes, then submit.\n\n"
        "Do not attach anything from results/raw. Nothing was uploaded automatically.\n"
    )
    (destination / "README.txt").write_text(instructions, encoding="utf-8")
    return destination


def github_submission_url(device_summary: str = "") -> str:
    title_suffix = device_summary.strip()[:80]
    query = urlencode(
        {
            "template": ISSUE_TEMPLATE,
            "title": f"Result submission: {title_suffix}",
        }
    )
    return f"https://github.com/{PUBLIC_REPOSITORY}/issues/new?{query}"
