from __future__ import annotations

import json
from pathlib import Path

from .models import BenchmarkResult


DEFAULT_DATA_FILE = Path("data/results.jsonl")


def append_result(result: BenchmarkResult, data_file: Path = DEFAULT_DATA_FILE) -> None:
    data_file.parent.mkdir(parents=True, exist_ok=True)
    with data_file.open("a", encoding="utf-8") as handle:
        handle.write(result.model_dump_json() + "\n")


def load_results(data_file: Path = DEFAULT_DATA_FILE) -> list[BenchmarkResult]:
    if not data_file.exists():
        return []

    results: list[BenchmarkResult] = []
    with data_file.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                results.append(BenchmarkResult.model_validate_json(line))
            except (ValueError, json.JSONDecodeError) as exc:
                raise ValueError(f"Invalid stored result on line {line_number}: {exc}") from exc
    return results
