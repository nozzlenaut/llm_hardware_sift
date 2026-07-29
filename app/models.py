from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, field_validator

from .version import VERSION


class HardwareInfo(BaseModel):
    cpu: str
    gpu: list[str] = Field(default_factory=list)
    ram_gb: float = Field(gt=0)
    os: str
    architecture: str
    device_model: str | None = None
    device_identifier: str | None = None
    chipset: str | None = None
    installed_ram_gb: float | None = Field(default=None, gt=0)
    usable_ram_gb: float | None = Field(default=None, gt=0)
    memory_type: str | None = None


class BenchmarkCase(BaseModel):
    test_type: Literal["prompt_processing", "text_generation"]
    tokens: int = Field(gt=0)
    context_depth: int = Field(default=0, ge=0)
    average_tokens_per_second: float = Field(gt=0)
    median_tokens_per_second: float = Field(gt=0)
    standard_deviation_tokens_per_second: float = Field(ge=0)
    samples_tokens_per_second: list[float] = Field(min_length=1)


class BenchmarkMetrics(BaseModel):
    prompt_tokens_per_second: float = Field(gt=0)
    generation_tokens_per_second: float = Field(gt=0)
    time_to_first_token_ms: float | None = Field(default=None, ge=0)
    prompt_tokens: int = Field(default=0, ge=0)
    generated_tokens: int = Field(default=0, ge=0)
    repetitions: int = Field(default=3, ge=1)
    aggregation: Literal["median", "mean", "single"] = "median"
    tests: list[BenchmarkCase] = Field(default_factory=list)


class RuntimeInfo(BaseModel):
    backend: str = "llama.cpp"
    backend_version: str = "unknown"
    runner_version: str = VERSION
    context_length: int = Field(default=4096, ge=128)
    gpu_layers: int | None = None
    gpu_layer_policy: str | None = None
    fit_target_mib: int | None = Field(default=None, ge=0)
    threads: int | None = Field(default=None, ge=1)
    batch_size: int | None = Field(default=None, ge=1)
    ubatch_size: int | None = Field(default=None, ge=1)
    devices: str | None = None
    build_commit: str | None = None
    build_number: int | None = None
    command: list[str] = Field(default_factory=list)


class ModelInfo(BaseModel):
    name: str
    file_name: str
    file_sha256: str | None = None
    quantization: str | None = None
    parameters_billion: float | None = Field(default=None, gt=0)
    file_size_bytes: int | None = Field(default=None, gt=0)
    ladder_model_id: str | None = None
    source_repository: str | None = None
    source_revision: str | None = None
    source_page: str | None = None
    license: str | None = None

    @field_validator("file_sha256")
    @classmethod
    def validate_sha256(cls, value: str | None) -> str | None:
        if value is None:
            return value
        normalized = value.lower().strip()
        if len(normalized) != 64 or any(c not in "0123456789abcdef" for c in normalized):
            raise ValueError("file_sha256 must be a 64-character hexadecimal SHA-256 hash")
        return normalized


class BenchmarkResult(BaseModel):
    schema_version: Literal["1.2"] = "1.2"
    result_id: UUID = Field(default_factory=uuid4)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    profile_id: str = "standard-v1"
    source: Literal["standardized", "manual"] = "manual"
    hardware: HardwareInfo
    model: ModelInfo
    runtime: RuntimeInfo
    metrics: BenchmarkMetrics
    notes: str | None = Field(default=None, max_length=1000)


class BenchmarkFailure(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    failure_id: UUID = Field(default_factory=uuid4)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    profile_id: str = "standard-v1"
    ladder_id: str
    hardware: HardwareInfo
    model: ModelInfo
    backend: str | None = None
    stage: Literal["download", "verification", "model_load", "benchmark"]
    reason: Literal[
        "out_of_memory",
        "insufficient_disk_space",
        "download_error",
        "hash_mismatch",
        "unsupported_backend",
        "benchmark_error",
        "cancelled",
    ]
    error_summary: str = Field(max_length=2000)


class SuiteAttempt(BaseModel):
    model_id: str
    display_name: str
    status: Literal["completed", "failed", "skipped"]
    record_file: str | None = None
    reason: str | None = None


class SuiteRun(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    suite_id: UUID = Field(default_factory=uuid4)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    runner_version: str = VERSION
    ladder_id: str
    ladder_version: str
    hardware: HardwareInfo
    keep_models: bool
    selected_model_ids: list[str] = Field(default_factory=list)
    attempts: list[SuiteAttempt] = Field(default_factory=list)
    stop_reason: str | None = None
