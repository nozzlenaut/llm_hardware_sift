from app.models import (
    BenchmarkMetrics,
    BenchmarkResult,
    HardwareInfo,
    ModelInfo,
    RuntimeInfo,
)


def valid_result() -> BenchmarkResult:
    return BenchmarkResult(
        hardware=HardwareInfo(
            cpu="Example CPU",
            gpu=["Example GPU"],
            ram_gb=32,
            os="Windows 11",
            architecture="AMD64",
        ),
        model=ModelInfo(
            name="Example 8B",
            file_name="example-Q4_K_M.gguf",
            quantization="Q4_K_M",
        ),
        runtime=RuntimeInfo(),
        metrics=BenchmarkMetrics(
            prompt_tokens_per_second=100,
            generation_tokens_per_second=20,
        ),
    )


def test_result_round_trip() -> None:
    result = valid_result()
    restored = BenchmarkResult.model_validate_json(result.model_dump_json())
    assert restored.result_id == result.result_id
    assert restored.metrics.generation_tokens_per_second == 20


def test_schema_version_is_locked() -> None:
    payload = valid_result().model_dump()
    payload["schema_version"] = "2.0"

    try:
        BenchmarkResult.model_validate(payload)
    except ValueError:
        pass
    else:
        raise AssertionError("Unsupported schema version should be rejected")
