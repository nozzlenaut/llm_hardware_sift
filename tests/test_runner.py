from app.runner import classify_failure


def test_oom_is_a_model_load_failure() -> None:
    stage, reason = classify_failure("VK_ERROR_OUT_OF_DEVICE_MEMORY")
    assert stage == "model_load"
    assert reason == "out_of_memory"


def test_disk_error_is_classified_before_generic_download_error() -> None:
    stage, reason = classify_failure("Not enough free disk space", stage_hint="download")
    assert stage == "download"
    assert reason == "insufficient_disk_space"


def test_generic_benchmark_error_remains_generic() -> None:
    stage, reason = classify_failure("unexpected llama-bench exit")
    assert stage == "benchmark"
    assert reason == "benchmark_error"
