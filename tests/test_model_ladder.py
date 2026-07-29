from __future__ import annotations

import hashlib
from pathlib import Path

from app.model_ladder import (
    DEFAULT_LADDER_FILE,
    LadderModel,
    ModelDownloadCancelled,
    download_model,
    load_ladder,
    verify_model_file,
)
from app.runner import _filter_ladder_models


class FakeResponse:
    def __init__(self, content: bytes, status_code: int = 200) -> None:
        self.content = content
        self.status_code = status_code

    def raise_for_status(self) -> None:
        return None

    def iter_content(self, chunk_size: int):
        del chunk_size
        yield self.content

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


class FakeSession:
    def __init__(self, content: bytes) -> None:
        self.content = content
        self.calls: list[dict[str, object]] = []

    def get(self, url: str, **kwargs) -> FakeResponse:
        self.calls.append({"url": url, **kwargs})
        return FakeResponse(self.content)


def tiny_model(content: bytes) -> LadderModel:
    return LadderModel(
        model_id="tiny-test",
        order=1,
        display_name="Tiny Test",
        family="Test",
        parameters_billion=0.001,
        quantization="Q4_K_M",
        repository="example/test",
        revision="main",
        file_name="tiny.gguf",
        sha256=hashlib.sha256(content).hexdigest(),
        size_bytes=len(content),
        license="MIT",
    )


def test_default_ladder_is_ordered_and_exact() -> None:
    ladder = load_ladder(DEFAULT_LADDER_FILE)
    models = ladder.ordered_models()
    assert [model.order for model in models] == list(range(1, len(models) + 1))
    assert models[0].parameters_billion < models[-1].parameters_billion
    assert all(len(model.sha256) == 64 for model in models)


def test_homelab_extension_is_exact_and_not_in_default_run() -> None:
    ladder = load_ladder(DEFAULT_LADDER_FILE)
    defaults = ladder.default_models()
    extension = ladder.ordered_models()[-1]

    assert defaults[-1].model_id == "qwen3-32b-q4km"
    assert extension.model_id == "qwen2.5-72b-instruct-q4km-homelab"
    assert extension.optional is True
    assert extension.parameters_billion == 72
    assert extension.size_bytes == 47415715488
    assert (
        extension.sha256
        == "e4c8fad16946be8cf0bbf67eb8f4e18fc7415a5a6d2854b4cda453edb4082545"
    )


def test_cli_default_stops_at_32b_but_extension_can_run_alone() -> None:
    ladder = load_ladder(DEFAULT_LADDER_FILE)
    extension_id = "qwen2.5-72b-instruct-q4km-homelab"

    default_models = _filter_ladder_models(ladder, None, None)
    extension_only = _filter_ladder_models(ladder, extension_id, None)

    assert default_models[-1].model_id == "qwen3-32b-q4km"
    assert [model.model_id for model in extension_only] == [extension_id]


def test_download_model_writes_and_verifies_exact_file(tmp_path: Path) -> None:
    content = b"a very tiny pretend gguf"
    model = tiny_model(content)
    session = FakeSession(content)

    result = download_model(model, tmp_path, session=session, progress=lambda _: None)

    assert result.read_bytes() == content
    assert verify_model_file(result, model)
    assert len(session.calls) == 1


def test_transient_download_progress_can_avoid_scrolling_log(tmp_path: Path) -> None:
    content = b"a very tiny pretend gguf"
    model = tiny_model(content)
    log_messages: list[str] = []
    status_messages: list[str] = []

    download_model(
        model,
        tmp_path,
        session=FakeSession(content),
        progress=log_messages.append,
        progress_status=status_messages.append,
    )

    assert any("100.0%" in message for message in status_messages)
    assert not any("100.0%" in message for message in log_messages)
    assert any("Verified model ready" in message for message in log_messages)


def test_cached_verified_file_skips_download(tmp_path: Path) -> None:
    content = b"cached model"
    model = tiny_model(content)
    destination = tmp_path / model.file_name
    destination.write_bytes(content)
    session = FakeSession(b"should not be used")

    result = download_model(model, tmp_path, session=session, progress=lambda _: None)

    assert result == destination
    assert session.calls == []


def test_complete_partial_file_is_verified_without_redownload(tmp_path: Path) -> None:
    content = b"completed partial model"
    model = tiny_model(content)
    partial = (tmp_path / model.file_name).with_suffix(".gguf.part")
    partial.write_bytes(content)
    session = FakeSession(b"should not be used")

    result = download_model(model, tmp_path, session=session, progress=lambda _: None)

    assert result.read_bytes() == content
    assert not partial.exists()
    assert session.calls == []


def test_cancelled_download_keeps_partial_file(tmp_path: Path) -> None:
    import pytest

    content = b"partial content"
    model = tiny_model(content)
    partial = (tmp_path / model.file_name).with_suffix(".gguf.part")
    partial.write_bytes(content[:4])

    with pytest.raises(ModelDownloadCancelled):
        download_model(
            model,
            tmp_path,
            session=FakeSession(content),
            progress=lambda _: None,
            cancel_requested=lambda: True,
        )

    assert partial.read_bytes() == content[:4]
