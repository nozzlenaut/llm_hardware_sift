from __future__ import annotations

import hashlib
import json
import shutil
import time
from collections.abc import Callable
from pathlib import Path

import requests
from pydantic import BaseModel, Field, field_validator, model_validator

from .version import USER_AGENT

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LADDER_FILE = PROJECT_ROOT / "model_ladders" / "qwen3-dense-q4km-v1.json"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"
DOWNLOAD_BUFFER_BYTES = 512 * 1024 * 1024


class ModelDownloadError(RuntimeError):
    pass


class ModelDownloadCancelled(ModelDownloadError):
    pass


class LadderModel(BaseModel):
    model_id: str
    order: int = Field(ge=1)
    display_name: str
    family: str
    parameters_billion: float = Field(gt=0)
    quantization: str
    repository: str
    revision: str = "main"
    file_name: str
    sha256: str
    size_bytes: int = Field(gt=0)
    license: str
    optional: bool = False

    @field_validator("sha256")
    @classmethod
    def validate_sha256(cls, value: str) -> str:
        normalized = value.lower().strip()
        if len(normalized) != 64 or any(
            char not in "0123456789abcdef" for char in normalized
        ):
            raise ValueError("sha256 must be a 64-character hexadecimal hash")
        return normalized

    @property
    def download_url(self) -> str:
        return (
            f"https://huggingface.co/{self.repository}/resolve/"
            f"{self.revision}/{self.file_name}?download=true"
        )

    @property
    def source_page(self) -> str:
        return f"https://huggingface.co/{self.repository}/blob/{self.revision}/{self.file_name}"


class ModelLadder(BaseModel):
    ladder_id: str
    version: str
    title: str
    description: str
    architecture: str = "dense"
    models: list[LadderModel] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_order(self) -> ModelLadder:
        orders = [model.order for model in self.models]
        if len(orders) != len(set(orders)):
            raise ValueError("model order values must be unique")
        sizes = [
            model.parameters_billion
            for model in sorted(self.models, key=lambda item: item.order)
        ]
        if sizes != sorted(sizes):
            raise ValueError("models must increase in parameter size")
        return self

    def ordered_models(self) -> list[LadderModel]:
        return sorted(self.models, key=lambda model: model.order)

    def default_models(self) -> list[LadderModel]:
        """Return tiers included in an ordinary run.

        Optional extension models remain selectable, but are never added to a
        default benchmark merely because they are last in the manifest.
        """

        defaults = [model for model in self.ordered_models() if not model.optional]
        return defaults or self.ordered_models()


def load_ladder(path: Path | str = DEFAULT_LADDER_FILE) -> ModelLadder:
    ladder_path = Path(path)
    try:
        payload = json.loads(ladder_path.read_text(encoding="utf-8"))
        return ModelLadder.model_validate(payload)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise ModelDownloadError(
            f"Could not load model ladder {ladder_path}: {exc}"
        ) from exc


def sha256_file(
    path: Path,
    chunk_size: int = 4 * 1024 * 1024,
    cancel_requested: Callable[[], bool] | None = None,
) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            if cancel_requested and cancel_requested():
                raise ModelDownloadCancelled(
                    f"Verification cancelled for {path.name}. The file was kept for resume."
                )
            digest.update(chunk)
    return digest.hexdigest()


def verify_model_file(
    path: Path,
    model: LadderModel,
    cancel_requested: Callable[[], bool] | None = None,
) -> bool:
    if not path.is_file() or path.stat().st_size != model.size_bytes:
        return False
    return sha256_file(path, cancel_requested=cancel_requested) == model.sha256


def _format_bytes(value: int) -> str:
    units = ("B", "KiB", "MiB", "GiB", "TiB")
    amount = float(value)
    for unit in units:
        if amount < 1024 or unit == units[-1]:
            return f"{amount:.1f} {unit}"
        amount /= 1024
    return f"{value} B"


def _ensure_disk_space(directory: Path, required_bytes: int) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(directory).free
    if free_bytes < required_bytes + DOWNLOAD_BUFFER_BYTES:
        raise ModelDownloadError(
            "Not enough free disk space. "
            f"Need about {_format_bytes(required_bytes + DOWNLOAD_BUFFER_BYTES)}, "
            f"but {_format_bytes(free_bytes)} is available."
        )


def download_model(
    model: LadderModel,
    model_dir: Path | str = DEFAULT_MODEL_DIR,
    *,
    session: requests.Session | None = None,
    progress: Callable[[str], None] = print,
    progress_status: Callable[[str], None] | None = None,
    progress_bytes: Callable[[int, int], None] | None = None,
    cancel_requested: Callable[[], bool] | None = None,
) -> Path:
    """Download one exact GGUF, resuming a partial file when possible.

    The final file is accepted only when both the byte size and SHA-256 hash match
    the public model-ladder manifest.
    """

    directory = Path(model_dir)
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / model.file_name
    partial = destination.with_suffix(destination.suffix + ".part")
    is_cancelled = cancel_requested or (lambda: False)

    if is_cancelled():
        raise ModelDownloadCancelled(
            f"Download cancelled before {model.display_name} started. "
            "Any existing partial file was kept for resume."
        )

    if destination.exists():
        progress(f"Verifying cached {model.file_name}...")
        if verify_model_file(destination, model, cancel_requested=is_cancelled):
            if progress_bytes:
                progress_bytes(model.size_bytes, model.size_bytes)
            progress("Cached file matches the manifest; no download needed.")
            return destination
        invalid_path = destination.with_suffix(destination.suffix + ".invalid")
        invalid_path.unlink(missing_ok=True)
        destination.replace(invalid_path)
        progress(f"Existing file did not match and was moved to {invalid_path.name}.")

    existing_bytes = partial.stat().st_size if partial.exists() else 0
    if progress_bytes:
        progress_bytes(existing_bytes, model.size_bytes)
    if existing_bytes == model.size_bytes:
        progress(f"Verifying completed partial file for {model.display_name}...")
        if is_cancelled():
            raise ModelDownloadCancelled(
                f"Download cancelled before verifying {model.display_name}. "
                "The completed partial file was kept for resume."
            )
        if sha256_file(partial, cancel_requested=is_cancelled) == model.sha256:
            partial.replace(destination)
            if progress_bytes:
                progress_bytes(model.size_bytes, model.size_bytes)
            progress(f"Verified model ready: {destination}")
            return destination
        invalid_path = partial.with_suffix(partial.suffix + ".invalid")
        invalid_path.unlink(missing_ok=True)
        partial.replace(invalid_path)
        raise ModelDownloadError(
            f"SHA-256 mismatch for {model.display_name}. "
            f"The completed partial file was quarantined as {invalid_path.name}."
        )
    if existing_bytes > model.size_bytes:
        partial.unlink()
        existing_bytes = 0
    _ensure_disk_space(directory, model.size_bytes - existing_bytes)

    client = session or requests.Session()
    headers = {"User-Agent": USER_AGENT}
    if existing_bytes:
        headers["Range"] = f"bytes={existing_bytes}-"
        progress(
            f"Resuming {model.display_name} at {_format_bytes(existing_bytes)} "
            f"of {_format_bytes(model.size_bytes)}..."
        )
    else:
        progress(
            f"Downloading {model.display_name} ({_format_bytes(model.size_bytes)})..."
        )

    try:
        response = client.get(
            model.download_url, stream=True, timeout=(30, 300), headers=headers
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        raise ModelDownloadError(
            f"Download failed for {model.display_name}: {exc}"
        ) from exc

    append = existing_bytes > 0 and response.status_code == 206
    if existing_bytes and not append:
        existing_bytes = 0
    mode = "ab" if append else "wb"

    downloaded = existing_bytes
    last_update = 0.0
    try:
        with response, partial.open(mode) as handle:
            for chunk in response.iter_content(chunk_size=4 * 1024 * 1024):
                if is_cancelled():
                    raise ModelDownloadCancelled(
                        f"Download cancelled for {model.display_name}. "
                        "The partial file was kept so the next run can resume it."
                    )
                if not chunk:
                    continue
                handle.write(chunk)
                downloaded += len(chunk)
                if progress_bytes:
                    progress_bytes(downloaded, model.size_bytes)
                now = time.monotonic()
                if now - last_update >= 1.0:
                    percentage = min(100.0, downloaded / model.size_bytes * 100)
                    (progress_status or progress)(
                        f"  {percentage:5.1f}%  "
                        f"{_format_bytes(downloaded)} / {_format_bytes(model.size_bytes)}"
                    )
                    last_update = now
    except ModelDownloadCancelled:
        raise
    except (OSError, requests.RequestException) as exc:
        raise ModelDownloadError(
            f"Download was interrupted for {model.display_name}. "
            "The partial file was kept so the next run can resume it. "
            f"Details: {exc}"
        ) from exc

    if partial.stat().st_size != model.size_bytes:
        raise ModelDownloadError(
            f"Downloaded size mismatch for {model.display_name}: "
            f"expected {model.size_bytes}, got {partial.stat().st_size}. "
            "The partial file was kept for inspection or retry."
        )

    if is_cancelled():
        raise ModelDownloadCancelled(
            f"Download cancelled before verifying {model.display_name}. "
            "The completed partial file was kept for resume."
        )
    progress("Verifying SHA-256...")
    actual_hash = sha256_file(partial, cancel_requested=is_cancelled)
    if actual_hash != model.sha256:
        invalid_path = partial.with_suffix(partial.suffix + ".invalid")
        invalid_path.unlink(missing_ok=True)
        partial.replace(invalid_path)
        raise ModelDownloadError(
            f"SHA-256 mismatch for {model.display_name}. Expected {model.sha256}, "
            f"got {actual_hash}. The file was quarantined as {invalid_path.name}."
        )

    partial.replace(destination)
    if progress_bytes:
        progress_bytes(model.size_bytes, model.size_bytes)
    progress(f"Verified model ready: {destination}")
    return destination
