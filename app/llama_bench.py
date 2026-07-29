from __future__ import annotations

import json
import os
import platform
import re
import shutil
import stat
import statistics
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import requests

from .models import BenchmarkCase
from .process import hidden_window_kwargs
from .version import USER_AGENT

GITHUB_LATEST_RELEASE = (
    "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest"
)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = PROJECT_ROOT / "tools" / "llama.cpp"
CONFIG_FILE = TOOLS_DIR / "current.json"


class LlamaBenchError(RuntimeError):
    def __init__(self, message: str, *, diagnostics: str = "") -> None:
        super().__init__(message)
        self.diagnostics = diagnostics or message


class LlamaBenchCancelled(LlamaBenchError):
    pass


@dataclass(frozen=True)
class LlamaBenchRun:
    rows: list[dict[str, Any]]
    command: list[str]
    stdout: str
    stderr: str


def is_rosetta_translated() -> bool:
    if platform.system() != "Darwin":
        return False
    try:
        completed = subprocess.run(
            ["sysctl", "-in", "sysctl.proc_translated"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
            **hidden_window_kwargs(),
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return completed.returncode == 0 and completed.stdout.strip() == "1"


def validate_native_runtime() -> None:
    if platform.system() != "Darwin":
        return
    machine = platform.machine().lower()
    if is_rosetta_translated():
        raise LlamaBenchError(
            "Python is running through Rosetta. Install/use a native Apple Silicon "
            "arm64 Python before benchmarking so the result is comparable."
        )
    if machine not in {"arm64", "aarch64"}:
        raise LlamaBenchError(
            f"Automatic macOS setup currently supports Apple Silicon arm64, not {machine}."
        )


def _asset_suffix(backend: str) -> str:
    system = platform.system()
    machine = platform.machine().lower()

    if system == "Darwin":
        validate_native_runtime()
        if backend != "metal":
            raise LlamaBenchError(
                "Apple Silicon should use --backend metal with the official macOS ARM64 build."
            )
        return "bin-macos-arm64.tar.gz"

    if system == "Windows" and machine in {"amd64", "x86_64"}:
        choices = {
            "vulkan": "bin-win-vulkan-x64.zip",
            "cpu": "bin-win-cpu-x64.zip",
            "cuda12": "bin-win-cuda-12.4-x64.zip",
            "cuda13": "bin-win-cuda-13.3-x64.zip",
            "hip": "bin-win-hip-radeon-x64.zip",
        }
        try:
            return choices[backend]
        except KeyError as exc:
            raise LlamaBenchError(f"Unsupported Windows backend: {backend}") from exc

    if system == "Linux":
        architecture = {
            "x86_64": "x64",
            "amd64": "x64",
            "aarch64": "arm64",
            "arm64": "arm64",
        }.get(machine)
        if architecture is None:
            raise LlamaBenchError(
                f"Automatic Linux setup currently supports x86_64 and arm64, not {machine}."
            )
        choices = {
            "cpu": f"bin-ubuntu-{architecture}.tar.gz",
            "vulkan": f"bin-ubuntu-vulkan-{architecture}.tar.gz",
        }
        try:
            return choices[backend]
        except KeyError as exc:
            raise LlamaBenchError(
                f"Unsupported Linux backend: {backend}. Use cpu or vulkan."
            ) from exc

    raise LlamaBenchError(
        "Automatic llama.cpp setup currently supports Windows x64, Linux x86_64/arm64, "
        "and Apple Silicon macOS. Pass --llama-bench with a local executable on other platforms."
    )


def _release_download(backend: str) -> tuple[str, str, str]:
    try:
        response = requests.get(
            GITHUB_LATEST_RELEASE,
            headers={"Accept": "application/vnd.github+json", "User-Agent": USER_AGENT},
            timeout=30,
        )
        response.raise_for_status()
        release = response.json()
    except (requests.RequestException, ValueError) as exc:
        raise LlamaBenchError(
            f"Could not read the latest llama.cpp release: {exc}"
        ) from exc

    tag = str(release.get("tag_name") or "unknown")
    suffix = _asset_suffix(backend)

    for asset in release.get("assets") or []:
        name = str(asset.get("name") or "")
        url = str(asset.get("browser_download_url") or "")
        if name.endswith(suffix) and url:
            return tag, suffix, url

    body = str(release.get("body") or "")
    pattern = rf"https://github\.com/ggml-org/llama\.cpp/releases/download/[^)\s]+/[^)\s]*{re.escape(suffix)}"
    match = re.search(pattern, body)
    if match:
        return tag, suffix, match.group(0)

    return (
        tag,
        suffix,
        f"https://github.com/ggml-org/llama.cpp/releases/download/{tag}/llama-{tag}-{suffix}",
    )


def _release_metadata() -> dict[str, Any]:
    try:
        response = requests.get(
            GITHUB_LATEST_RELEASE,
            headers={"Accept": "application/vnd.github+json", "User-Agent": USER_AGENT},
            timeout=30,
        )
        response.raise_for_status()
        release = response.json()
    except (requests.RequestException, ValueError) as exc:
        raise LlamaBenchError(
            f"Could not read the latest llama.cpp release: {exc}"
        ) from exc
    if not isinstance(release, dict):
        raise LlamaBenchError("The llama.cpp release response was not a JSON object")
    return release


def _asset_url_by_name(release: dict[str, Any], asset_name: str) -> str:
    for asset in release.get("assets") or []:
        if str(asset.get("name") or "") == asset_name:
            url = str(asset.get("browser_download_url") or "")
            if url:
                return url
    tag = str(release.get("tag_name") or "unknown")
    raise LlamaBenchError(
        f"Required llama.cpp asset was not found in release {tag}: {asset_name}"
    )


def _cuda_asset_names(tag: str, backend: str) -> tuple[str, str, str]:
    versions = {"cuda12": "12.4", "cuda13": "13.3"}
    try:
        cuda_version = versions[backend]
    except KeyError as exc:
        raise LlamaBenchError(f"Unsupported CUDA backend: {backend}") from exc
    return (
        f"llama-{tag}-bin-win-cpu-x64.zip",
        f"llama-{tag}-bin-win-cuda-{cuda_version}-x64.zip",
        f"cudart-llama-bin-win-cuda-{cuda_version}-x64.zip",
    )


def _extract_zip_to(archive_path: Path, install_dir: Path) -> None:
    with ZipFile(archive_path) as archive:
        archive.extractall(install_dir)


def _flatten_runtime_dlls(install_dir: Path, executable: Path) -> None:
    destination = executable.parent
    for dll in install_dir.rglob("*.dll"):
        if dll.parent == destination:
            continue
        target = destination / dll.name
        if not target.exists():
            shutil.copy2(dll, target)


def _backend_output_matches(backend: str, output: str) -> bool:
    normalized = output.lower()
    if backend in {"cuda12", "cuda13"}:
        return bool(re.search(r"\bcuda\d*\s*:", normalized)) or (
            "cuda" in normalized and "nvidia" in normalized
        )
    if backend == "vulkan":
        return "vulkan" in normalized
    if backend == "hip":
        return "hip" in normalized or "rocm" in normalized
    if backend == "metal":
        return bool(re.search(r"\bmtl\d*\s*:", normalized)) or "metal" in normalized
    return True


def _rows_match_backend(backend: str, rows: list[dict[str, Any]]) -> bool:
    if backend == "cpu":
        return True
    reported = " ".join(str(row.get("backends") or "") for row in rows).lower()
    markers = {
        "cuda12": ("cuda",),
        "cuda13": ("cuda",),
        "vulkan": ("vulkan",),
        "hip": ("hip", "rocm"),
        "metal": ("mtl", "metal"),
    }.get(backend, ())
    return any(marker in reported for marker in markers)


def _validate_configured_backend(executable: Path, backend: str) -> str:
    compatible, diagnostics = _probe_llama_bench(executable)
    if not compatible:
        raise LlamaBenchError(
            diagnostics
            or f"llama-bench could not initialize the configured {backend} backend",
            diagnostics=diagnostics,
        )
    if not _backend_output_matches(backend, diagnostics):
        raise LlamaBenchError(
            f"The configured '{backend}' build did not expose the expected accelerator. "
            "Refusing to run a CPU-only benchmark by accident. Re-run setup with --force.\n"
            f"Device output:\n{diagnostics}",
            diagnostics=diagnostics,
        )
    return diagnostics


def _setup_windows_cuda(backend: str, force: bool = False) -> Path:
    release = _release_metadata()
    tag = str(release.get("tag_name") or "unknown")
    install_dir = TOOLS_DIR / f"{tag}-{backend}"

    if force and install_dir.exists():
        shutil.rmtree(install_dir)

    existing = (
        list(install_dir.rglob("llama-bench.exe")) if install_dir.exists() else []
    )
    if existing and not force:
        executable = existing[0]
        _validate_configured_backend(executable, backend)
        _write_config(executable, backend, tag, source="official-prebuilt-combined")
        return executable

    install_dir.mkdir(parents=True, exist_ok=True)
    asset_names = _cuda_asset_names(tag, backend)
    print(f"Downloading official llama.cpp {tag} ({backend})...")
    print("Installing executable, CUDA backend, and CUDA runtime components...")
    for asset_name in asset_names:
        url = _asset_url_by_name(release, asset_name)
        temp_path = _download_to_temp(url, ".zip")
        try:
            _extract_zip_to(temp_path, install_dir)
        finally:
            temp_path.unlink(missing_ok=True)

    matches = list(install_dir.rglob("llama-bench.exe"))
    if not matches:
        raise LlamaBenchError(
            "llama-bench.exe was not found after combining the Windows CPU and CUDA assets"
        )
    executable = matches[0]
    _flatten_runtime_dlls(install_dir, executable)
    _validate_configured_backend(executable, backend)
    _write_config(executable, backend, tag, source="official-prebuilt-combined")
    return executable


def _safe_extract_tar(archive_path: Path, install_dir: Path) -> None:
    root = install_dir.resolve()
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive.getmembers():
            destination = (install_dir / member.name).resolve()
            if destination != root and root not in destination.parents:
                raise LlamaBenchError(
                    f"Unsafe path in llama.cpp archive: {member.name}"
                )
        archive.extractall(install_dir)


def _download_to_temp(url: str, suffix: str) -> Path:
    try:
        with requests.get(url, stream=True, timeout=(30, 300)) as response:
            response.raise_for_status()
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp_file:
                temp_path = Path(temp_file.name)
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        temp_file.write(chunk)
    except requests.RequestException as exc:
        raise LlamaBenchError(f"Could not download {url}: {exc}") from exc
    return temp_path


def _find_cmake() -> Path | None:
    executable_dir = Path(sys.executable).parent
    prefix = Path(sys.prefix)
    candidates = [
        executable_dir / "cmake",
        executable_dir / "cmake.exe",
        prefix / "bin" / "cmake",
        prefix / "Scripts" / "cmake.exe",
    ]
    for name in ("cmake", "cmake.exe"):
        found = shutil.which(name)
        if found:
            candidates.append(Path(found))
    for candidate in candidates:
        if candidate.is_file():
            return candidate.absolute()
    return None


def _macos_deployment_target() -> str:
    version = platform.mac_ver()[0]
    match = re.match(r"^(\d+)(?:\.(\d+))?", version)
    if not match:
        return "11.0"
    major = match.group(1)
    minor = match.group(2) or "0"
    return f"{major}.{minor}"


def _macos_build_commands(
    cmake: Path,
    source_dir: Path,
    build_dir: Path,
    jobs: int,
) -> tuple[list[str], list[str]]:
    configure = [
        str(cmake),
        "-S",
        str(source_dir),
        "-B",
        str(build_dir),
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DCMAKE_OSX_DEPLOYMENT_TARGET={_macos_deployment_target()}",
        "-DGGML_METAL=ON",
        "-DGGML_METAL_EMBED_LIBRARY=ON",
        "-DLLAMA_BUILD_TOOLS=ON",
        "-DLLAMA_BUILD_TESTS=OFF",
        "-DLLAMA_BUILD_SERVER=OFF",
        "-DLLAMA_OPENSSL=OFF",
        "-DLLAMA_CURL=OFF",
        "-DBUILD_SHARED_LIBS=OFF",
    ]
    build = [
        str(cmake),
        "--build",
        str(build_dir),
        "--config",
        "Release",
        "--target",
        "llama-bench",
        "-j",
        str(max(1, jobs)),
    ]
    return configure, build


def _linux_build_commands(
    cmake: Path,
    source_dir: Path,
    build_dir: Path,
    jobs: int,
    backend: str,
) -> tuple[list[str], list[str]]:
    configure = [
        str(cmake),
        "-S",
        str(source_dir),
        "-B",
        str(build_dir),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DGGML_NATIVE=ON",
        "-DLLAMA_BUILD_TOOLS=ON",
        "-DLLAMA_BUILD_TESTS=OFF",
        "-DLLAMA_BUILD_SERVER=OFF",
        "-DLLAMA_OPENSSL=OFF",
        "-DLLAMA_CURL=OFF",
        "-DBUILD_SHARED_LIBS=OFF",
    ]
    if backend == "vulkan":
        configure.append("-DGGML_VULKAN=ON")
    build = [
        str(cmake),
        "--build",
        str(build_dir),
        "--config",
        "Release",
        "--target",
        "llama-bench",
        "-j",
        str(max(1, jobs)),
    ]
    return configure, build


def _run_build_step(command: list[str], label: str, cwd: Path | None = None) -> None:
    try:
        completed = subprocess.run(
            command,
            cwd=cwd,
            text=True,
            check=False,
            **hidden_window_kwargs(),
        )
    except OSError as exc:
        raise LlamaBenchError(f"Could not {label}: {exc}") from exc
    if completed.returncode != 0:
        raise LlamaBenchError(
            f"Could not {label}; command exited with code {completed.returncode}."
        )


def _find_source_root(extract_dir: Path) -> Path:
    if (extract_dir / "CMakeLists.txt").is_file():
        return extract_dir
    matches = [path.parent for path in extract_dir.rglob("CMakeLists.txt")]
    shallow = sorted(matches, key=lambda path: len(path.parts))
    if not shallow:
        raise LlamaBenchError(
            "CMakeLists.txt was not found in the llama.cpp source archive"
        )
    return shallow[0]


def _build_macos_llama_cpp(tag: str, force: bool = False) -> Path:
    validate_native_runtime()
    cmake = _find_cmake()
    if cmake is None:
        raise LlamaBenchError(
            "CMake is not installed in this virtual environment. Re-run: "
            './.venv/bin/python -m pip install -e ".[dev]"'
        )

    try:
        compiler = subprocess.run(
            ["xcrun", "--find", "clang"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
            **hidden_window_kwargs(),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise LlamaBenchError(
            "Apple Command Line Tools are required. Run: xcode-select --install"
        ) from exc
    if compiler.returncode != 0:
        raise LlamaBenchError(
            "Apple Command Line Tools are required. Run: xcode-select --install"
        )

    install_dir = TOOLS_DIR / f"{tag}-metal-local"
    source_dir = install_dir / "source"
    build_dir = install_dir / "build"
    executable = build_dir / "bin" / "llama-bench"

    if force and install_dir.exists():
        shutil.rmtree(install_dir)
    if executable.is_file() and not force:
        executable.chmod(
            executable.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
        )
        _write_config(executable, "metal", tag, source="local-source")
        return executable

    install_dir.mkdir(parents=True, exist_ok=True)
    source_url = f"https://github.com/ggml-org/llama.cpp/archive/refs/tags/{tag}.tar.gz"
    print(f"Building llama.cpp {tag} locally for macOS {_macos_deployment_target()}...")
    print("This uses Apple Metal and may take several minutes on the first setup.")
    temp_path = _download_to_temp(source_url, ".tar.gz")
    try:
        extract_dir = install_dir / "source-archive"
        if extract_dir.exists():
            shutil.rmtree(extract_dir)
        extract_dir.mkdir(parents=True, exist_ok=True)
        _safe_extract_tar(temp_path, extract_dir)
        extracted_root = _find_source_root(extract_dir)
        if source_dir.exists():
            shutil.rmtree(source_dir)
        shutil.move(str(extracted_root), str(source_dir))
    finally:
        temp_path.unlink(missing_ok=True)

    jobs = os.cpu_count() or 4
    configure, build = _macos_build_commands(cmake, source_dir, build_dir, jobs)
    _run_build_step(configure, "configure llama.cpp", cwd=install_dir)
    _run_build_step(build, "build llama-bench", cwd=install_dir)

    if not executable.is_file():
        matches = list(build_dir.rglob("llama-bench"))
        if not matches:
            raise LlamaBenchError(
                "The local build completed but llama-bench was not found"
            )
        executable = matches[0]
    executable.chmod(
        executable.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
    )
    _write_config(executable, "metal", tag, source="local-source")
    return executable


def _build_linux_llama_cpp(tag: str, backend: str, force: bool = False) -> Path:
    if backend not in {"cpu", "vulkan"}:
        raise LlamaBenchError("Linux local builds currently support cpu or vulkan")
    cmake = _find_cmake()
    if cmake is None:
        raise LlamaBenchError(
            "CMake and a C++ compiler are required for the Linux fallback build. "
            "On Raspberry Pi OS or Debian/Ubuntu run: "
            "sudo apt install -y cmake build-essential"
        )

    install_dir = TOOLS_DIR / f"{tag}-{backend}-linux-local"
    source_dir = install_dir / "source"
    build_dir = install_dir / "build"
    executable = build_dir / "bin" / "llama-bench"

    if force and install_dir.exists():
        shutil.rmtree(install_dir)
    if executable.is_file() and not force:
        executable.chmod(
            executable.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
        )
        _validate_configured_backend(executable, backend)
        _write_config(executable, backend, tag, source="local-source")
        return executable

    install_dir.mkdir(parents=True, exist_ok=True)
    source_url = f"https://github.com/ggml-org/llama.cpp/archive/refs/tags/{tag}.tar.gz"
    print(f"Building llama.cpp {tag} locally for Linux ({backend})...")
    print("This fallback may take several minutes on a Raspberry Pi.")
    temp_path = _download_to_temp(source_url, ".tar.gz")
    try:
        extract_dir = install_dir / "source-archive"
        if extract_dir.exists():
            shutil.rmtree(extract_dir)
        extract_dir.mkdir(parents=True, exist_ok=True)
        _safe_extract_tar(temp_path, extract_dir)
        extracted_root = _find_source_root(extract_dir)
        if source_dir.exists():
            shutil.rmtree(source_dir)
        shutil.move(str(extracted_root), str(source_dir))
    finally:
        temp_path.unlink(missing_ok=True)

    jobs = os.cpu_count() or 4
    configure, build = _linux_build_commands(
        cmake, source_dir, build_dir, jobs, backend
    )
    _run_build_step(configure, "configure llama.cpp", cwd=install_dir)
    _run_build_step(build, "build llama-bench", cwd=install_dir)

    if not executable.is_file():
        matches = list(build_dir.rglob("llama-bench"))
        if not matches:
            raise LlamaBenchError(
                "The local Linux build completed but llama-bench was not found"
            )
        executable = matches[0]
    executable.chmod(
        executable.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
    )
    _validate_configured_backend(executable, backend)
    _write_config(executable, backend, tag, source="local-source")
    return executable


def _setup_linux(backend: str, force: bool = False) -> Path:
    if backend not in {"cpu", "vulkan"}:
        raise LlamaBenchError("Linux setup supports --backend cpu or --backend vulkan")

    details = _configured_details()
    if not force and details and details.get("backend") == backend:
        configured = Path(details.get("llama_bench", ""))
        if configured.is_file():
            compatible, _ = _probe_llama_bench(configured)
            if compatible:
                _validate_configured_backend(configured, backend)
                return configured

    tag, suffix, url = _release_download(backend)
    install_dir = TOOLS_DIR / f"{tag}-{backend}"
    executable = install_dir / "llama-bench"
    if force and install_dir.exists():
        shutil.rmtree(install_dir)

    existing = list(install_dir.rglob("llama-bench")) if install_dir.exists() else []
    if existing and not force:
        executable = existing[0]
    else:
        install_dir.mkdir(parents=True, exist_ok=True)
        print(f"Downloading official llama.cpp {tag} ({backend}) for Linux...")
        temp_path = _download_to_temp(url, ".tar.gz")
        try:
            _safe_extract_tar(temp_path, install_dir)
        finally:
            temp_path.unlink(missing_ok=True)
        matches = list(install_dir.rglob("llama-bench"))
        if not matches:
            raise LlamaBenchError(
                f"llama-bench was not found after extracting {suffix}"
            )
        executable = matches[0]

    executable.chmod(
        executable.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
    )
    compatible, diagnostics = _probe_llama_bench(executable)
    if compatible and _backend_output_matches(backend, diagnostics):
        _write_config(executable, backend, tag, source="official-prebuilt")
        return executable

    print("The official Ubuntu binary is not compatible with this Linux installation.")
    print("Falling back to a local build of the same llama.cpp release...")
    if diagnostics:
        print(f"Prebuilt diagnostic: {diagnostics.splitlines()[0]}")
    return _build_linux_llama_cpp(tag, backend, force=force)


def _probe_llama_bench(executable: Path) -> tuple[bool, str]:
    try:
        completed = subprocess.run(
            [str(executable.resolve()), "--list-devices"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
            cwd=executable.resolve().parent,
            env=_runtime_environment(executable.resolve()),
            **hidden_window_kwargs(),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return False, str(exc)
    output = "\n".join(
        part.strip() for part in (completed.stdout, completed.stderr) if part.strip()
    )
    return completed.returncode == 0, output


def _setup_macos_metal(force: bool = False) -> Path:
    validate_native_runtime()
    details = _configured_details()
    if not force and details and details.get("backend") == "metal":
        configured = Path(details.get("llama_bench", ""))
        if configured.is_file():
            compatible, _ = _probe_llama_bench(configured)
            if compatible:
                return configured

    tag, suffix, url = _release_download("metal")
    local_executable = (
        TOOLS_DIR / f"{tag}-metal-local" / "build" / "bin" / "llama-bench"
    )
    if local_executable.is_file() and not force:
        compatible, _ = _probe_llama_bench(local_executable)
        if compatible:
            _write_config(local_executable, "metal", tag, source="local-source")
            return local_executable

    install_dir = TOOLS_DIR / f"{tag}-metal"
    executable_name = "llama-bench"
    if force and install_dir.exists():
        shutil.rmtree(install_dir)
    existing = list(install_dir.rglob(executable_name)) if install_dir.exists() else []

    if existing and not force:
        executable = existing[0]
    else:
        install_dir.mkdir(parents=True, exist_ok=True)
        print(f"Downloading official llama.cpp {tag} (metal)...")
        temp_path = _download_to_temp(url, ".tar.gz")
        try:
            _safe_extract_tar(temp_path, install_dir)
        finally:
            temp_path.unlink(missing_ok=True)
        matches = list(install_dir.rglob(executable_name))
        if not matches:
            raise LlamaBenchError(
                f"{executable_name} was not found after extracting {suffix}"
            )
        executable = matches[0]

    executable.chmod(
        executable.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
    )
    compatible, diagnostics = _probe_llama_bench(executable)
    if compatible:
        _write_config(executable, "metal", tag, source="official-prebuilt")
        return executable

    print(
        "The official Apple Silicon binary is not compatible with this macOS version."
    )
    print("Falling back to a local build of the same llama.cpp release...")
    if diagnostics:
        first_line = diagnostics.splitlines()[0]
        print(f"Prebuilt diagnostic: {first_line}")
    return _build_macos_llama_cpp(tag, force=force)


def _configured_details() -> dict[str, str] | None:
    if not CONFIG_FILE.exists():
        return None
    try:
        data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    return data if isinstance(data, dict) else None


def setup_llama_cpp(backend: str = "vulkan", force: bool = False) -> Path:
    if platform.system() == "Darwin":
        if backend != "metal":
            raise LlamaBenchError("Apple Silicon setup requires --backend metal")
        return _setup_macos_metal(force=force)

    if platform.system() == "Windows" and backend in {"cuda12", "cuda13"}:
        return _setup_windows_cuda(backend, force=force)

    if platform.system() == "Linux":
        return _setup_linux(backend, force=force)

    details = _configured_details()
    if not force and details and details.get("backend") == backend:
        configured = Path(details.get("llama_bench", ""))
        if configured.is_file():
            if backend == "cpu":
                list_devices(configured)
            else:
                _validate_configured_backend(configured, backend)
            return configured

    tag, suffix, url = _release_download(backend)
    install_dir = TOOLS_DIR / f"{tag}-{backend}"
    executable_name = "llama-bench.exe"

    existing = list(install_dir.rglob(executable_name)) if install_dir.exists() else []
    if existing and not force:
        executable = existing[0]
        _validate_configured_backend(executable, backend)
        _write_config(executable, backend, tag, source="official-prebuilt")
        return executable

    TOOLS_DIR.mkdir(parents=True, exist_ok=True)
    if force and install_dir.exists():
        shutil.rmtree(install_dir)
    install_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading official llama.cpp {tag} ({backend})...")
    temp_path = _download_to_temp(url, ".zip")
    try:
        with ZipFile(temp_path) as archive:
            archive.extractall(install_dir)
    finally:
        temp_path.unlink(missing_ok=True)

    matches = list(install_dir.rglob(executable_name))
    if not matches:
        raise LlamaBenchError(
            f"{executable_name} was not found after extracting {suffix}"
        )
    executable = matches[0]
    _validate_configured_backend(executable, backend)
    _write_config(executable, backend, tag, source="official-prebuilt")
    return executable


def _write_config(
    executable: Path, backend: str, tag: str, source: str = "unknown"
) -> None:
    CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_FILE.write_text(
        json.dumps(
            {
                "llama_bench": str(executable.resolve()),
                "backend": backend,
                "release": tag,
                "platform": platform.system(),
                "architecture": platform.machine(),
                "source": source,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def configured_llama_bench() -> Path | None:
    details = _configured_details()
    if details:
        path = Path(details.get("llama_bench", ""))
        if path.is_file():
            return path

    executable_name = (
        "llama-bench.exe" if platform.system() == "Windows" else "llama-bench"
    )
    found = shutil.which(executable_name)
    return Path(found) if found else None


def configured_backend_details() -> dict[str, str] | None:
    """Return a copy of the local backend configuration for status displays."""

    details = _configured_details()
    return dict(details) if details else None


def validate_backend(executable: Path, backend: str) -> str:
    """Confirm that llama-bench starts and exposes the requested accelerator."""

    if backend == "cpu":
        return list_devices(executable)
    return _validate_configured_backend(executable, backend)


def resolve_llama_bench(explicit: str | None = None) -> Path:
    if platform.system() == "Darwin":
        validate_native_runtime()
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file():
            raise LlamaBenchError(f"llama-bench executable was not found: {path}")
        return path
    configured = configured_llama_bench()
    if configured:
        details = _configured_details()
        if (
            details
            and Path(details.get("llama_bench", "")).resolve() == configured.resolve()
        ):
            backend = str(details.get("backend") or "")
            if backend:
                _validate_configured_backend(configured, backend)
        return configured
    recommended = "metal" if platform.system() == "Darwin" else "vulkan"
    raise LlamaBenchError(
        f"llama-bench is not installed. Run: llm-sift setup-llama --backend {recommended}"
    )


def _runtime_environment(executable: Path) -> dict[str, str]:
    env = os.environ.copy()
    if platform.system() == "Darwin":
        existing = env.get("DYLD_LIBRARY_PATH")
        env["DYLD_LIBRARY_PATH"] = (
            f"{executable.parent}{os.pathsep}{existing}"
            if existing
            else str(executable.parent)
        )
    return env


def list_devices(executable: Path) -> str:
    executable = executable.resolve()
    try:
        completed = subprocess.run(
            [str(executable), "--list-devices"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
            cwd=executable.parent,
            env=_runtime_environment(executable),
            **hidden_window_kwargs(),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise LlamaBenchError(f"Could not run llama-bench: {exc}") from exc
    output = "\n".join(
        part.strip() for part in (completed.stdout, completed.stderr) if part.strip()
    )
    if completed.returncode != 0:
        raise LlamaBenchError(
            output or f"llama-bench exited with code {completed.returncode}",
            diagnostics=output,
        )
    return output or "No device details returned."


def _stream_stderr(
    pipe: Any,
    collected: list[str],
    output: Callable[[str], None] | None = None,
) -> None:
    if pipe is None:
        return
    for line in iter(pipe.readline, ""):
        collected.append(line)
        if output:
            output(line.rstrip())
        else:
            print(line, end="", file=sys.stderr)
    pipe.close()


def build_standard_command(
    executable: Path,
    model_path: Path,
    repetitions: int = 3,
    threads: int | None = None,
    gpu_layers: str | int | None = "auto",
    fit_target_mib: int = 1024,
) -> list[str]:
    """Build the locked llama-bench command.

    Current llama-bench releases accept an integer for ``-ngl``.  They do not
    consistently accept the word ``auto`` for that particular option.  When
    automatic fitting is requested, we omit ``-ngl`` and let ``--fit-target``
    select the layer count.  The actual layer count is captured from JSON.
    """

    command = [
        str(executable.resolve()),
        "-m",
        str(model_path.resolve()),
        "-p",
        "128,2048",
        "-n",
        "128,512",
        "-r",
        str(repetitions),
        "-fitt",
        str(fit_target_mib),
        "-fitc",
        "4096",
        "-b",
        "2048",
        "-ub",
        "512",
        "-fa",
        "auto",
        "-o",
        "json",
        "--progress",
    ]

    if gpu_layers not in (None, "auto"):
        command.extend(["-ngl", str(gpu_layers)])
    if threads is not None:
        command.extend(["-t", str(threads)])
    return command


def run_standard_benchmark(
    executable: Path,
    model_path: Path,
    repetitions: int = 3,
    threads: int | None = None,
    gpu_layers: str | int | None = "auto",
    fit_target_mib: int = 1024,
    cancel_requested: Callable[[], bool] | None = None,
    output: Callable[[str], None] | None = None,
) -> LlamaBenchRun:
    command = build_standard_command(
        executable=executable,
        model_path=model_path,
        repetitions=repetitions,
        threads=threads,
        gpu_layers=gpu_layers,
        fit_target_mib=fit_target_mib,
    )

    stderr_lines: list[str] = []
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as stdout_file:
        try:
            resolved_executable = executable.resolve()
            process = subprocess.Popen(
                command,
                stdout=stdout_file,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                cwd=resolved_executable.parent,
                env=_runtime_environment(resolved_executable),
                **hidden_window_kwargs(),
            )
        except OSError as exc:
            raise LlamaBenchError(f"Could not run llama-bench: {exc}") from exc

        stderr_thread = threading.Thread(
            target=_stream_stderr,
            args=(process.stderr, stderr_lines, output),
            daemon=True,
        )
        stderr_thread.start()

        deadline = time.monotonic() + (60 * 60 * 3)
        while process.poll() is None:
            if cancel_requested and cancel_requested():
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                stderr_thread.join(timeout=5)
                diagnostics = "".join(stderr_lines)
                raise LlamaBenchCancelled(
                    "Benchmark cancelled by the user.",
                    diagnostics=diagnostics,
                )
            if time.monotonic() >= deadline:
                process.kill()
                process.wait()
                stderr_thread.join(timeout=5)
                diagnostics = "".join(stderr_lines)
                raise LlamaBenchError(
                    "llama-bench exceeded the three-hour safety timeout.",
                    diagnostics=diagnostics,
                )
            time.sleep(0.2)
        stderr_thread.join(timeout=5)

        stdout_file.seek(0)
        stdout = stdout_file.read()

    stderr = "".join(stderr_lines)
    if process.returncode != 0:
        detail = stderr.strip() or stdout.strip()
        raise LlamaBenchError(
            detail or f"llama-bench exited with code {process.returncode}",
            diagnostics=detail,
        )

    try:
        rows = json.loads(stdout)
    except json.JSONDecodeError as exc:
        diagnostics = "\n".join(part for part in (stderr, stdout[:500]) if part)
        raise LlamaBenchError(
            "llama-bench completed, but its JSON output could not be parsed.",
            diagnostics=diagnostics,
        ) from exc
    if not isinstance(rows, list) or not rows:
        raise LlamaBenchError(
            "llama-bench returned no benchmark rows", diagnostics=stderr
        )

    details = _configured_details()
    if details:
        configured_path = Path(details.get("llama_bench", ""))
        backend = str(details.get("backend") or "")
        if (
            configured_path.is_file()
            and configured_path.resolve() == resolved_executable
            and backend
            and not _rows_match_backend(backend, rows)
        ):
            reported = ", ".join(
                sorted({str(row.get("backends") or "unknown") for row in rows})
            )
            raise LlamaBenchError(
                f"Configured backend '{backend}' was not used by llama-bench "
                f"(reported: {reported}). Refusing to save this as an accelerated result.",
                diagnostics=stderr,
            )
    return LlamaBenchRun(rows=rows, command=command, stdout=stdout, stderr=stderr)


def parse_cases(rows: list[dict[str, Any]]) -> list[BenchmarkCase]:
    cases: list[BenchmarkCase] = []
    for row in rows:
        prompt = int(row.get("n_prompt") or 0)
        generated = int(row.get("n_gen") or 0)
        if prompt > 0 and generated == 0:
            test_type = "prompt_processing"
            tokens = prompt
        elif generated > 0 and prompt == 0:
            test_type = "text_generation"
            tokens = generated
        else:
            continue

        samples = [
            float(value) for value in row.get("samples_ts") or [] if float(value) > 0
        ]
        average = float(row.get("avg_ts") or 0)
        if not samples and average > 0:
            samples = [average]
        if average <= 0 or not samples:
            raise LlamaBenchError(
                "llama-bench returned an invalid tokens-per-second result"
            )
        cases.append(
            BenchmarkCase(
                test_type=test_type,
                tokens=tokens,
                context_depth=int(row.get("n_depth") or 0),
                average_tokens_per_second=average,
                median_tokens_per_second=float(statistics.median(samples)),
                standard_deviation_tokens_per_second=float(row.get("stddev_ts") or 0),
                samples_tokens_per_second=samples,
            )
        )
    if not cases:
        raise LlamaBenchError("No prompt-processing or text-generation rows were found")
    return cases


def select_case(
    cases: list[BenchmarkCase], test_type: str, preferred_tokens: int
) -> BenchmarkCase:
    matching = [case for case in cases if case.test_type == test_type]
    if not matching:
        raise LlamaBenchError(f"No {test_type} result was returned")
    return min(matching, key=lambda case: abs(case.tokens - preferred_tokens))
