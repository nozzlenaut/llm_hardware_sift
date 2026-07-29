from __future__ import annotations

import json
import platform
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import psutil

from .models import HardwareInfo
from .process import hidden_window_kwargs


def _run(command: list[str], timeout: int = 10) -> str | None:
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            **hidden_window_kwargs(),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    output = completed.stdout.strip()
    return output or None


def _parse_gib(value: str | int | float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        # system_profiler normally returns strings; numeric values are treated as bytes.
        return round(float(value) / (1024**3), 2)
    match = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(TB|GB|MB)", str(value), re.IGNORECASE)
    if not match:
        return None
    amount = float(match.group(1))
    unit = match.group(2).upper()
    if unit == "TB":
        amount *= 1024
    elif unit == "MB":
        amount /= 1024
    return round(amount, 2)


def _system_profiler_json() -> dict[str, Any] | None:
    output = _run(
        ["system_profiler", "SPHardwareDataType", "SPDisplaysDataType", "-json"],
        timeout=30,
    )
    if not output:
        return None
    try:
        payload = json.loads(output)
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def parse_macos_hardware(payload: dict[str, Any]) -> dict[str, Any]:
    """Extract stable Apple Silicon fields from system_profiler JSON.

    The key names have changed slightly across macOS versions, so this parser is
    deliberately conservative and accepts the common variants.
    """

    hardware_rows = payload.get("SPHardwareDataType") or []
    hardware = hardware_rows[0] if hardware_rows and isinstance(hardware_rows[0], dict) else {}

    chip = (
        hardware.get("chip_type")
        or hardware.get("processor_name")
        or hardware.get("cpu_type")
        or hardware.get("machine_name")
    )
    device_model = hardware.get("machine_name") or hardware.get("model_name")
    device_identifier = hardware.get("machine_model") or hardware.get("model_identifier")
    installed_ram = _parse_gib(hardware.get("physical_memory"))

    gpu_names: list[str] = []
    display_rows = payload.get("SPDisplaysDataType") or []
    for row in display_rows:
        if not isinstance(row, dict):
            continue
        candidates = (
            row.get("sppci_model"),
            row.get("spdisplays_chipset_model"),
            row.get("chipset_model"),
            row.get("_name"),
        )
        for candidate in candidates:
            if candidate and str(candidate) not in gpu_names:
                gpu_names.append(str(candidate))
                break

    if not gpu_names and chip:
        gpu_names = [f"{chip} integrated GPU"]

    return {
        "cpu": str(chip or "Unknown Apple chip"),
        "chipset": str(chip) if chip else None,
        "device_model": str(device_model) if device_model else None,
        "device_identifier": str(device_identifier) if device_identifier else None,
        "gpu": gpu_names or ["Unknown Apple GPU"],
        "installed_ram_gb": installed_ram,
        "memory_type": "unified",
    }




def _windows_system_details() -> dict[str, Any]:
    output = _run([
        "powershell",
        "-NoProfile",
        "-Command",
        "$c=Get-CimInstance Win32_ComputerSystem; "
        "$m=(Get-CimInstance Win32_PhysicalMemory | "
        "Measure-Object -Property Capacity -Sum).Sum; "
        "[pscustomobject]@{Manufacturer=$c.Manufacturer;Model=$c.Model;"
        "InstalledPhysicalMemory=$m;"
        "UsablePhysicalMemory=$c.TotalPhysicalMemory}|ConvertTo-Json -Compress",
    ])
    if not output:
        return {}
    try:
        data = json.loads(output)
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def _read_text(path: str | Path) -> str | None:
    try:
        value = Path(path).read_bytes().replace(b"\x00", b"").decode("utf-8", errors="replace").strip()
    except OSError:
        return None
    return value or None


def _linux_lscpu_details() -> dict[str, str]:
    output = _run(["lscpu", "-J"])
    if not output:
        return {}
    try:
        payload = json.loads(output)
    except json.JSONDecodeError:
        return {}
    rows = payload.get("lscpu") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        return {}
    details: dict[str, str] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        field = str(row.get("field") or "").strip().rstrip(":").lower()
        data = str(row.get("data") or "").strip()
        if field and data:
            details[field] = data
    return details


def _linux_compatible() -> str | None:
    return _read_text("/proc/device-tree/compatible") or _read_text(
        "/sys/firmware/devicetree/base/compatible"
    )


def _linux_device_details() -> dict[str, str | None]:
    model = _read_text("/proc/device-tree/model") or _read_text(
        "/sys/firmware/devicetree/base/model"
    )
    compatible = _linux_compatible()

    if not model:
        vendor = _read_text("/sys/class/dmi/id/sys_vendor")
        product = _read_text("/sys/class/dmi/id/product_name")
        version = _read_text("/sys/class/dmi/id/product_version")
        model = " ".join(part for part in (vendor, product) if part) or None
        identifier = " ".join(part for part in (product, version) if part) or None
    else:
        identifier = compatible.split(",", 1)[-1] if compatible else None

    chipset = None
    gpu = None
    normalized = (compatible or "").lower()
    if "bcm2712" in normalized:
        chipset = "Broadcom BCM2712"
        gpu = "Broadcom VideoCore VII integrated GPU"
    elif "bcm2711" in normalized:
        chipset = "Broadcom BCM2711"
        gpu = "Broadcom VideoCore VI integrated GPU"
    elif any(token in normalized for token in ("bcm2837", "bcm2836", "bcm2835")):
        match = re.search(r"bcm(283[567])", normalized)
        chipset = f"Broadcom BCM{match.group(1)}" if match else "Broadcom BCM28xx"
        gpu = "Broadcom VideoCore IV integrated GPU"

    return {
        "device_model": model,
        "device_identifier": identifier,
        "chipset": chipset,
        "integrated_gpu": gpu,
    }


def _linux_os_name() -> str:
    try:
        rows = Path("/etc/os-release").read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return f"Linux {platform.release()}"
    values: dict[str, str] = {}
    for row in rows:
        if "=" not in row or row.lstrip().startswith("#"):
            continue
        key, value = row.split("=", 1)
        values[key] = value.strip().strip('"')
    return values.get("PRETTY_NAME") or values.get("NAME") or f"Linux {platform.release()}"


def _detect_linux() -> HardwareInfo:
    usable_ram = round(psutil.virtual_memory().total / (1024**3), 2)
    lscpu = _linux_lscpu_details()
    device = _linux_device_details()

    cpu = (
        lscpu.get("model name")
        or lscpu.get("model")
        or lscpu.get("architecture")
        or platform.processor().strip()
        or platform.machine()
        or "Unknown CPU"
    )
    cores = lscpu.get("cpu(s)")
    if cpu.lower().startswith("cortex-") and cores:
        cpu = f"Arm {cpu} ({cores} cores)"

    gpus = detect_gpus()
    integrated_gpu = device.get("integrated_gpu")
    if integrated_gpu and gpus == ["Unknown GPU"]:
        gpus = [str(integrated_gpu)]

    integrated = bool(integrated_gpu) or any(
        marker in gpu.lower()
        for gpu in gpus
        for marker in ("radeon graphics", "intel", "videocore", "integrated")
    )
    dedicated = gpus != ["Unknown GPU"] and not integrated

    return HardwareInfo(
        cpu=str(cpu),
        chipset=str(device.get("chipset")) if device.get("chipset") else (str(cpu) if integrated else None),
        device_model=str(device.get("device_model")) if device.get("device_model") else None,
        device_identifier=(
            str(device.get("device_identifier")) if device.get("device_identifier") else None
        ),
        gpu=gpus,
        ram_gb=usable_ram,
        installed_ram_gb=usable_ram,
        usable_ram_gb=usable_ram,
        memory_type="shared" if integrated else "dedicated" if dedicated else "system",
        os=_linux_os_name(),
        architecture=platform.machine() or "unknown",
    )


def detect_cpu() -> str:
    if platform.system() == "Darwin":
        payload = _system_profiler_json()
        if payload:
            parsed = parse_macos_hardware(payload)
            return str(parsed["cpu"])
        output = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
        if output:
            return output

    if platform.system() == "Windows":
        output = _run([
            "powershell",
            "-NoProfile",
            "-Command",
            "(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)",
        ])
        if output:
            return output.strip()

    if platform.system() == "Linux":
        details = _linux_lscpu_details()
        output = details.get("model name") or details.get("model")
        if output:
            return output

    cpu = platform.processor().strip()
    if cpu:
        return cpu
    return platform.machine() or "Unknown CPU"


def detect_gpus() -> list[str]:
    gpus: list[str] = []

    if shutil.which("nvidia-smi"):
        output = _run([
            "nvidia-smi",
            "--query-gpu=name,memory.total",
            "--format=csv,noheader,nounits",
        ])
        if output:
            for line in output.splitlines():
                parts = [part.strip() for part in line.split(",", 1)]
                if len(parts) == 2:
                    gpus.append(f"{parts[0]} ({parts[1]} MiB)")
                else:
                    gpus.append(line.strip())

    if platform.system() == "Darwin":
        payload = _system_profiler_json()
        if payload:
            return list(parse_macos_hardware(payload)["gpu"])

    if not gpus and platform.system() == "Windows":
        output = _run([
            "powershell",
            "-NoProfile",
            "-Command",
            "Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name",
        ])
        if output:
            gpus.extend(line.strip() for line in output.splitlines() if line.strip())

    if not gpus and platform.system() == "Linux":
        output = _run(["lspci", "-mm"])
        if output:
            for line in output.splitlines():
                lowered = line.lower()
                if any(kind in lowered for kind in ('"vga compatible controller"', '"3d controller"', '"display controller"')):
                    quoted = re.findall(r'"([^"]+)"', line)
                    name = " ".join(quoted[1:3]) if len(quoted) >= 3 else line.strip()
                    if name and name not in gpus:
                        gpus.append(name)
        if not gpus:
            compatible = (_linux_compatible() or "").lower()
            if "bcm2712" in compatible:
                gpus.append("Broadcom VideoCore VII integrated GPU")
            elif "bcm2711" in compatible:
                gpus.append("Broadcom VideoCore VI integrated GPU")
            elif any(token in compatible for token in ("bcm2837", "bcm2836", "bcm2835")):
                gpus.append("Broadcom VideoCore IV integrated GPU")

    return gpus or ["Unknown GPU"]


def _detect_macos() -> HardwareInfo:
    payload = _system_profiler_json() or {}
    parsed = parse_macos_hardware(payload)
    usable_ram = round(psutil.virtual_memory().total / (1024**3), 2)
    installed_ram = parsed.get("installed_ram_gb") or usable_ram
    return HardwareInfo(
        cpu=str(parsed["cpu"]),
        chipset=parsed.get("chipset"),
        device_model=parsed.get("device_model"),
        device_identifier=parsed.get("device_identifier"),
        gpu=list(parsed["gpu"]),
        ram_gb=float(installed_ram),
        installed_ram_gb=float(installed_ram),
        usable_ram_gb=usable_ram,
        memory_type="unified",
        os=f"macOS {platform.mac_ver()[0] or platform.release()}",
        architecture=platform.machine() or "unknown",
    )


def detect_hardware() -> HardwareInfo:
    if platform.system() == "Darwin":
        return _detect_macos()
    if platform.system() == "Linux":
        return _detect_linux()

    usable_ram = round(psutil.virtual_memory().total / (1024**3), 2)
    cpu = detect_cpu()
    gpus = detect_gpus()
    installed_ram = usable_ram
    device_model = None
    device_identifier = None

    if platform.system() == "Windows":
        details = _windows_system_details()
        raw_installed = (
            details.get("InstalledPhysicalMemory")
            or details.get("UsablePhysicalMemory")
        )
        if raw_installed:
            try:
                installed_ram = round(float(raw_installed) / (1024**3), 2)
            except (TypeError, ValueError):
                pass
        manufacturer = str(details.get("Manufacturer") or "").strip()
        model = str(details.get("Model") or "").strip()
        device_model = " ".join(part for part in (manufacturer, model) if part) or None
        device_identifier = model or None

    integrated = any(
        marker in gpu.lower()
        for gpu in gpus
        for marker in ("radeon graphics", "intel(r) graphics", "apple")
    )
    return HardwareInfo(
        cpu=cpu,
        chipset=cpu if integrated else None,
        device_model=device_model,
        device_identifier=device_identifier,
        gpu=gpus,
        ram_gb=installed_ram,
        installed_ram_gb=installed_ram,
        usable_ram_gb=usable_ram,
        memory_type="shared" if integrated else "dedicated" if gpus != ["Unknown GPU"] else None,
        os=f"{platform.system()} {platform.release()}",
        architecture=platform.machine() or "unknown",
    )
