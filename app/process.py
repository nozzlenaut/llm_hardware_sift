from __future__ import annotations

import platform
import subprocess
from typing import Any


def hidden_window_kwargs(system: str | None = None) -> dict[str, Any]:
    """Prevent command-line helpers from flashing windows in the GUI on Windows."""

    current = system or platform.system()
    if current != "Windows":
        return {}
    return {
        "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
    }
