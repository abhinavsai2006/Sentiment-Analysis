"""Runtime helpers shared by command-line entry points."""

from __future__ import annotations

import os
import sys


def configure_utf8_stdio() -> None:
    """Force tolerant UTF-8 console streams where Python supports it."""
    os.environ.setdefault("PYTHONUTF8", "1")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")

    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is None or not hasattr(stream, "reconfigure"):
            continue
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


configure_utf8_stdio()
