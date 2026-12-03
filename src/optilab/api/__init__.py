"""FastAPI interface package for OptiLab (lazy `app` export to keep CLI startup fast)."""

from __future__ import annotations

from typing import Any

__all__ = ["app"]


def __getattr__(name: str) -> Any:
    if name == "app":
        from optilab.api.server import app

        return app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
