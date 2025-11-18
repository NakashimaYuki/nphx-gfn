"""Top-level package exports for npx_gfn."""

from __future__ import annotations

from importlib import metadata


def _detect_version() -> str:
    """Return the installed package version or ``0.0.0`` when missing.

    Returns:
        str: Resolved semantic version.
    """
    try:
        return metadata.version("npx-gfn")
    except metadata.PackageNotFoundError:
        return "0.0.0"


__version__ = _detect_version()
__all__ = ["__version__", "_detect_version"]
