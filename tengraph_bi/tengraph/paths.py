"""Shared filesystem paths for TenGraph-generated artifacts."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Mapping, Optional, Union


TENGRAPH_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE_ROOT = TENGRAPH_ROOT / "results" / "cache"


def resolve_cache_root(
    cli_value: Optional[Union[str, Path]] = None,
    environ: Optional[Mapping[str, str]] = None,
) -> Path:
    """Resolve the shared cache root relative to the TenGraph package root."""
    environment = os.environ if environ is None else environ
    selected = cli_value
    if selected is None:
        selected = environment.get("TENGRAPH_CACHE_ROOT") or None

    path = Path(selected) if selected is not None else DEFAULT_CACHE_ROOT
    if not path.is_absolute():
        path = TENGRAPH_ROOT / path
    return path.resolve()
