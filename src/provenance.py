"""Fingerprint of everything that shapes a fitted model: data, pipeline code and library version."""

from __future__ import annotations

import hashlib
from pathlib import Path

import sklearn

from src import config
from src.prepare import CLEAN_TABLE

PIPELINE_CODE = ("features.py", "modelling.py")


def fingerprint() -> dict[str, str]:
    """Describe the current state. Two equal fingerprints mean that the same model is fitted."""
    code = {name: sha256(config.PROJECT_ROOT / "src" / name) for name in PIPELINE_CODE}
    return {CLEAN_TABLE.name: sha256(CLEAN_TABLE), **code, "scikit-learn": sklearn.__version__}


def sha256(path: Path) -> str:
    """Hash a text file with Unix line ends, so that the result does not depend on the system."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
