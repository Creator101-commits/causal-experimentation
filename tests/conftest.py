"""Shared pytest fixtures and CPU-safety settings."""

from __future__ import annotations

import os

# Avoid the macOS libomp spinlock deadlock when LightGBM/XGBoost and
# other OpenMP runtimes share a process on Apple Silicon.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pytest


@pytest.fixture(scope="session")
def rng() -> np.random.Generator:
    return np.random.default_rng(42)
