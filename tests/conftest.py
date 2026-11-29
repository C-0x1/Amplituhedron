"""Shared test configuration: headless plotting, deterministic seeds, static rendering."""

import os
import random

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("AMPLITUHEDRON_STATIC", "1")

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def _deterministic_seed():
    random.seed(12345)
    np.random.seed(12345)
    yield


@pytest.fixture
def rng():
    return np.random.default_rng(12345)
