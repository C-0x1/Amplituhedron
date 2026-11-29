import numpy as np
import pytest

from amplituhedron.core.errors import OptionalDependencyError, ValidationError
from amplituhedron.hpc.jax_backend import benchmark_backends, jax_available, minors_jax, select_backend


def test_jax_kernel_works_or_reports_missing_dependency():
    C = [[1, 0, 1], [0, 1, 2]]
    if jax_available():
        pytest.importorskip("jax")
        values = np.asarray(minors_jax(C))
        assert np.allclose(np.sort(values), np.sort([1.0, 2.0, -1.0]), atol=1e-5)
    else:
        with pytest.raises(OptionalDependencyError):
            minors_jax(C)


def test_benchmark_reports_numpy_timing_and_recommendation():
    report = benchmark_backends(2, 4, 16, repeats=1)
    assert report["timings"]["numpy"] > 0
    assert report["recommended"] in {"numpy", "jax"}
    assert "jax_available" in report
    if not report["jax_available"]:
        assert report["recommended"] == "numpy"


def test_select_backend_and_validation():
    assert select_backend(2, 4, 8) in {"numpy", "jax"}
    with pytest.raises(ValidationError):
        benchmark_backends(5, 4, 8)
