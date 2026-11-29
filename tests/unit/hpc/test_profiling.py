import numpy as np
import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.hpc.profiling import (
    ProfileRecord,
    fit_exponent,
    memory_of,
    profile,
    profile_report,
    scaling_study,
)


def test_profile_records_positive_time_and_peak_memory():
    with profile() as record:
        buffer = np.ones(1_000_000)
        total = float(buffer.sum())
    assert total == 1_000_000
    assert isinstance(record, ProfileRecord)
    assert record.wall_seconds > 0
    assert record.peak_bytes > 1_000_000


def test_profile_keeps_outer_tracing_running():
    import tracemalloc

    tracemalloc.start()
    try:
        with profile():
            _ = [0] * 100
        assert tracemalloc.is_tracing()
    finally:
        tracemalloc.stop()


def test_fit_exponent_recovers_quadratic_scaling():
    sizes = [10, 20, 40, 80]
    times = [n**2 * (1.0 + 0.01 * i) for i, n in enumerate(sizes)]
    assert abs(fit_exponent(sizes, times) - 2) < 0.05
    with pytest.raises(ValidationError):
        fit_exponent([10], [1.0])


def test_scaling_study_and_report():
    rows = scaling_study(lambda n: np.zeros(n * 1000), [1, 2, 4], repeats=2)
    assert [row["size"] for row in rows] == [1, 2, 4]
    assert all(row["seconds"] >= 0 and row["peak_bytes"] > 0 for row in rows)
    text = profile_report(rows)
    assert text.splitlines()[0].startswith("size")
    assert len(text.splitlines()) == 4
    with pytest.raises(ValidationError):
        scaling_study(lambda n: n, [1], repeats=0)


def test_memory_of_arrays_and_objects():
    assert memory_of(np.zeros(10)) == 80
    from scipy import sparse

    matrix = sparse.csr_matrix(np.eye(3))
    assert memory_of(matrix) == matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
    assert memory_of([1, 2, 3]) > 0
