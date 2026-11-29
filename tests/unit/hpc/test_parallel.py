import numpy as np
import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.hpc.parallel import default_workers, parallel_map


def seeded_task(item, seed):
    rng = np.random.default_rng(seed)
    return float(item) + float(rng.random())


def failing_task(item):
    if item == 3:
        raise ZeroDivisionError("task three fails")
    return item


def square(item):
    return item * item


def test_serial_and_thread_backends_agree_on_seeded_tasks():
    items = list(range(12))
    seeds = [100 + i for i in items]
    serial = parallel_map(seeded_task, items, seeds=seeds, backend="serial")
    threaded = parallel_map(seeded_task, items, workers=3, seeds=seeds, backend="thread")
    assert serial == threaded
    assert serial == parallel_map(seeded_task, items, seeds=seeds, backend="serial")


def test_process_backend_preserves_order():
    assert parallel_map(square, range(8), workers=2, backend="process") == [i * i for i in range(8)]


def test_exceptions_propagate_from_every_backend():
    for backend in ("serial", "thread"):
        with pytest.raises(ZeroDivisionError):
            parallel_map(failing_task, range(5), workers=2, backend=backend)


def test_validation_of_arguments():
    with pytest.raises(ValidationError):
        parallel_map(square, [1], backend="gpu")
    with pytest.raises(ValidationError):
        parallel_map(seeded_task, [1, 2], seeds=[1], backend="serial")
    with pytest.raises(ValidationError):
        parallel_map(square, [1], workers=0)
    assert parallel_map(square, [], backend="thread") == []


def test_default_workers_is_positive():
    assert default_workers() >= 1
