import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.core.status import Status
from amplituhedron.positroids.affine import AffinePermutation
from amplituhedron.tree.external_data import moment_curve_data, random_positive_data
from amplituhedron.tree.invariants import triangulation_size
from amplituhedron.tree.tilings import Tiling, kermit_tiling, validate_tiling


def test_kermit_tiling_covers_without_overlaps():
    tiling = kermit_tiling(6, 2)
    assert len(tiling.cells) == triangulation_size(6, 2, 2) == 6 and tiling.name == "kermit"
    for Z in (moment_curve_data(range(1, 7), 4), random_positive_data(6, 4, seed=3)):
        result = validate_tiling(tiling, Z, samples=200, seed=0)
        report = result.value
        assert result.status is Status.NUMERIC and report["samples"] == 200
        assert report["coverage"] == 1.0 and report["overlaps"] == 0.0 and report["full_dimensional"]
        assert sum(report["hits_per_cell"]) == 200 and report["method"] == "wide"
    spread = validate_tiling(tiling, moment_curve_data(range(1, 7), 4), samples=200).value["hits_per_cell"]
    assert min(spread) > 0


def test_removing_a_cell_is_detected():
    tiling = kermit_tiling(6, 2)
    Z = moment_curve_data(range(1, 7), 4)
    smaller = tiling.without(0)
    assert len(smaller.cells) == 5 and smaller.keys == tiling.keys[1:]
    report = validate_tiling(smaller, Z, samples=200).value
    assert report["coverage"] < 1.0 and report["overlaps"] == 0.0
    full = validate_tiling(tiling, Z, samples=200).value["hits_per_cell"]
    assert report["coverage"] == (200 - full[0]) / 200
    pentagon = moment_curve_data(range(1, 6), 3)
    on_a_wall = validate_tiling(kermit_tiling(5, 1), pentagon, samples=5, method="moment")
    assert on_a_wall.value["coverage"] == 0.0


def test_duplicated_cell_is_detected():
    tiling = kermit_tiling(5, 1)
    cells, keys = tiling.cells + tiling.cells[:1], tiling.keys + tiling.keys[:1]
    doubled = Tiling(cells, tiling.params, "doubled", keys, tiling.locate)
    report = validate_tiling(doubled, moment_curve_data(range(1, 6), 3), samples=60).value
    assert report["coverage"] == 1.0 and report["overlaps"] == report["hits_per_cell"][0] / 60 > 0.0


def test_larger_case_and_errors():
    report = validate_tiling(kermit_tiling(7, 3), moment_curve_data(range(1, 8), 5), samples=40).value
    assert report["num_cells"] == 10 and report["coverage"] == 1.0 and report["overlaps"] == 0.0
    top = AffinePermutation.top_cell(2, 5)
    plain = Tiling((top,), kermit_tiling(5, 2).params)
    assert plain.keys == (top,)
    with pytest.raises(ValidationError):
        validate_tiling(plain, moment_curve_data(range(1, 6), 4))
    with pytest.raises(ValidationError):
        Tiling((top,), plain.params, keys=(1, 2))
    data = moment_curve_data(range(1, 6), 4)
    lower = validate_tiling(plain, data, samples=5, locate=lambda Y, Z, key: True).value
    assert lower["coverage"] == 1.0 and lower["image_dimensions"] == [4]
