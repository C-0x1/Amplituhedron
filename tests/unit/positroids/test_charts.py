import pytest

from amplituhedron.core.errors import ValidationError
from amplituhedron.positroids.charts import CellChart, chart
from amplituhedron.positroids.from_matrix import cell_of


def test_both_kinds_parameterise_the_cell():
    for values in [(3, 4, 5, 6), (2, 5, 4, 7), (4, 5, 6, 7, 8, 9), (5, 6, 3, 4)]:
        for kind in ("bridge", "le"):
            c = chart(values, kind)
            assert cell_of(c.sample(seed=2)).values == values
            assert c.sample(seed=2) == c.sample(seed=2)
            assert c.symbolic().shape[1] == len(values)


def test_details():
    c = chart((2, 5, 4, 7))
    assert c.dimension == 2 and c.dlog_form_latex().count("wedge") == 1
    assert chart((5, 6, 3, 4)).dlog_form_latex() == "1"
    with pytest.raises(ValidationError):
        c.matrix([1])
    with pytest.raises(ValidationError):
        CellChart(c.cell, "other")
