"""Tests of the Lab facade: grouped methods, input checks and the package-level name."""

from __future__ import annotations

import json
from fractions import Fraction

import pytest

from amplituhedron.ai.labels import AIResult, Label
from amplituhedron.core.errors import ValidationError
from amplituhedron.core.parameters import AmplituhedronParams
from amplituhedron.core.serialization import from_jsonable, to_jsonable
from amplituhedron.core.status import Status
from amplituhedron.experiments.runner import ExperimentRecord
from amplituhedron.grassmannian.sampling import PositiveSample
from amplituhedron.physics.kinematics import four_point_example
from amplituhedron.positroids.affine import AffinePermutation
from amplituhedron.positroids.enumeration import count_cells
from amplituhedron.research.explain import Explanation
from amplituhedron.research.reports import ReportBuilder
from amplituhedron.sdk.lab import Lab
from amplituhedron.sdk.results import (
    AmplitudeValue,
    CellSummary,
    FormValue,
    MembershipSummary,
    PositivitySummary,
)
from amplituhedron.tree.external_data import moment_curve_data


def _lab(n: int = 5, k: int = 2, m: int = 2, seed: int = 4) -> Lab:
    return Lab(AmplituhedronParams(n, k, m), seed=seed)


def test_positivity_gives_a_positivity_summary():
    lab = _lab()
    C = lab.positive_matrix()
    summary = lab.positivity(C)
    assert isinstance(summary, PositivitySummary)
    assert summary.classification == "totally-positive"
    assert summary.shape == (2, 5)
    assert summary.num_minors == 10 and summary.num_zero == 0
    assert summary.violations == ()
    assert summary.smallest_nonzero_minor > 0


def test_positivity_rejects_a_matrix_of_the_wrong_shape():
    with pytest.raises(ValidationError, match="2 x 5"):
        _lab().positivity([[1, 0, 0, 0]])


def test_cells_are_the_131_positroid_cells_of_gr_2_5():
    lab = _lab()
    cells = lab.cells()
    assert len(cells) == 131 == count_cells(2, 5)
    assert all(isinstance(cell, AffinePermutation) for cell in cells)


def test_cell_of_a_sample_is_summarised_with_its_dimension():
    lab = _lab()
    summary = lab.cell_summary(lab.cell(lab.positive_matrix()))
    assert isinstance(summary, CellSummary)
    assert summary.k == 2 and summary.n == 5
    assert 0 <= summary.dimension <= 6
    assert summary.provenance.status is Status.EXACT


def test_cell_summary_accepts_an_affine_permutation():
    top = AffinePermutation.top_cell(2, 5)
    summary = _lab().cell_summary(top)
    assert summary.dimension == 6
    assert summary.one_line == tuple(top.one_line())


def test_membership_of_a_sampled_point_is_inside_with_status_theorem():
    lab = _lab()
    C = lab.positive_matrix()
    Z = lab.external_data()
    Y = lab.point(C, Z)
    summary = lab.membership(Y, Z)
    assert isinstance(summary, MembershipSummary)
    assert summary.inside is True
    assert summary.provenance.status is Status.THEOREM
    assert summary.required_flips == 2 and summary.nonpositive_brackets == ()


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_membership_of_a_reversed_point_is_outside(seed):
    lab = _lab(seed=seed)
    C = lab.positive_matrix()
    Z = lab.external_data()
    Y = lab.point(C, Z)
    outside = lab.membership([row[::-1] for row in Y], Z)
    assert outside.inside is False
    assert outside.provenance.status is Status.THEOREM


def test_canonical_function_of_the_pentagon_is_13_over_18000():
    lab = Lab(AmplituhedronParams(5, 1, 2), seed=3)
    Z = moment_curve_data(range(5), 3)
    for Y in ([[15, 40, 130]], [15, 40, 130]):
        value = lab.canonical_function(Y, Z)
        assert isinstance(value, FormValue)
        assert value.form == "omega_k1"
        assert value.value == Fraction(13, 18000)
        assert value.provenance.status is Status.THEOREM
        assert value.label == "A(n=5,k=1,m=2)"


def test_canonical_function_for_m2_uses_the_kermit_triangulation():
    lab = _lab()
    C = lab.positive_matrix()
    Z = lab.external_data()
    value = lab.canonical_function(lab.point(C, Z), Z)
    assert value.form == "omega_m2"
    assert value.value > 0
    assert value.provenance.status is Status.THEOREM


def test_canonical_function_for_n_equal_k_plus_m_uses_the_grassmannian_form():
    lab = Lab(AmplituhedronParams(4, 2, 2), seed=2)
    Z = lab.external_data()
    value = lab.canonical_function(lab.point(lab.positive_matrix(), Z), Z)
    assert value.form == "canonical_function_full"
    assert value.value > 0


def test_canonical_function_outside_the_available_cases_raises_a_clear_error():
    lab = Lab(AmplituhedronParams(7, 2, 4), seed=5)
    Z = lab.external_data()
    Y = lab.point(lab.positive_matrix(), Z)
    with pytest.raises(ValidationError, match="not available for \\(n, k, m\\) = \\(7, 2, 4\\)"):
        lab.canonical_function(Y, Z)


def test_sample_is_reproducible_from_the_seed():
    first = [s.matrix for s in _lab(seed=11).sample(2)]
    second = [s.matrix for s in _lab(seed=11).sample(2)]
    assert first == second
    assert all(isinstance(s, PositiveSample) for s in _lab(seed=11).sample(2))


def test_sample_count_zero_is_empty_and_negative_is_rejected():
    assert _lab().sample(0) == []
    with pytest.raises(ValidationError):
        _lab().sample(-1)


def test_point_and_external_data_have_the_declared_shapes():
    lab = _lab()
    Z = lab.external_data()
    assert (len(Z), len(Z[0])) == (5, 4)
    assert len(lab.external_data(kind="random")) == 5
    Y = lab.point(lab.positive_matrix(), Z)
    assert (len(Y), len(Y[0])) == (2, 4)


def test_external_data_rejects_an_unknown_kind():
    with pytest.raises(ValidationError, match="kind must be one of"):
        _lab().external_data(kind="unknown")


def test_plucker_coordinates_of_a_positive_matrix_are_positive():
    lab = _lab()
    plucker = lab.plucker(lab.positive_matrix())
    assert len(plucker) == 10
    assert all(value > 0 for value in plucker.values())


def test_amplitude_gives_the_exact_four_point_value():
    value = _lab().amplitude(four_point_example(), (1, 1, -1, -1))
    assert isinstance(value, AmplitudeValue)
    assert value.value == Fraction(-1, 6)
    assert value.provenance.status is Status.EXACT
    assert json.loads(json.dumps(to_jsonable(value.to_dict())))["value"] == {"$frac": "-1/6"}


def test_amplitude_rejects_wrong_inputs():
    with pytest.raises(ValidationError, match="Kinematics"):
        _lab().amplitude([[1, 0]], (1, 1, -1, -1))
    with pytest.raises(ValidationError):
        _lab().amplitude(four_point_example(), (1, 1, -1))


def test_experiment_runs_with_the_lab_seed_and_precision():
    lab = Lab(AmplituhedronParams(5, 2, 2), seed=9, precision_digits=30)
    record = lab.experiment("cell_census", k=2, n=5)
    assert isinstance(record, ExperimentRecord)
    assert record.config.seed == 9
    assert record.config.precision_digits == 30
    assert record.outputs["total"] == 131


def test_experiment_with_an_unknown_task_is_rejected():
    with pytest.raises(ValidationError):
        _lab().experiment("no_such_task")


def test_explain_returns_the_catalogue_entry():
    explanation = _lab().explain("Le diagram")
    assert isinstance(explanation, Explanation)
    assert explanation.topic == "le-diagram"


def test_ask_uses_the_offline_client_without_a_key():
    result = _lab().ask("How many cells does Gr(2, 5) have?")
    assert isinstance(result, AIResult)
    assert result.label is Label.UNVERIFIED


def test_report_builds_one_section_per_record():
    lab = _lab()
    record = lab.experiment("cell_census", k=2, n=5)
    report = lab.report([record], title="Census check")
    assert isinstance(report, ReportBuilder)
    assert "# Census check" in report.render_markdown()


def test_dashboard_uses_the_lab_parameters():
    pytest.importorskip("ipywidgets")
    dashboard = _lab().dashboard(auto_refresh=False)
    assert repr(dashboard) == "Dashboard(n=5, k=2, m=2, view='cloud')"


def test_quickstart_returns_the_example_objects():
    tour = Lab.quickstart()
    assert set(tour) == {
        "lab",
        "positive_matrix",
        "positivity",
        "point",
        "membership",
        "cell",
        "cell_count",
        "canonical",
    }
    assert isinstance(tour["lab"], Lab)
    assert isinstance(tour["positivity"], PositivitySummary)
    assert isinstance(tour["membership"], MembershipSummary)
    assert isinstance(tour["canonical"], FormValue)
    assert tour["cell_count"] == 131
    assert tour["membership"].inside is True


def test_summaries_from_the_lab_serialise_with_to_jsonable():
    lab = _lab()
    C = lab.positive_matrix()
    Z = lab.external_data()
    for summary in (lab.positivity(C), lab.membership(lab.point(C, Z), Z)):
        text = json.dumps(to_jsonable(summary.to_dict()))
        assert from_jsonable(json.loads(text))["provenance"]["status"] == summary.provenance.status.value


def test_default_parameters_are_the_physical_case():
    lab = Lab()
    assert lab.params == AmplituhedronParams(6, 2, 4)
    assert repr(lab) == f"Lab(A(n=6,k=2,m=4), seed={lab.seed})"


def test_constructor_rejects_bad_arguments():
    with pytest.raises(ValidationError, match="AmplituhedronParams"):
        Lab(params=(5, 2, 2))  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="seed"):
        Lab(seed="7")  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="precision_digits"):
        Lab(precision_digits=10)


def test_point_checks_the_shape_of_z():
    lab = _lab()
    with pytest.raises(ValidationError, match="Z must be a 5 x 4 matrix"):
        lab.point(lab.positive_matrix(), [[1, 2], [3, 4]])


def test_package_namespace_exports_lab():
    import amplituhedron

    assert amplituhedron.Lab is Lab
