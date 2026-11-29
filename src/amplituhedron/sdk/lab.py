"""The :class:`Lab` facade: one stable, grouped entry point over the laboratory's engines.

A :class:`Lab` is bound to one set of parameters :math:`(n, k, m)`. Its methods check the shapes
of their inputs, call the engines and return the summaries of :mod:`amplituhedron.sdk.results`,
so that every number arrives with its status.

Examples
--------
>>> lab = Lab(seed=1)
>>> lab
Lab(A(n=6,k=2,m=4), seed=1)
>>> len(Lab(AmplituhedronParams(5, 2, 2)).cells())
131
"""

from __future__ import annotations

import numbers
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from amplituhedron.core.configuration import get_config
from amplituhedron.core.errors import ValidationError
from amplituhedron.core.parameters import AmplituhedronParams
from amplituhedron.core.status import Provenance, Status
from amplituhedron.core.types import ExactMatrix, shape, to_exact
from amplituhedron.experiments.config import ExperimentConfig
from amplituhedron.experiments.runner import ExperimentRecord, ExperimentRunner
from amplituhedron.forms.amplituhedron_full import canonical_function_full
from amplituhedron.forms.amplituhedron_k1 import omega_k1
from amplituhedron.forms.amplituhedron_m2 import omega_m2
from amplituhedron.grassmannian.plucker import plucker_coordinates
from amplituhedron.grassmannian.positivity import positivity_report, violations
from amplituhedron.grassmannian.sampling import PositiveSample, sample_many, sample_positive
from amplituhedron.physics.berends_giele import gluon_amplitude
from amplituhedron.physics.kinematics import Kinematics
from amplituhedron.positroids.affine import AffinePermutation, as_affine
from amplituhedron.positroids.enumeration import enumerate_cells
from amplituhedron.positroids.from_matrix import cell_of
from amplituhedron.research.explain import Explanation, explain_topic
from amplituhedron.research.reports import ReportBuilder, report_from_experiments
from amplituhedron.sdk.results import (
    AmplitudeValue,
    CellSummary,
    FormValue,
    MembershipSummary,
    PositivitySummary,
)
from amplituhedron.tree.external_data import moment_curve_data, random_positive_data
from amplituhedron.tree.mapping import image_point
from amplituhedron.tree.membership import membership_report

if TYPE_CHECKING:
    from amplituhedron.ai.labels import AIResult
    from amplituhedron.viz.dashboard import Dashboard

__all__ = ["Lab"]

_DATA_KINDS = ("moment", "random")


class Lab:
    """A laboratory bound to the parameters :math:`(n, k, m)` of one amplituhedron.

    Parameters
    ----------
    params
        The parameters. The default is :math:`(n, k, m) = (6, 2, 4)`, the physical case.
    seed
        Seed for every random choice the lab makes. ``None`` uses the configured seed.
    precision_digits
        Decimal digits of working precision recorded with experiments. ``None`` uses the
        configured value. It must be at least 15.

    Raises
    ------
    ValidationError
        If an argument has the wrong type or value.

    Examples
    --------
    >>> lab = Lab(AmplituhedronParams(5, 1, 2), seed=3)
    >>> matrix = lab.positive_matrix()
    >>> len(matrix), len(matrix[0])
    (1, 5)
    """

    def __init__(
        self,
        params: AmplituhedronParams | None = None,
        seed: int | None = None,
        precision_digits: int | None = None,
    ) -> None:
        if params is None:
            params = AmplituhedronParams(6, 2, 4)
        if not isinstance(params, AmplituhedronParams):
            raise ValidationError("params must be an AmplituhedronParams")
        config = get_config()
        if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool)):
            raise ValidationError(f"seed must be an integer or None, got {seed!r}")
        if precision_digits is not None and (
            not isinstance(precision_digits, int) or isinstance(precision_digits, bool) or precision_digits < 15
        ):
            raise ValidationError("precision_digits must be an integer of at least 15, or None")
        self.params = params
        self.seed = config.seed if seed is None else seed
        self.precision_digits = config.precision_digits if precision_digits is None else precision_digits

    def __repr__(self) -> str:
        """Short description with the parameters and the seed."""
        return f"Lab({self.params.label}, seed={self.seed})"

    # ------------------------------------------------------------------ input checks

    def _matrix(self, M: Any, rows: int, cols: int, name: str) -> ExactMatrix:
        """Convert *M* to exact form and check that it has the expected shape."""
        B = to_exact(M)
        if shape(B) != (rows, cols):
            raise ValidationError(f"{name} must be a {rows} x {cols} matrix, got {shape(B)}")
        return B

    def _data(self, Z: Any | None) -> ExactMatrix:
        """The external data: the given matrix, or the default moment-curve data."""
        if Z is None:
            return self.external_data()
        return self._matrix(Z, self.params.n, self.params.ambient_dim, "Z")

    # ------------------------------------------------------------------ Grassmannian

    def positive_matrix(self, method: str = "cauchy") -> ExactMatrix:
        """A random totally non-negative :math:`k \\times n` matrix, seeded by the lab.

        Parameters
        ----------
        method
            The sampling method, for example ``"cauchy"`` or ``"moment"``.
        """
        sample = sample_positive(self.params.k, self.params.n, method, self.seed)
        return sample.matrix

    def sample(self, count: int) -> list[PositiveSample]:
        """``count`` independent samples of :math:`\\mathrm{Gr}_{\\geq 0}(k, n)`, reproducible from the seed."""
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise ValidationError("count must be a non-negative integer")
        return sample_many(self.params.k, self.params.n, count, seed=self.seed)

    def positivity(self, C: Any) -> PositivitySummary:
        """Classify :math:`C` by the signs of its maximal minors."""
        B = self._matrix(C, self.params.k, self.params.n, "C")
        report = positivity_report(B)
        flagged = tuple(tuple(I) for I, _ in violations(B))
        return PositivitySummary(
            classification=str(report.value["classification"]),
            shape=(self.params.k, self.params.n),
            num_minors=int(report.value["num_minors"]),
            num_zero=int(report.value["num_zero"]),
            smallest_nonzero_minor=report.value["min_abs_nonzero"],
            violations=flagged,
            provenance=report.provenance,
        )

    def plucker(self, C: Any) -> dict[tuple[int, ...], Any]:
        """The Plücker coordinates of :math:`C`, indexed by increasing subsets."""
        return plucker_coordinates(self._matrix(C, self.params.k, self.params.n, "C"))

    # ------------------------------------------------------------------ positroid cells

    def cell(self, C: Any) -> AffinePermutation:
        """The positroid cell that contains the totally non-negative matrix :math:`C`."""
        return cell_of(self._matrix(C, self.params.k, self.params.n, "C"))

    def cells(self) -> list[AffinePermutation]:
        """All positroid cells of :math:`\\mathrm{Gr}_{\\geq 0}(k, n)`, in a fixed order."""
        return enumerate_cells(self.params.k, self.params.n)

    def cell_summary(self, f: Any) -> CellSummary:
        """The combinatorial data of one cell, given as an affine permutation or as anything ``as_affine`` accepts."""
        cell = as_affine(f)
        return CellSummary(
            one_line=cell.one_line(),
            k=cell.k,
            n=cell.n,
            dimension=cell.dimension(),
            length=cell.length(),
            loops=tuple(cell.loops()),
            coloops=tuple(cell.coloops()),
            provenance=Provenance(
                Status.EXACT,
                "affine permutation statistics (length, loops, coloops, dimension)",
                references=("Postnikov2006",),
            ),
        )

    # ------------------------------------------------------------------ amplituhedron

    def external_data(self, kind: str = "moment") -> ExactMatrix:
        """Positive external data :math:`Z` of size :math:`n \\times (k+m)`.

        Parameters
        ----------
        kind
            ``"moment"`` for points on the moment curve, or ``"random"`` for seeded Cauchy samples.
        """
        if kind not in _DATA_KINDS:
            raise ValidationError(f"kind must be one of {_DATA_KINDS}, got {kind!r}")
        n, d = self.params.n, self.params.ambient_dim
        if kind == "moment":
            return moment_curve_data(range(n), d)
        return random_positive_data(n, d, seed=self.seed)

    def point(self, C: Any, Z: Any | None = None) -> ExactMatrix:
        """The image :math:`Y = CZ` of :math:`C` under the amplituhedron map, checked exactly."""
        B = self._matrix(C, self.params.k, self.params.n, "C")
        return image_point(B, self._data(Z), check=True).value

    def membership(self, Y: Any, Z: Any | None = None) -> MembershipSummary:
        """Decide whether :math:`Y` lies in the interior of :math:`\\mathcal{A}_{n,k,m}`."""
        k, m = self.params.k, self.params.m
        A = self._matrix(Y, k, k + m, "Y")
        report = membership_report(A, self._data(Z), m)
        value = report.value
        return MembershipSummary(
            inside=bool(value["inside"]),
            k=k,
            m=m,
            orientation=int(value["orientation"]),
            flip_count=len(value["flip_sequence"]),
            var=int(value["var"]),
            required_flips=int(value["required_flips"]),
            nonpositive_brackets=tuple(tuple(key) for key in value["nonpositive_boundary_brackets"]),
            provenance=report.provenance,
        )

    def canonical_function(self, Y: Any, Z: Any | None = None) -> FormValue:
        """The canonical function of :math:`\\mathcal{A}_{n,k,m}` at :math:`Y`.

        Three cases are available: :math:`k = 1` (the cyclic polytope, for every :math:`m`),
        :math:`m = 2` (the kermit triangulation), and :math:`n = k + m` (the non-negative Grassmannian).
        Other parameters raise a :class:`~amplituhedron.core.errors.ValidationError`.
        """
        p = self.params
        if p.k == 1 and len(Y) == p.ambient_dim and isinstance(Y[0], numbers.Number):
            Y = [Y]  # a single point given as its coordinates, as omega_k1 accepts it
        Y_rows = self._matrix(Y, p.k, p.ambient_dim, "Y")
        B = self._data(Z)
        label = p.label
        if p.k == 1:
            result = omega_k1(Y_rows[0], B)
            return FormValue("omega_k1", result.value, label, result.provenance)
        if p.n == p.k + p.m:
            value = canonical_function_full(Y_rows, B, p.m)
            provenance = Provenance(
                Status.THEOREM,
                "canonical function of the non-negative Grassmannian",
                assumptions=("Z is square and positive", "Y lies in the interior"),
                references=("ArkaniHamedTrnka2014", "ArkaniHamedBaiLam2017"),
            )
            return FormValue("canonical_function_full", value, label, provenance)
        if p.m == 2:
            result = omega_m2(Y_rows, B)
            return FormValue("omega_m2", result.value, label, result.provenance)
        raise ValidationError(
            f"the canonical function is not available for (n, k, m) = ({p.n}, {p.k}, {p.m}); "
            "it is available for k = 1, for m = 2, and for n = k + m"
        )

    # ------------------------------------------------------------------ physics

    def amplitude(self, kin: Kinematics, helicities: Sequence[int]) -> AmplitudeValue:
        """The exact tree-level gluon amplitude for spinor data *kin* and helicities :math:`\\pm 1`."""
        if not isinstance(kin, Kinematics):
            raise ValidationError("kin must be a Kinematics object")
        hel = tuple(int(h) for h in helicities)
        value = gluon_amplitude(kin, hel)
        provenance = Provenance(
            Status.EXACT,
            "Berends-Giele recursion in exact rational arithmetic",
            assumptions=("momentum conservation holds for kin",),
            references=("BerendsGiele1988",),
        )
        return AmplitudeValue(helicities=hel, value=value, provenance=provenance)

    # ------------------------------------------------------------------ experiments, AI, reports

    def experiment(self, task: str, **parameters: Any) -> ExperimentRecord:
        """Run a registered experiment task with the lab's seed and precision.

        Parameters
        ----------
        task
            The name of a registered task, for example ``"cell_census"``.
        parameters
            The task parameters, passed explicitly; the lab does not guess them.
        """
        config = ExperimentConfig(
            name=f"{self.params.label} {task}",
            task=task,
            parameters=dict(parameters),
            seed=self.seed,
            precision_digits=self.precision_digits,
        ).validate()
        return ExperimentRunner(config).run()

    def explain(self, topic: str) -> Explanation:
        """The definition, example and references of a topic in the laboratory's catalogue."""
        return explain_topic(topic)

    def ask(self, question: str, client: Any | None = None) -> AIResult:
        """Answer a question in words, with the laboratory's tools; the answer is graded.

        Without a *client* the configured provider is used, which is an offline mock when no key is set.
        """
        from amplituhedron.ai.ask import ask_laboratory

        return ask_laboratory(question, client=client)

    def dashboard(self, **options: Any) -> Dashboard:
        """A dashboard for the lab's parameters. Its keyword options are those of ``Dashboard``."""
        from amplituhedron.viz.dashboard import Dashboard

        return Dashboard(k=self.params.k, n=self.params.n, m=self.params.m, **options)

    def report(self, records: Sequence[Any] | Mapping[str, Any], title: str = "Laboratory report") -> ReportBuilder:
        """A report builder with one section per experiment record."""
        items = list(records.values()) if isinstance(records, Mapping) else list(records)
        return report_from_experiments(items, title)

    @classmethod
    def quickstart(cls) -> dict[str, Any]:
        """Run a short tour on :math:`(n, k, m) = (5, 2, 2)` and return the example objects.

        The keys are ``lab``, ``positive_matrix``, ``positivity``, ``point``, ``membership``,
        ``cell``, ``cell_count`` and ``canonical``.
        """
        lab = cls(AmplituhedronParams(5, 2, 2), seed=2026)
        C = lab.positive_matrix()
        Z = lab.external_data()
        Y = lab.point(C, Z)
        return {
            "lab": lab,
            "positive_matrix": C,
            "positivity": lab.positivity(C),
            "point": Y,
            "membership": lab.membership(Y, Z),
            "cell": lab.cell_summary(lab.cell(C)),
            "cell_count": len(lab.cells()),
            "canonical": lab.canonical_function(Y, Z),
        }
