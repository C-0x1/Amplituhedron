"""Explanations: a definition, a runnable example and references for the core topics of the library.

Each topic gives its definition from the theorem catalogue where the catalogue has one, and otherwise a short
standard definition written here with references from the reference database. :func:`run_example` executes
the example in a fresh namespace and returns what it printed, so every example is checked by the test suite.

Examples
--------
>>> print(run_example("positroid cell"))
[6, 12, 10, 4, 1]
>>> explain_topic("sign flips").references
('ArkaniHamedThomasTrnka2018',)
"""

from __future__ import annotations

import contextlib
import io
from dataclasses import dataclass
from typing import Any

from amplituhedron.core.errors import ValidationError
from amplituhedron.research.citations import format_reference
from amplituhedron.research.references import get_reference
from amplituhedron.research.theorems import get_statement

__all__ = ["Explanation", "explain_topic", "list_topics", "run_example"]
__features__ = ("R52",)


@dataclass(frozen=True)
class Explanation:
    """The explanation of one topic.

    Parameters
    ----------
    topic:
        The topic name, as listed by :func:`list_topics`.
    definition:
        The definition or statement in words.
    source:
        Where the definition comes from: a catalogue identifier, or ``"this module"``.
    example:
        Python source that runs with the library installed; :func:`run_example` executes it.
    references:
        Reference-database keys for the topic.
    """

    topic: str
    definition: str
    source: str
    example: str
    references: tuple[str, ...]

    def formatted_references(self) -> list[str]:
        """Each reference as an APA-like line."""
        return [format_reference(get_reference(key)) for key in self.references]

    def _repr_markdown_(self) -> str:
        lines = [
            f"### {self.topic.title()}",
            "",
            f"> {self.definition}",
            "",
            f"*Definition source: {self.source}.*",
            "",
            "```python",
            self.example,
            "```",
            "",
        ]
        lines += [f"- {line}" for line in self.formatted_references()]
        return "\n".join(lines) + "\n"


def _catalogue(identifier: str) -> str:
    return get_statement(identifier).statement


_TOPICS: dict[str, dict[str, Any]] = {
    "plucker coordinates": {
        "definition": (
            "The Plucker coordinates of a k x n matrix C are its maximal minors, one for each k-subset I "
            "of the columns, written Delta_I(C)."
        ),
        "source": "this module",
        "example": (
            "from amplituhedron.grassmannian.plucker import plucker_coordinates\n"
            "from amplituhedron.grassmannian.sampling import sample_positive\n"
            'C = sample_positive(2, 4, "cauchy", 1).matrix\n'
            'print(len(plucker_coordinates(C)), "maximal minors")'
        ),
        "references": ("Postnikov2006",),
    },
    "positroid cell": {
        "definition": None,
        "catalogue": "def.positroid-cell",
        "example": ("from amplituhedron.positroids.enumeration import f_vector\nprint(f_vector(2, 4))"),
        "references": ("Postnikov2006",),
    },
    "grassmann necklace": {
        "definition": None,
        "catalogue": "def.necklace",
        "example": (
            "from amplituhedron.positroids.enumeration import enumerate_cells\n"
            "from amplituhedron.positroids.necklace import necklace_from_affine\n"
            "neck = necklace_from_affine(enumerate_cells(2, 4)[0])\n"
            'print(len(neck), "entries")'
        ),
        "references": ("Postnikov2006",),
    },
    "le-diagram": {
        "definition": (
            "A Le-diagram is a Young diagram of shape k by (n-k) filled with zeros and pluses so that no "
            "zero lies to the left of and above a plus; it labels a positroid cell."
        ),
        "source": "this module",
        "example": (
            "from amplituhedron.positroids.le_diagram import enumerate_le_diagrams\n"
            'print(len(enumerate_le_diagrams(2, 4)), "Le-diagrams")'
        ),
        "references": ("Postnikov2006",),
    },
    "amplituhedron": {
        "definition": None,
        "catalogue": "def.amplituhedron",
        "example": (
            "from amplituhedron.tree.membership import in_interior\n"
            "Z = [[1, t, t**2, t**3] for t in range(5)]\n"
            "Y = [[-5, -20, -70, -254], [10, 30, 100, 354]]\n"
            "print(in_interior(Y, Z, 2))"
        ),
        "references": ("ArkaniHamedTrnka2014",),
    },
    "sign flips": {
        "definition": None,
        "catalogue": "thm.signflip-m2",
        "example": (
            "from amplituhedron.tree.membership import flip_sequence\n"
            "from amplituhedron.tree.sign_variation import sign_pattern\n"
            "Z = [[1, t, t**2, t**3] for t in range(5)]\n"
            "Y = [[-5, -20, -70, -254], [10, 30, 100, 354]]\n"
            "print(sign_pattern(flip_sequence(Y, Z, 2)))"
        ),
        "references": ("ArkaniHamedThomasTrnka2018",),
    },
    "canonical form": {
        "definition": None,
        "catalogue": "def.canonical-form",
        "example": (
            "from amplituhedron.forms.polytope import canonical_function\n"
            "print(canonical_function((15, 40, 130), [[1, t, t * t] for t in range(5)]))"
        ),
        "references": ("ArkaniHamedEtAl2016",),
    },
    "r-invariant": {
        "definition": (
            "The R-invariant [a, b, c, d, e] is a rational function of a point Y and five-component "
            "bosonised twistors; it is antisymmetric in its five labels and builds NMHV tree amplitudes."
        ),
        "source": "this module",
        "example": (
            "from amplituhedron.physics.r_invariants import r_invariant\n"
            "Z = [[1, t, t * t, t**3, t**4] for t in range(1, 6)]\n"
            "print(r_invariant([1, 0, 0, 0, 0], Z, 1, 2, 3, 4, 5))"
        ),
        "references": ("MasonSkinner2009", "ArkaniHamedTrnka2014"),
    },
    "momentum twistor": {
        "definition": (
            "A momentum twistor is a four-component vector Z_i = (lambda_i, mu_i) attached to each "
            "particle; any n of them with non-vanishing <i i+1> encode momentum-conserving null momenta. "
            "Positive kinematics asks, in addition, that all ordered four-brackets are positive."
        ),
        "source": "this module",
        "example": (
            "from amplituhedron.physics.momentum_twistors import positive_twistors\n"
            "Z = positive_twistors(5)\n"
            'print(len(Z), "rows of length", len(Z[0]))'
        ),
        "references": ("Hodges2013",),
    },
    "cluster mutation": {
        "definition": (
            "Mutation at a mutable vertex v of a quiver reverses the arrows at v, adds an arrow from each "
            "tail of an incoming arrow to each head of an outgoing one, and cancels two-cycles."
        ),
        "source": "this module",
        "example": (
            "from amplituhedron.cluster.quiver import Quiver\n"
            'q = Quiver.from_arrows(["a", "b", "c"], [("a", "b"), ("b", "c")])\n'
            'print(q.mutate("b").arrows())'
        ),
        "references": ("FominZelevinsky2002",),
    },
}


def _normal(topic: str) -> str:
    return " ".join(topic.lower().replace("-", " ").replace("_", " ").split())


_BY_KEY = {_normal(name): name for name in _TOPICS}


def list_topics() -> tuple[str, ...]:
    """The topic names that :func:`explain_topic` understands, in a fixed order."""
    return tuple(_TOPICS)


def explain_topic(topic: str) -> Explanation:
    """The definition, example and references for a topic. Matching ignores case, hyphens and underscores.

    Raises
    ------
    ValidationError
        If the topic is not one of :func:`list_topics`.

    Examples
    --------
    >>> explain_topic("Le diagram").topic
    'le-diagram'
    """
    key = _normal(topic)
    if key not in _BY_KEY:
        raise ValidationError(f"unknown topic {topic!r}; known topics: {', '.join(list_topics())}")
    name = _BY_KEY[key]
    entry = _TOPICS[name]
    if "catalogue" in entry:
        definition, source = _catalogue(entry["catalogue"]), entry["catalogue"]
    else:
        definition, source = entry["definition"], "this module"
    return Explanation(
        topic=name,
        definition=definition,
        source=source,
        example=entry["example"],
        references=tuple(entry["references"]),
    )


def run_example(topic: str) -> str:
    """Run a topic's example in a fresh namespace and return what it printed.

    Raises
    ------
    ValidationError
        If the topic is unknown.
    """
    example = explain_topic(topic).example
    namespace: dict[str, Any] = {"__name__": "__explain__"}
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        exec(compile(example, f"<example: {topic}>", "exec"), namespace)
    return buffer.getvalue().strip()
