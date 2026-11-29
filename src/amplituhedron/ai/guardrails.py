r"""Verification-first guardrails: every number in assistant output must come from a computation.

The check is mechanical and strict. :func:`numbers_in` lists the numbers a text states;
:func:`supported_numbers` lists the numbers that occur in the arguments and results of the successful
computations recorded as evidence; :func:`check_numeric_claims` returns the stated numbers that have no such
support. :func:`grade` turns this into a :class:`~amplituhedron.ai.labels.Label` and :func:`enforce` applies
it to a result, adding warnings and lowering the label where necessary. A label is never raised.

**Stated numbers.** Integers, decimals (also in scientific notation) and fractions ``p/q``. Signs are not
compared. Notation is not a claim and is skipped: list numbering, labels such as "Step 2" or "Theorem 3.1",
years in citations of the forms ``(Postnikov, 2006)`` and ``Postnikov (2006)``, arXiv identifiers, subscripts
and exponents (``x_{12}``, ``x^2``), offsets attached to a symbol (``n-1``) and digits inside a word
(``Postnikov2006``). Everything else is a claim; when in doubt a number is treated as one.

**Support.** A value supports its exact form, and for a non-integer also its numerator and denominator and
its decimal roundings to 1-12 significant digits. All comparisons use exact rational arithmetic, so ``0.5``,
``1/2`` and ``2/4`` are the same number.

**Limits.** The check is necessary, not sufficient. It does not read prose: a text without numbers passes,
and a supported number may still be attached to the wrong statement. The label says exactly what was
checked.

Examples
--------
>>> evidence = [{"name": "count_cells", "arguments": {"k": 2, "n": 4}, "result": {"ok": True, "result": 33}}]
>>> check_numeric_claims("there are 33 cells and 5 facets", evidence)
['5']
>>> grade("Gr(2, 4) has 33 cells", evidence, []).value
'verified-by-computation'
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from functools import cache
from typing import Any

from amplituhedron.ai.labels import AIResult, Label, weaker_label
from amplituhedron.research.references import load_references
from amplituhedron.research.theorems import load_statements

__all__ = [
    "canonical_number",
    "catalogue_keys",
    "check_numeric_claims",
    "enforce",
    "grade",
    "numbers_in",
    "supported_numbers",
]

__features__ = ("AI15",)

_NUMBER = re.compile(
    r"(?<![\w.])(?:\d+\.\d+(?:[eE][-+]?\d+)?|\d+[eE][-+]?\d+|\d+\s*/\s*\d+|\d+)(?!\w|\.\d)",
)
_YEAR = r"(?:1[7-9]|20)\d{2}[a-z]?"
_NAME = r"[A-Z][A-Za-z'\u2019-]+(?:\s+et\s+al\.?)?"
_LABEL_WORDS = (
    "step|case|item|figure|fig\\.|table|section|sec\\.|eq\\.|equation|theorem|lemma|proposition|corollary"
    "|conjecture|definition|remark|example|chapter|page|pp?\\."
)
_IGNORED = (
    re.compile(r"arXiv:\s*\d{4}\.\d{4,5}(?:v\d+)?", re.IGNORECASE),
    re.compile(r"\b[a-z-]+(?:\.[A-Z]{2})?/\d{7}\b"),
    re.compile(r"\b10\.\d{4,9}/\S+"),
    re.compile(r"(?m)^[ \t]*(?:[-*>][ \t]*)?(?:#+[ \t]*)?\(?\d+[.)](?=\s)"),
    re.compile(rf"\b(?:{_LABEL_WORDS})\s*\d+(?:\.\d+)*", re.IGNORECASE),
    re.compile(rf"{_NAME}\s*[\[(]\s*{_YEAR}\s*[\])]"),
    re.compile(r"[_^]\{[^{}\n]*\}"),
    re.compile(r"\^-?\d+"),
    re.compile(r"(?<!\d[eE])(?<=[A-Za-z)\]}])[-+]\d+(?![\w/.])"),
)
_BRACKETED = re.compile(r"[\[(][^\[\]()\n]*[\])]")
_AUTHOR_YEAR = re.compile(rf"{_NAME},?\s+{_YEAR}(?![\w/])")
_BARE_YEAR = re.compile(rf"(?<![\w.]){_YEAR}(?![\w/])")
_WEAK_STATUSES = frozenset({"numeric", "experimental", "conjectural", "ai-unverified"})
_SIGNIFICANT_DIGITS = 12


def numbers_in(text: str) -> list[str]:
    """The numbers a text states, as written and in order of appearance (repetitions included).

    Fractions are returned without inner spaces. Notation that is not a numerical claim is skipped; see
    the module documentation for the list.

    Examples
    --------
    >>> numbers_in("1. The cell has dimension 4 and the form is 13/18000 at x_2 [Postnikov 2006].")
    ['4', '13/18000']
    >>> numbers_in("The value is about 7.2e-4, see Theorem 3.1 and arXiv:1312.2007.")
    ['7.2e-4']
    """
    masked = _BRACKETED.sub(_without_citation_years, str(text))
    for pattern in _IGNORED:
        masked = pattern.sub(_blank, masked)
    return [re.sub(r"\s+", "", match.group(0)) for match in _NUMBER.finditer(masked)]


def canonical_number(token: str | int | float | Fraction) -> str:
    """The exact value of a number in lowest terms and without sign, as ``"p/q"`` or ``"p"``.

    Raises
    ------
    ValueError
        If the token is not a number, for example ``"1/0"``.

    Examples
    --------
    >>> canonical_number("0.50"), canonical_number("26/36"), canonical_number("7.2e-4"), canonical_number(-33)
    ('1/2', '13/18', '9/12500', '33')
    """
    return str(abs(_exact(token)))


def supported_numbers(evidence: Iterable[Mapping[str, Any]]) -> set[str]:
    """Canonical forms of every number backed by the successful computations in ``evidence``.

    Numbers are collected from the arguments and the results of the computations, including numbers written
    inside strings such as ``"13/18000"``. Failed tool calls and retrieved passages support nothing.

    Examples
    --------
    >>> {"13", "18000", "13/18000"} <= supported_numbers([{"name": "omega", "result": "13/18000"}])
    True
    >>> canonical_number("0.00072") in supported_numbers([{"name": "omega", "result": "13/18000"}])
    True
    """
    supported: set[str] = set()
    for event in _computations(evidence):
        for value in _values(_payload(event)):
            supported.update(_renderings(value))
    return supported


def check_numeric_claims(text: str, evidence: Iterable[Mapping[str, Any]]) -> list[str]:
    """The numbers stated in ``text`` that no computation in ``evidence`` supports.

    Each unsupported number is listed once, as written, in order of first appearance.
    """
    supported = supported_numbers(evidence)
    unsupported: list[str] = []
    for token in numbers_in(text):
        try:
            known = canonical_number(token) in supported
        except ValueError:
            known = False
        if not known and token not in unsupported:
            unsupported.append(token)
    return unsupported


@cache
def catalogue_keys() -> frozenset[str]:
    """The keys that are valid citations by default: reference keys and statement identifiers.

    Examples
    --------
    >>> "Postnikov2006" in catalogue_keys(), "def.positroid-cell" in catalogue_keys()
    (True, True)
    """
    references = {reference.key for reference in load_references()}
    return frozenset(references | {statement.id for statement in load_statements()})


def grade(
    text: str,
    evidence: Sequence[Mapping[str, Any]],
    citations: Sequence[str],
    known_keys: Collection[str] | None = None,
) -> Label:
    """The strongest label that the evidence and the citations justify for ``text``.

    ``VERIFIED``
        There is at least one successful computation, every stated number is supported and no citation
        is unknown.
    ``CITED``
        There is no computation, there is at least one citation and every citation is a known key.
    ``UNVERIFIED``
        Everything else; in particular any text that cites an unknown key.

    Parameters
    ----------
    text
        The assistant output.
    evidence
        Tool events and other records; see :class:`~amplituhedron.ai.labels.AIResult`.
    citations
        The keys the text cites.
    known_keys
        The keys that count as valid. ``None`` means the keys of the reference database and the
        identifiers of the statement catalogue.
    """
    if _unknown(citations, known_keys):
        return Label.UNVERIFIED
    if any(True for _ in _computations(evidence)):
        return Label.UNVERIFIED if check_numeric_claims(text, evidence) else Label.VERIFIED
    return Label.CITED if citations else Label.UNVERIFIED


def enforce(result: AIResult, known_keys: Collection[str] | None = None) -> AIResult:
    """Return a copy of ``result`` with guardrail warnings added and its label lowered where necessary.

    The new label is the weaker of the current label and :func:`grade`; it is never stronger than before.
    Warnings name the numbers without supporting computation, unknown citations, failed tool calls and
    evidence whose own status is weaker than exact. Applying the function twice changes nothing.
    """
    warnings = list(result.warnings)

    def warn(message: str) -> None:
        if message not in warnings:
            warnings.append(message)

    unsupported = check_numeric_claims(result.text, result.evidence)
    if unsupported:
        warn("numbers without supporting computation: " + ", ".join(unsupported))
    for key in _unknown(result.citations, known_keys):
        warn(f"unknown citation: {key}")
    for event in result.evidence:
        outcome = event.get("result")
        if not isinstance(outcome, Mapping) or "ok" not in outcome:
            continue
        name = event.get("name", "tool")
        if not outcome["ok"]:
            warn(f"tool call failed: {name}: {outcome.get('message', outcome.get('error', 'error'))}")
        elif outcome.get("status") in _WEAK_STATUSES:
            warn(f"evidence from {name} has status {outcome['status']}")
    graded = grade(result.text, result.evidence, result.citations, known_keys)
    return dataclasses.replace(result, label=weaker_label(result.label, graded), warnings=warnings)


def _blank(match: re.Match[str]) -> str:
    return " " * len(match.group(0))


def _without_citation_years(match: re.Match[str]) -> str:
    """Blank the years of a bracketed author-year citation such as ``(Postnikov, 2006)``."""
    group = match.group(0)
    return _BARE_YEAR.sub(_blank, group) if _AUTHOR_YEAR.search(group) else group


def _unknown(citations: Iterable[str], known_keys: Collection[str] | None) -> list[str]:
    known = catalogue_keys() if known_keys is None else known_keys
    return [key for key in dict.fromkeys(citations) if key not in known]


def _computations(evidence: Iterable[Mapping[str, Any]]) -> Iterator[Mapping[str, Any]]:
    """The evidence records that are successful computations."""
    for event in evidence:
        if not isinstance(event, Mapping) or event.get("kind", "tool") != "tool":
            continue
        outcome = event.get("result")
        if isinstance(outcome, Mapping) and "ok" in outcome and not outcome["ok"]:
            continue
        yield event


def _payload(event: Mapping[str, Any]) -> list[Any]:
    """The parts of a computation record that carry its numbers."""
    outcome = event.get("result")
    if isinstance(outcome, Mapping) and "ok" in outcome:
        outcome = outcome.get("result")
    if "result" in event or "arguments" in event:
        return [event.get("arguments"), outcome]
    return [value for key, value in event.items() if key not in ("name", "kind")]


def _values(node: Any) -> Iterator[Fraction]:
    """Every number inside nested data, including numbers written in strings."""
    if isinstance(node, bool) or node is None:
        return
    if isinstance(node, int | float | Fraction):
        try:
            yield _exact(node)
        except ValueError:
            return
    elif isinstance(node, str):
        for match in _NUMBER.finditer(node):
            try:
                value = _exact(match.group(0))
            except ValueError:
                continue
            yield value
            if "/" in match.group(0):
                numerator, denominator = re.sub(r"\s+", "", match.group(0)).split("/")
                yield Fraction(int(numerator))
                yield Fraction(int(denominator))
    elif isinstance(node, Mapping):
        for value in node.values():
            yield from _values(value)
    elif isinstance(node, Iterable):
        for value in node:
            yield from _values(value)


def _exact(token: str | int | float | Fraction) -> Fraction:
    """The exact rational value of a token; floats are read through their shortest decimal form."""
    if isinstance(token, bool):
        raise ValueError("a boolean is not a number")
    if isinstance(token, Fraction | int):
        return Fraction(token)
    text = re.sub(r"\s+", "", str(token))
    parts = text.split("/")
    try:
        if len(parts) == 2:
            return Fraction(int(parts[0]), int(parts[1]))
        value = Decimal(text) if len(parts) == 1 else Decimal("nan")
    except (InvalidOperation, ValueError, ZeroDivisionError) as exc:
        raise ValueError(f"{token!r} is not a number") from exc
    if not value.is_finite():
        raise ValueError(f"{token!r} is not a finite number")
    return Fraction(value)


def _renderings(value: Fraction) -> set[str]:
    """Canonical forms of a value, of its numerator and denominator and of its decimal roundings."""
    value = abs(value)
    forms = {str(value)}
    if value.denominator == 1:
        return forms
    forms.update({str(value.numerator), str(value.denominator)})
    exponent = 0
    while Fraction(10) ** (exponent + 1) <= value:
        exponent += 1
    while Fraction(10) ** exponent > value:
        exponent -= 1
    for digits in range(1, _SIGNIFICANT_DIGITS + 1):
        quantum = Fraction(10) ** (exponent - digits + 1)
        scaled = value / quantum
        floor = scaled.numerator // scaled.denominator
        for rounded in (floor, floor + 1 if scaled - floor >= Fraction(1, 2) else floor, round(scaled)):
            forms.add(str(rounded * quantum))
    return forms
