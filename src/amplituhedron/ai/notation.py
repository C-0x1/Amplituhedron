"""Conversions between the notations of positroid cells: computed exactly, explained by the model.

The six notations are the window of a bounded affine permutation (``"affine"``), its underlying permutation
in one-based and zero-based form (``"one-based"``, ``"zero-based"``), the decorated permutation that keeps the
coloops (``"decorated"``), the necklace of bases (``"necklace"``) and the Le-diagram (``"le"``). Every
conversion goes through :class:`~amplituhedron.positroids.affine.AffinePermutation`, so each conversion is the
one the laboratory already uses. The model never converts anything; it explains the converted object, which is
recorded as evidence.

Examples
--------
>>> from amplituhedron.ai.mock import mock_client
>>> result = translate_notation([2, 1, 4, 3], "one-based", "affine", client=mock_client(["Shifted by n."]))
>>> result.evidence[-1]["result"]
[2, 5, 4, 7]
>>> [row["notation"] for row in convention_table()]
['affine', 'decorated', 'necklace', 'le', 'zero-based', 'one-based']
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from amplituhedron.ai.client import SupportsComplete
from amplituhedron.ai.copilot import run_copilot
from amplituhedron.ai.labels import AIResult
from amplituhedron.ai.prompts import PromptTemplate, register_prompt
from amplituhedron.core.errors import ValidationError
from amplituhedron.positroids.affine import AffinePermutation
from amplituhedron.positroids.le_diagram import LeDiagram
from amplituhedron.positroids.le_network import affine_of_le, le_of_affine
from amplituhedron.positroids.necklace import affine_from_necklace, necklace_from_affine

__all__ = ["NOTATIONS", "NOTATION_PROMPT", "convention_table", "translate_notation"]
__features__ = ("AI25",)

NOTATIONS: tuple[str, ...] = ("affine", "decorated", "necklace", "le", "zero-based", "one-based")
"""The notations that :func:`translate_notation` converts between."""

NOTATION_PROMPT = register_prompt(
    PromptTemplate(
        "explain-notation",
        "1",
        "Explain to a researcher what the converted object means in the target notation. Use only the facts "
        "listed here, add no numbers, and cite no sources.\n\nFacts:\n{{facts}}",
    )
)
"""The prompt template of :func:`translate_notation`."""

_MEANINGS: dict[str, str] = {
    "affine": "the window f(1), ..., f(n) of the bounded affine permutation; values may exceed n",
    "decorated": "the permutation mod n, with its coloops listed; fixed points are loops unless listed",
    "necklace": "the sets B_1, ..., B_n of the necklace; B_i is the basis at position i",
    "le": "the Le-diagram: rows of 0 and 1 in the k x (n - k) rectangle, with the number of columns n",
    "zero-based": "the underlying permutation of 0, ..., n-1; coloops are not shown",
    "one-based": "the underlying permutation of 1, ..., n; coloops are not shown",
}


def _record(name: str, arguments: dict[str, Any], result: Any) -> dict[str, Any]:
    return {"name": name, "arguments": arguments, "result": result}


def _check_notation(name: str) -> str:
    if name not in NOTATIONS:
        raise ValidationError(f"unknown notation {name!r}; use one of {', '.join(NOTATIONS)}")
    return name


def _plain(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {str(key): _plain(value) for key, value in obj.items()}
    if isinstance(obj, list | tuple):
        return [_plain(value) for value in obj]
    if isinstance(obj, int | str | float | bool) or obj is None:
        return obj
    return str(obj)


def _permutation(values: Sequence[Any], base: int) -> tuple[int, ...]:
    try:
        pi = tuple(int(v) for v in values)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{values!r} is not a list of integers") from exc
    if sorted(pi) != list(range(base, base + len(pi))):
        raise ValidationError(f"{list(pi)} is not a permutation of {base}..{base + len(pi) - 1}")
    return pi


def _to_affine(obj: Any, source: str) -> AffinePermutation:
    if source == "affine":
        return AffinePermutation(tuple(int(v) for v in obj))
    if source == "one-based":
        return AffinePermutation.from_one_line(_permutation(obj, 1))
    if source == "zero-based":
        return AffinePermutation.from_one_line([p + 1 for p in _permutation(obj, 0)])
    if source == "decorated":
        if not isinstance(obj, Mapping) or "permutation" not in obj:
            raise ValidationError('a decorated permutation is {"permutation": [...], "coloops": [...]}')
        pi = _permutation(obj["permutation"], 1)
        coloops = [int(c) for c in obj.get("coloops", [])]
        for c in coloops:
            if not 1 <= c <= len(pi) or pi[c - 1] != c:
                raise ValidationError(f"coloop {c} is not a fixed point of the permutation")
        return AffinePermutation.from_one_line(pi, coloops)
    if source == "necklace":
        return affine_from_necklace(tuple(tuple(sorted(int(x) for x in B)) for B in obj))
    if source == "le":
        if not isinstance(obj, Mapping) or "fill" not in obj or "n" not in obj:
            raise ValidationError('a Le-diagram is {"fill": [[0, 1], ...], "n": columns}')
        fill = tuple(tuple(int(x) for x in row) for row in obj["fill"])
        return affine_of_le(LeDiagram(fill=fill, n=int(obj["n"])))
    raise ValidationError(f"unknown notation {source!r}")


def _from_affine(f: AffinePermutation, target: str) -> Any:
    if target == "affine":
        return list(f.values)
    if target == "one-based":
        return list(f.one_line())
    if target == "zero-based":
        return [v - 1 for v in f.one_line()]
    if target == "decorated":
        return {"permutation": list(f.one_line()), "coloops": f.coloops()}
    if target == "necklace":
        return [list(B) for B in necklace_from_affine(f)]
    if target == "le":
        diagram = le_of_affine(f)
        return {"fill": [list(row) for row in diagram.fill], "n": diagram.n}
    raise ValidationError(f"unknown notation {target!r}")


def translate_notation(
    obj: Any, source: str, target: str, client: SupportsComplete | None = None
) -> AIResult:
    """Convert a cell from one notation to another exactly, then explain the converted object.

    Parameters
    ----------
    obj
        The cell in the source notation: a list for ``"affine"``, ``"one-based"``, ``"zero-based"``
        and ``"necklace"``, a mapping ``{"permutation", "coloops"}`` for ``"decorated"`` and a mapping
        ``{"fill", "n"}`` for ``"le"``.
    source, target
        Notation names from :data:`NOTATIONS`.
    client
        The chat client; ``None`` uses the configured client.

    Returns
    -------
    AIResult
        The explanation. Its evidence holds the exact converted object as ``result``.

    Raises
    ------
    ValidationError
        If a notation is unknown, or the object is not a valid cell in the source notation.
    """
    src, tgt = _check_notation(source), _check_notation(target)
    f = _to_affine(obj, src)
    converted = _from_affine(f, tgt)
    warnings: list[str] = []
    if src in ("one-based", "zero-based") and f.loops():
        warnings.append(
            "the one-based and zero-based notations carry no coloops; fixed points were read as loops"
        )
    if tgt in ("one-based", "zero-based") and f.coloops():
        warnings.append(f"the {tgt} notation does not show the coloops {f.coloops()}")
    facts = [
        ("source notation", src),
        ("target notation", tgt),
        ("converted object", json.dumps(converted, separators=(", ", ": "))),
        ("window", str(f.values)),
        ("dimension", str(f.dimension())),
    ]
    evidence = [
        _record(
            "translate_notation",
            {"source": src, "target": tgt, "object": _plain(obj)},
            converted,
        )
    ]
    lines = "\n".join(f"- {label}: {value}" for label, value in facts)
    result = run_copilot("AI25", NOTATION_PROMPT.name, {"facts": lines}, client=client, evidence=evidence)
    return replace(result, warnings=[*result.warnings, *warnings])


def convention_table() -> list[dict[str, str]]:
    """The six notations with their meaning and an example, the example computed from one cell.

    Returns
    -------
    list of dict
        One record per notation with the keys ``notation``, ``meaning`` and ``example``.
    """
    example = AffinePermutation((2, 5, 4, 7))
    return [
        {
            "notation": notation,
            "meaning": _MEANINGS[notation],
            "example": json.dumps(_from_affine(example, notation), separators=(", ", ": ")),
        }
        for notation in NOTATIONS
    ]
