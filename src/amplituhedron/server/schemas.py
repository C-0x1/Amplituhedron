"""Request and response schemas of the REST API.

Exact numbers travel as integers or as ``"p/q"`` strings, so that no rounding happens on the wire.
The pydantic models are defined only when pydantic is installed, which it is whenever FastAPI is;
the helpers that encode results and build the envelopes work without it, so importing this module
never fails.

Examples
--------
>>> from fractions import Fraction
>>> parse_number("3/4") == Fraction(3, 4)
True
>>> ok_body({"count": 33}, status="exact", references=())["result"]
{'count': 33}
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from fractions import Fraction
from importlib.util import find_spec
from typing import Any

from amplituhedron.core.serialization import to_jsonable
from amplituhedron.positroids.affine import AffinePermutation

__all__ = [
    "AmplitudeIn",
    "ApiResult",
    "AskIn",
    "CellIn",
    "ErrorBody",
    "FormIn",
    "MatrixIn",
    "MembershipIn",
    "error_body",
    "ok_body",
    "parse_number",
    "wire",
]


def parse_number(value: object) -> Fraction:
    """An exact number from an integer or a string such as ``"-3/4"``.

    Raises
    ------
    ValueError
        If the value is a boolean, a float, or a string that is not a rational number.

    Examples
    --------
    >>> parse_number(" 6/8 ")
    Fraction(3, 4)
    """
    if isinstance(value, bool):
        raise ValueError(f"not a number: {value!r}")
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, str):
        try:
            return Fraction(value.strip())
        except (ValueError, ZeroDivisionError) as exc:
            raise ValueError(f"not a rational number: {value!r}") from exc
    raise ValueError(f"not a number: {value!r}")


def wire(value: Any) -> Any:
    """Encode a result for JSON: fractions become ``"p/q"`` strings, tuples become lists.

    Examples
    --------
    >>> wire({(1, 2): [{"x": 0}], "v": (1, 3, 4)})
    {'1,2': [{'x': 0}], 'v': [1, 3, 4]}
    >>> wire({"entry": Fraction(3, 2)})
    {'entry': '3/2'}
    """
    if isinstance(value, Fraction):
        return str(value)
    if isinstance(value, Mapping):
        return {_key(key): wire(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [wire(item) for item in value]
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return wire(value.to_dict())
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return to_jsonable(value)


def _key(key: object) -> str:
    """A dictionary key as text; index sets such as ``(1, 2)`` become ``"1,2"``."""
    if isinstance(key, tuple):
        return ",".join(str(part) for part in key)
    return str(key)


def ok_body(result: Any, status: str | None = None, references: Iterable[str] = ()) -> dict[str, Any]:
    """The envelope of a successful response."""
    return {"ok": True, "result": wire(result), "status": status, "references": list(references)}


def error_body(error: str, message: str) -> dict[str, Any]:
    """The envelope of a failed response."""
    return {"ok": False, "error": error, "message": message}


if find_spec("pydantic") is not None:
    from pydantic import BaseModel, Field, field_validator, model_validator

    class MatrixIn(BaseModel):
        """A rectangular matrix of exact entries: integers or ``"p/q"`` strings."""

        rows: list[list[int | str]] = Field(
            min_length=1, max_length=64, description='Rows of entries, for example [[1, 0], ["-1/2", 3]].'
        )

        @field_validator("rows")
        @classmethod
        def _rectangular(cls, rows: list[list[int | str]]) -> list[list[int | str]]:
            widths = {len(row) for row in rows}
            if 0 in widths or len(widths) != 1:
                raise ValueError("every row must have the same non-zero number of entries")
            for row in rows:
                for value in row:
                    parse_number(value)
            return rows

        def exact(self) -> list[list[Fraction]]:
            """The entries as exact fractions."""
            return [[parse_number(value) for value in row] for row in self.rows]

    class CellIn(BaseModel):
        """The affine window ``(f(1), ..., f(n))`` of a positroid cell of Gr(k, n)."""

        k: int = Field(ge=1, description="Rank k of the Grassmannian.")
        n: int = Field(ge=2, description="Number of columns n.")
        window: list[int] = Field(min_length=2, description="The window f(1), ..., f(n).")

        @model_validator(mode="after")
        def _length(self) -> CellIn:
            if len(self.window) != self.n:
                raise ValueError(f"the window needs {self.n} entries, got {len(self.window)}")
            return self

        def affine(self) -> AffinePermutation:
            """The cell as an affine permutation; the engine checks that it is a valid window."""
            return AffinePermutation(tuple(self.window))

    class MembershipIn(BaseModel):
        """A point Y of the k x (k+m) matrices, and optional external data Z of size n x (k+m)."""

        n: int = Field(ge=4, description="Number of external points n.")
        k: int = Field(ge=1, description="Rank k.")
        m: int = Field(default=2, ge=1, description="Parameter m; 2 and 4 are the usual choices.")
        Y: MatrixIn
        Z: MatrixIn | None = None

    class FormIn(BaseModel):
        """Vertices of a convex polygon, counter-clockwise, and the point at which to evaluate."""

        points: list[list[int | str]] = Field(min_length=3, max_length=64)
        at: list[int | str] = Field(min_length=2, max_length=2)

        @field_validator("points")
        @classmethod
        def _planar(cls, points: list[list[int | str]]) -> list[list[int | str]]:
            if any(len(point) != 2 for point in points):
                raise ValueError("each vertex needs exactly two coordinates, x and y")
            for point in points:
                for value in point:
                    parse_number(value)
            return points

    class AskIn(BaseModel):
        """A question in plain words for the laboratory assistant."""

        question: str = Field(min_length=1, max_length=2000)
        max_steps: int = Field(default=8, ge=1, le=20, description="Most model requests in the agent loop.")

    class AmplitudeIn(BaseModel):
        """Random rational kinematics for n particles, and the MHV amplitude with negative helicities i, j."""

        n: int = Field(ge=4, le=12)
        seed: int = Field(default=0, ge=0)
        i: int = Field(ge=1)
        j: int = Field(ge=1)

        @model_validator(mode="after")
        def _labels(self) -> AmplitudeIn:
            if not (1 <= self.i <= self.n and 1 <= self.j <= self.n and self.i != self.j):
                raise ValueError("i and j must be two different labels between 1 and n")
            return self

    class ErrorBody(BaseModel):
        """The body of a failed request."""

        ok: bool = False
        error: str
        message: str

    class ApiResult(BaseModel):
        """The envelope of a successful response."""

        ok: bool = True
        result: Any = None
        status: str | None = Field(default=None, description="The status label of the result.")
        references: list[str] = Field(default_factory=list)
