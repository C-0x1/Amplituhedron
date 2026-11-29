"""Le-diagrams: fillings of Young diagrams that index positroid cells."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from itertools import product

from amplituhedron.core.errors import ValidationError

__all__ = ["LeDiagram", "enumerate_le_diagrams"]
__features__ = ("R09",)


@dataclass(frozen=True)
class LeDiagram:
    """A Le-diagram inside the ``k x (n-k)`` rectangle.

    Parameters
    ----------
    fill
        Rows of zeros and ones with weakly decreasing lengths (empty rows are allowed).
    n
        Number of columns of the matrices of the cell.

    Notes
    -----
    Le-property: a box containing 0 may not have a 1 above it in its column and a 1 to its left
    in its row.  The number of ones is the dimension of the cell.

    References
    ----------
    [Postnikov2006]

    Examples
    --------
    >>> d = LeDiagram(((1, 1), (1, 1)), 4)
    >>> d.dimension, d.row_labels, d.column_labels
    (4, (1, 2), {2: 3, 1: 4})
    """

    fill: tuple[tuple[int, ...], ...]
    n: int

    def __post_init__(self) -> None:
        fill = tuple(tuple(int(x) for x in row) for row in self.fill)
        object.__setattr__(self, "fill", fill)
        k = len(fill)
        shape = [len(row) for row in fill]
        if k > self.n or any(length > self.n - k for length in shape):
            raise ValidationError("the diagram does not fit in the k x (n-k) rectangle")
        if any(a < b for a, b in zip(shape, shape[1:])):
            raise ValidationError("row lengths must be weakly decreasing")
        if any(x not in (0, 1) for row in fill for x in row):
            raise ValidationError("entries must be 0 or 1")
        for i, row in enumerate(fill):
            for j, v in enumerate(row):
                if v == 0 and any(fill[a][j] for a in range(i)) and any(row[b] for b in range(j)):
                    raise ValidationError(f"Le-property violated at row {i + 1}, column {j + 1}")

    @property
    def k(self) -> int:
        """Number of rows."""
        return len(self.fill)

    @property
    def shape(self) -> tuple[int, ...]:
        """Row lengths."""
        return tuple(len(row) for row in self.fill)

    @property
    def dimension(self) -> int:
        """Number of ones."""
        return sum(sum(row) for row in self.fill)

    def _labels(self) -> tuple[tuple[int, ...], dict[int, int]]:
        k, shape = self.k, self.shape
        t, rows, cols = 1, [], {}
        for j in range(self.n - k, (shape[0] if k else 0), -1):
            cols[j] = t
            t += 1
        for i in range(k):
            rows.append(t)
            t += 1
            nxt = shape[i + 1] if i + 1 < k else 0
            for j in range(shape[i], nxt, -1):
                cols[j] = t
                t += 1
        return tuple(rows), cols

    @property
    def row_labels(self) -> tuple[int, ...]:
        """Labels of the vertical steps of the south-east border (walked from north-east)."""
        return self._labels()[0]

    @property
    def column_labels(self) -> dict[int, int]:
        """Map from the 1-based column index to the label of its horizontal border step."""
        return self._labels()[1]

    @property
    def pivots(self) -> tuple[int, ...]:
        """The pivot set of the cell (the row labels)."""
        return self.row_labels

    def to_ascii(self) -> str:
        """Rows of ``+`` and ``0``."""
        return "\n".join("".join("+" if x else "0" for x in row) or "." for row in self.fill)


def _shapes(k: int, width: int) -> list[tuple[int, ...]]:
    if k == 0:
        return [()]
    out = []
    for first in range(width, -1, -1):
        out += [(first, *rest) for rest in _shapes(k - 1, first)]
    return out


@cache
def enumerate_le_diagrams(k: int, n: int) -> tuple[LeDiagram, ...]:
    """All Le-diagrams of the ``k x (n-k)`` rectangle."""
    out = []
    for shape in _shapes(k, n - k):
        cells = [(i, j) for i in range(k) for j in range(shape[i])]
        for bits in product((0, 1), repeat=len(cells)):
            fill = [[0] * shape[i] for i in range(k)]
            for (i, j), b in zip(cells, bits):
                fill[i][j] = b
            try:
                out.append(LeDiagram(tuple(tuple(r) for r in fill), n))
            except ValidationError:
                continue
    return tuple(out)
