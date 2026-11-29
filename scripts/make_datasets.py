#!/usr/bin/env python3
"""Write the reference datasets of positroid cells to datasets/reference."""

from pathlib import Path

from amplituhedron.positroids.dataset import build_dataset, save_dataset

REPO = Path(__file__).resolve().parent.parent
FOLDER = REPO / "datasets" / "reference"
CASES = [(1, 3), (1, 4), (2, 4), (2, 5), (3, 6)]

README = """# Reference datasets

`positroids_k{k}_n{n}.json` lists every cell of the totally non-negative Grassmannian Gr(k, n).

| Field | Meaning |
|---|---|
| `k`, `n` | parameters |
| `f_vector` | number of cells of dimension 0, 1, ..., k(n-k) |
| `sha256` | content hash of `records` |
| `records[].affine` | bounded affine permutation f(1..n), with i <= f(i) <= i+n |
| `records[].one_line` | the permutation f modulo n |
| `records[].loops`, `coloops` | labels with f(i) = i and f(i) = i+n |
| `records[].dimension` | dimension of the cell |
| `records[].necklace` | Grassmann necklace I_1..I_n |
| `records[].le_diagram` | rows of the Le-diagram (1 = plus) |
| `records[].bridges` | bridge decomposition, in the order found |
| `records[].boundaries` | affine permutations of the codimension-one boundary cells |
| `records[].num_bases` | number of bases of the positroid |

All labels are 1-based. Regenerate with `python scripts/make_datasets.py`.
"""


def main() -> None:
    for k, n in CASES:
        path = save_dataset(build_dataset(k, n), FOLDER)
        print(f"wrote {path.relative_to(REPO)}")
    (FOLDER / "README.md").write_text(README, encoding="utf-8")


if __name__ == "__main__":
    main()
