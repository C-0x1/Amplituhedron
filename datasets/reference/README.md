# Reference datasets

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
