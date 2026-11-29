# Conventions

Every module of the laboratory follows the same small set of conventions, chosen to match the literature so that
formulas can be compared with papers symbol by symbol.

## Mathematical conventions

| Topic | Convention |
|---|---|
| Labels | Column labels and particle labels are 1-based integers, exactly as in the literature. |
| Subsets | A $k$-subset is a sorted tuple of labels, for example `(1, 3, 4)`. Dictionaries of minors are ordered lexicographically. |
| Exact numbers | `fractions.Fraction`. An exact matrix is a list of rows. Floats given as input are converted to the exact rational number they store. |
| Numerical twins | Floating-point and multi-precision versions live in `numerical` and `hpc` and say so in their names or docstrings. |
| Positroid cells | A cell is a bounded affine permutation $f$ with $i \le f(i) \le i+n$; loops have $f(i)=i$ and coloops $f(i)=i+n$. |
| External data | $Z$ is an $n \times (k+m)$ matrix with rows $Z_1,\dots,Z_n$ and positive ordered maximal minors. |
| The map | $Y = C\,Z$ is a $k \times (k+m)$ matrix representing a point of $\mathrm{Gr}(k, k+m)$. |
| Brackets | $\langle Y\, a\, b \cdots \rangle$ is the determinant of the rows of $Y$ followed by the rows $Z_a, Z_b, \dots$ |
| Twisted labels | The label $n+j$ stands for $(-1)^{k-1} Z_j$, which makes cyclic statements uniform in $k$. |

## Status labels

Every result carries one of the following labels, and combined results inherit the weakest label of their inputs.

| Label | Meaning |
|---|---|
| `theorem` | A published theorem applies; the reference is attached to the result. |
| `exact` | Computed in exact arithmetic; no approximation was made. |
| `certified` | Numerical, with a rigorous enclosure (interval arithmetic) that proves the stated property. |
| `numeric` | Floating-point or multi-precision evaluation with a stated tolerance. |
| `experimental` | An algorithm whose mathematical scope is still being established; treat its output as exploratory. |
| `conjectural` | A statement supported by evidence but not proved; evidence is not proof. |
| `ai-unverified` | Text produced by the optional assistant that was not confirmed by a computation or a citation. |

## Projections

Plots of objects that live in more than three dimensions are projections. Each such plot says so, because a
projection does not contain all information about the high-dimensional object.
