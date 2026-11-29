# Exact arithmetic

The laboratory computes with rational numbers wherever a result is claimed as exact. Positivity, membership and the value of a canonical function are decided by the signs and values of minors, and a rounding error of one unit in the last place can flip a sign. Exact arithmetic removes that risk at a cost in time, and this page explains where the cost is paid and where floats are allowed.

## Fractions and exact matrices

An exact matrix is a list of rows of `fractions.Fraction` values. Floats given as input are converted by `to_exact`, which takes each float to the rational number it stores, not to the decimal it looks like. Every binary float is a dyadic rational, so the conversion is exact and loses nothing that the float had:

```python
>>> from fractions import Fraction
>>> from amplituhedron.core.types import to_exact
>>> to_exact([[0.5, 0.25]])
[[Fraction(1, 2), Fraction(1, 4)]]
>>> Fraction(0.1)
Fraction(3602879701896397, 36028797018963968)

```

The float $0.1$ is not the rational number $1/10$. The conversion keeps the value the float stores, which is slightly larger than one tenth, so an exact computation on the converted input is exact for that input. Users who want $1/10$ should pass `Fraction(1, 10)` instead.

## Elimination and determinants

Determinants and ranks are computed by elimination. The naive Gaussian elimination over the rationals produces numerators and denominators that grow quickly. The Bareiss algorithm divides out the common factor at each step, so every intermediate entry is itself a minor of the input, and the numbers stay as small as the answer allows. The library uses it for determinants and provides exact reduced row echelon form and rank:

```python
>>> from amplituhedron.core.exact_linalg import det_bareiss, rank
>>> det_bareiss([[1, 2], [3, 4]])
Fraction(-2, 1)
>>> rank([[1, 2], [2, 4]])
1

```

Elimination of this kind is the same process that Neville elimination performs for totally positive matrices, where the pivots themselves are positive [GascaPena1992]. The library checks positivity from minors rather than from pivots, so the two approaches are not mixed.

## Cost

For an $n \times n$ matrix the Bareiss algorithm uses $O(n^3)$ arithmetic operations. Each operation on fractions also computes a greatest common divisor, which is the dominant cost for large entries. The consequence is a practical rule: exact determinants are fast for matrices of moderate size and rational entries of moderate height, and the cost grows quickly beyond that.

The laboratory measures this trade-off. The exact determinant of a matrix is compared with a floating-point determinant, and the benchmark records the time of each method. The timings vary between machines, so the figure below shows the error of float64 values rather than the time.

## Where floats are allowed

Floating-point and multi-precision values are used only where a result is labelled `numeric` or `certified`:

- the float64 functions of `hpc.batched`, such as `minors_float`, return float64 arrays and are approximations of the exact values;
- multi-precision functions use `mpmath` at a working precision that the caller sets, and the result is reported with its digits of agreement;
- certified results use interval enclosures, so a float is never the only evidence of a sign.

## Figure

![The relative error of a float64 minor as it approaches the boundary, against exact arithmetic](../_static/figures/float_vs_exact.png)

The relative error of the float64 value of a minor that equals $s$ exactly, which grows like the machine epsilon divided by $s$ as $s$ decreases towards the boundary.

## Status

:::{note}
**Status.** The conversion of floats to rationals and the Bareiss determinant are exact computations, and the doctests on this page are exact. The complexity statements are standard results for elimination; the library does not claim a better bound. The error curve in the figure is a numeric study with the stated machine precision. The API pages are {doc}`exact_linalg <../api/generated/amplituhedron.core.exact_linalg>`, {doc}`types <../api/generated/amplituhedron.core.types>` and {doc}`exact_backend <../api/generated/amplituhedron.grassmannian.exact_backend>`. The related notebook is `notebooks/10_numerical_validation.ipynb`.
:::
