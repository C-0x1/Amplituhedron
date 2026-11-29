# Numerics and certification

Floating-point arithmetic is fast and inexact, and the exact methods of the first page are slow for large inputs. The laboratory offers both, and it attaches to every numerical answer a statement of how much it can be trusted. This page covers adaptive precision, conditioning, interval certification and cross-validation between independent methods.

## Adaptive precision

A multi-precision value is computed at a working precision that the caller chooses, and the library can also choose it. The adaptive method evaluates a function at increasing precision, doubling the number of digits at each step, until two successive values agree to the target number of digits. The result is labelled `numeric`, and its details record the precisions used and the digits of agreement:

```python
>>> import mpmath
>>> from amplituhedron.numerical.adaptive import adaptive_det, adaptive_sign
>>> float(adaptive_det([[1, 2], [3, 4]]).value)
-2.0
>>> adaptive_sign(lambda p: mpmath.mpf(1) / 7).value
'positive'

```

The method is reliable when the function is evaluated consistently at each precision. The agreement is evidence, not a proof of the sign: a value that changes only beyond the precision used would not be detected.

## Conditioning

The condition number of a matrix measures how much its solution or determinant can change under a small change of its entries. A large condition number means that rounding in the input can produce a large error in the output. The library computes it in double precision, and also at fifty digits for matrices where double precision is not reliable. The Hilbert matrices are the standard example, because their condition numbers grow very fast:

```python
>>> from fractions import Fraction
>>> from amplituhedron.numerical.conditioning import condition_number, condition_number_mp
>>> hilbert = [[Fraction(1, i + j + 1) for j in range(10)] for i in range(10)]
>>> f"{condition_number_mp(hilbert):.4e}"
'1.6026e+13'
>>> round(condition_number([[1, 2], [3, 4]]), 6)
14.933034

```

The Hilbert matrix of size ten has a condition number of about $1.6\times 10^{13}$. The first-order bound on the relative error of a double-precision computation, the condition number times the machine epsilon $2.2\times 10^{-16}$, is then about $4\times 10^{-3}$, so only about two digits can be trusted. This is why the library uses the multi-precision value.

## Interval certification

Interval arithmetic carries a lower and an upper bound for every number. If every entry of a matrix is known only up to a relative error $\varepsilon$, the library replaces each entry by an interval and encloses every maximal minor. If every enclosure is strictly positive, the matrix is certified positive for every choice of entries in the intervals. If some enclosure contains zero, the answer is `UNDECIDED`, and it is reported as such rather than guessed:

```python
>>> from amplituhedron.numerical.certify import certify_with_intervals
>>> certify_with_intervals([[2, 1], [1, 2]], 0.001).value
'CERTIFIED'
>>> certify_with_intervals([[2, 1], [1, 2]], 0.5).value
'UNDECIDED'

```

The figure shows the trade-off: as the uncertainty grows, fewer sampled positive matrices can be certified. Every matrix in the sample is positive in exact arithmetic, so the rest are undecided, not wrong.

## Cross-validation

The library registers several methods for each task, and `cross_validate` runs them all and compares the answers. For the determinant the methods are exact fractions, Bareiss elimination, multi-precision `mpmath` and `numpy`. The comparison records which methods agree and reports any disagreement:

```python
>>> from amplituhedron.numerical.crossval import cross_validate, methods
>>> methods("det")
('exact_fraction', 'bareiss', 'mpmath', 'numpy')
>>> report = cross_validate("det", [[2, 1], [1, 3]])
>>> report.value['agree'], report.value['disagreements']
(True, [])

```

Agreement between two methods is a check of both, not a proof that either is right. The exact methods are the reference, and the numerical methods are compared against them.

## Figures

![The relative error of a Hilbert determinant against working precision, for four sizes](../_static/figures/precision_sweep.png)

The relative error of the determinant of Hilbert matrices of sizes 6 to 12 against the exact value, at working precisions from 10 to 60 digits.

![The condition number of Hilbert matrices on a logarithmic axis](../_static/figures/conditioning.png)

The condition number of Hilbert matrices of sizes 2 to 14, computed with fifty digits, grows by a roughly constant factor for each extra row.

![The number of sampled positive matrices certified against input uncertainty](../_static/figures/certification.png)

The number of sampled positive matrices, out of forty, that interval arithmetic certifies at growing relative uncertainty, with the rest reported as undecided.

![Four determinant algorithms compared on Hilbert matrices](../_static/figures/crossval.png)

Four determinant algorithms on integer Hilbert matrices, where the double-precision method drifts beyond the tolerance of the comparison.

## Status

:::{note}
**Status.** The exact determinants used as references are exact computations. Adaptive precision results are `numeric`, with the precisions and agreement digits stored in the result. The condition numbers at fifty digits and the double-precision values are `numeric`. Interval enclosures give `certified` results when all minors are positive, and an undecided answer otherwise; the status of the interval method is stated in the result. The cross-validation report is a comparison of methods, not a proof. The API pages are {doc}`adaptive <../api/generated/amplituhedron.numerical.adaptive>`, {doc}`conditioning <../api/generated/amplituhedron.numerical.conditioning>`, {doc}`certify <../api/generated/amplituhedron.numerical.certify>` and {doc}`crossval <../api/generated/amplituhedron.numerical.crossval>`. The related notebook is `notebooks/10_numerical_validation.ipynb`.
:::
