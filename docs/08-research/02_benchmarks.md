# Benchmarks and reference values

A benchmark is a small, named computation whose expected value is stored with it. The benchmark library runs each computation, compares the result with the expected value, and reports the outcome with a status and the references that the value comes from. The library is a regression net for the mathematics: when a change alters one of these values, the tests fail, and the change is then examined rather than accepted.

## The library

A benchmark has a key, a title, a list of reference keys, a computation, an expected value, a status and notes that say how the inputs were chosen. The function `list_benchmarks` returns them all, and `run_benchmark` runs one of them by its key and returns a result that carries the value, the expected value, whether they agree, and the provenance of the statement. The table lists some of the keys, with the status each one carries.

| Key | What it checks | Status |
|---|---|---|
| `pentagon-form` | canonical function of a pentagon | exact |
| `m2-k2-n5` | canonical function of the $m = 2$, $k = 2$, $n = 5$ amplituhedron | exact |
| `nmhv6-form` | six-point NMHV tree | exact |
| `cluster-counts` | numbers of clusters of Grassmannian cluster algebras | exact |
| `positroid-counts` | numbers of cells of the non-negative Grassmannians | exact |
| `a622-strata` | numbers of strata of the amplituhedron with $n = 6$, $k = 2$, $m = 2$ | experimental |

The first example runs the pentagon benchmark. Its value is the exact rational number that the canonical function of the pentagon takes at the chosen point:

```python
>>> from amplituhedron.physics.benchmarks import list_benchmarks, run_benchmark
>>> len(list_benchmarks()) >= 10
True
>>> result = run_benchmark("pentagon-form")
>>> result.value["value"], result.value["passed"]
(Fraction(13, 18000), True)
>>> result.provenance.status.value, result.provenance.references
('exact', ('ArkaniHamedBaiLam2017',))

```

The second example shows a benchmark that is not exact. The stratification count of the amplituhedron is labelled *experimental*, so its status says so:

```python
>>> run_benchmark("a622-strata").provenance.status.value
'experimental'
>>> run_benchmark("six-term-identity").value["value"]
Fraction(0, 1)

```

The identity of six R-invariants gives the value $0$ exactly, which is the expected relation among them.

## Pentagon and bubble

The pentagon benchmark is drawn as a cluster exchange graph, with the five triangulations of a pentagon joined by five flips. The Landau polynomial of the one-loop bubble is the second figure: its two zeros mark the singular points of the bubble that are discussed in the physics section.

![Five pentagons, each with two blue diagonals and labelled corners, joined in a ring by five labelled flips](../_static/figures/pentagon.png)

The five clusters of the Grassmannian $\mathrm{Gr}(2, 5)$, drawn as the five triangulations of a pentagon and joined in a cycle by flips.

![A downward parabola crossing zero at two marked points, one hollow at s = 1 and one filled at s = 9](../_static/figures/landau.png)

The leading Landau polynomial of the one-loop bubble with masses 1 and 2, plotted against the squared momentum $s$, which vanishes at $s = 1$ and $s = 9$.

The polynomial is $-(s-9)(s-1)/4$, so its zeros are exactly $s = 1$ and $s = 9$. The figure marks $s = 9$ as the normal threshold, where both Feynman parameters are positive, and $s = 1$ as a pseudo-threshold, where one parameter is negative.

## Counting benchmarks

Some benchmarks count objects rather than evaluate a formula. The positroid counts give the number of cells of each non-negative Grassmannian, keyed by $k,n$, and the cluster counts give the number of clusters in each cluster algebra. These are exact integer data, and the benchmark compares the whole table with its stored expected value, so a single changed entry fails the check.

```python
>>> run_benchmark("positroid-counts").value["value"]["2,5"]
131
>>> run_benchmark("cluster-counts").value["value"]["3,7"]
833

```

## Status

The values on this page are exact computations, and each one carries the references listed in its benchmark. The cell counts are cited to [Postnikov2006] and [Williams2005], the cluster counts to [FominZelevinsky2002] and [Scott2006], and the pentagon form to [ArkaniHamedBaiLam2017]. The stratification count of the $m = 2$ amplituhedron is marked experimental, and it cites [LukowskiMoerman2021]. The API page for the benchmark module is {doc}`benchmarks <../api/generated/amplituhedron.physics.benchmarks>`, and the related notebook is `notebooks/22_independent_verification_benchmarking.ipynb`.
