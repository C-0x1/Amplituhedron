# Mapping into the amplituhedron

This tutorial samples totally nonnegative matrices, maps them to points of the tree amplituhedron, tests whether a given point belongs to the amplituhedron and shows two plots with their limits. The map and the membership test are exact; the membership criterion for $m=4$ is a conjecture, and the page says so where it matters.

## The setup

The external data is an $n \times (k+m)$ matrix $Z$ whose ordered maximal minors are all positive. Given $Z$, the tree amplituhedron $\mathcal{A}_{n,k,m}(Z)$ is the set of points $Y = CZ$, where $C$ runs over the totally nonnegative Grassmannian $\mathrm{Gr}_{\ge 0}(k,n)$ [ArkaniHamedTrnka2014]. The laboratory's default external data is the moment curve, which is positive by construction:

```python
>>> from amplituhedron.sdk.lab import Lab
>>> lab = Lab(seed=12345)
>>> Z = lab.external_data("moment")
>>> len(Z), len(Z[0])
(6, 6)

```

## Sampling and mapping

The method `sample` draws totally positive matrices from a seeded generator. Every sample is classified exactly, and the method used for each sample is recorded:

```python
>>> samples = lab.sample(5)
>>> [s.method for s in samples]
['cauchy', 'cauchy', 'cauchy', 'cauchy', 'cauchy']
>>> all(lab.positivity(s.matrix).classification == 'totally-positive' for s in samples)
True

```

The image of a sample under the map is the point $Y = CZ$. The method `point` computes it with exact arithmetic, and the result is a $k \times (k+m)$ matrix:

```python
>>> C = lab.positive_matrix()
>>> Y = lab.point(C, Z)
>>> len(Y), len(Y[0])
(2, 6)

```

## Testing membership

A point $Y$ of the Grassmannian lies in $\mathcal{A}_{n,k,m}(Z)$ when a sign-flip condition holds: the brackets of $Y$ with consecutive external points change sign in the right pattern, and the number of changes is at least the required number. The method `membership` reports the outcome together with the counts that decide it:

```python
>>> report = lab.membership(Y, Z)
>>> report.inside
True
>>> report.required_flips
2

```

Now take a point whose first two rows are standard basis vectors followed by zeros. The test returns `False`, and the report lists the brackets of this point that are not positive:

```python
>>> bad = [[1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0]]
>>> lab.membership(bad, Z).inside
False
>>> len(lab.membership(bad, Z).nonpositive_brackets)
9

```

The membership test for $m=2$ is a theorem [ParisiShermanBennettWilliams2023]. For $m=4$ its necessity is a theorem, while its sufficiency is the sign-flip conjecture [ArkaniHamedThomasTrnka2018], so a positive answer for $m=4$ carries the label `conjectural` in the report.

## Plots and their limits

The first figure is a plot of the coverage of the amplituhedron by the cells of a triangulation. Each sampled point is coloured by the cell that contains it, so every point appears in exactly one cell:

![Six colour groups of sampled points with a bar chart of counts beside them](../_static/figures/kermit_coverage.png)

Six hundred sampled points of the amplituhedron with $n = 6$, $k = 2$, $m = 2$, each coloured by the kermit cell containing it, where a projection does not contain all information about the object and the cells overlap in the projection.

The second figure shows what happens when an external point moves onto its neighbour. The boundary brackets of a fixed point are plotted against the distance $t$, and only one of them tends to zero:

![A plot with logarithmic axes: one straight line falling to the lower left and four nearly level lines](../_static/figures/degeneration.png)

The five boundary brackets of a fixed point of the amplituhedron with $n = 5$, $k = 2$, $m = 2$ as external point 3 slides onto point 2, where only the bracket with 2 and 3 tends to zero in proportion to $t$.

## Status

The sign-flip characterisation for $m=1$ is a theorem [KarpWilliams2019], and the one for $m=2$ is a theorem [ParisiShermanBennettWilliams2023]. The sampling, the maps and the membership reports are exact computations. The API pages for this tutorial are {doc}`mapping <../api/generated/amplituhedron.tree.mapping>`, {doc}`membership <../api/generated/amplituhedron.tree.membership>` and {doc}`external data <../api/generated/amplituhedron.tree.external_data>`. The related notebook is `notebooks/05_amplituhedron_mapping.ipynb`.
