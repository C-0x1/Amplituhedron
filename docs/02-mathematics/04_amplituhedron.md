# The tree amplituhedron

The tree amplituhedron is a region of a Grassmannian that encodes tree-level scattering amplitudes. It is defined by an image: positive external data $Z$ is mapped by a positive matrix $C$ to a point $Y = CZ$, and the set of all such $Y$ is the amplituhedron. Its geometry, its triangulations and its boundaries are what the forms of the next pages are about [ArkaniHamedTrnka2014].

## External data and the map

The external data is an $n \times (k+m)$ matrix $Z$ whose rows $Z_1,\dots,Z_n$ satisfy the positivity condition that every ordered maximal minor $\langle Z_{i_1}\cdots Z_{i_{k+m}}\rangle$ with $i_1<\dots<i_{k+m}$ is positive. The moment curve $t\mapsto (1,t,t^2,t^3)$ at increasing parameters is the standard example [ArkaniHamedTrnka2014]. The map sends a $k\times n$ matrix $C$ in the positive Grassmannian to $Y = CZ$, a $k\times(k+m)$ matrix. The amplituhedron $\mathcal{A}_{n,k,m}(Z)$ is the set of all $Y$ that arise this way, and its closure is the image of the nonnegative part.

```python
>>> from fractions import Fraction
>>> from amplituhedron.tree.external_data import moment_curve_data, is_positive_data
>>> from amplituhedron.tree.mapping import amplituhedron_map
>>> Z = moment_curve_data([1, 2, 3, 4, 5, 6], 4)
>>> is_positive_data(Z)
True
>>> C = [[1, 1, 1, 1, 1, 1], [0, 1, 2, 3, 4, 5]]
>>> Y = amplituhedron_map(C, Z)
>>> Y[0][0]
Fraction(6, 1)

```

Here $C$ is totally positive, so $Y$ lies in the amplituhedron.

## Brackets

The bracket $\langle Y\, a_1 \cdots a_m\rangle$ is the determinant of the $(k+m)\times(k+m)$ matrix whose rows are the rows of $Y$ followed by $Z_{a_1},\dots,Z_{a_m}$. Brackets are the basic invariants of the amplituhedron: the positivity of the amplituhedron is a statement about their signs.

```python
>>> from amplituhedron.tree.brackets import bracket
>>> bracket(Y, Z, (1, 2))
Fraction(1260, 1)

```

## Sign flips

The sign-flip characterisation says that membership in the amplituhedron can be read from the sign pattern of brackets, and it depends on $m$.

For $m=1$ the sign changes of the sequence $\langle Y1\rangle,\dots,\langle Yn\rangle$ decide membership: a point of the open amplituhedron has exactly $k$ of them [KarpWilliams2019]. For $m=2$ the strict conditions are that the brackets $\langle Y\,i\,i{+}1\rangle$ are positive, with the twist $(-1)^{k-1}$ on the wrapping bracket, and that the sequence $\langle Y1 2\rangle,\dots,\langle Y1n\rangle$ has exactly $k$ sign changes [ParisiShermanBennettWilliams2023]. For $m=4$ the library implements the analogous conditions. That they are necessary is recorded as a theorem in the catalogue, while the statement that they are also sufficient is a conjecture [ArkaniHamedThomasTrnka2018].

```python
>>> from amplituhedron.tree.membership import in_interior, flip_sequence
>>> in_interior(Y, Z, 2)
True
>>> flip_sequence(Y, Z, 2)[0]
Fraction(1260, 1)
>>> in_interior([[1, 0, 0, 0], [0, 1, 0, 0]], Z, 2)
False

```

Sign changes are counted with zeros skipped, so a zero bracket in the sequence does not change the count: the sign pattern $(+,0,-)$ has one change, as the library confirms.

## The case k = 1: cyclic polytopes

For $k=1$ the amplituhedron is the convex hull of the rows of $Z$ in projective space, a cyclic polytope $C(n,m)$. Gale's evenness condition describes its facets: an $m$-subset $S$ is a facet exactly when, for every pair $i<j$ outside $S$, the number of elements of $S$ strictly between $i$ and $j$ is even [Gale1963].

```python
>>> from amplituhedron.tree.cyclic_polytope import gale_facets, num_facets, f_vector
>>> gale_facets(5, 2)
[(1, 2), (1, 5), (2, 3), (3, 4), (4, 5)]
>>> num_facets(6, 4)
9
>>> f_vector(6, 2)
[6, 6]

```

The hexagon $C(6,2)$ has six edges, which is the $f$-vector above. The cyclic polytope $C(6,4)$ has nine facets.

## Figures

![A convex pentagon with a fan of three triangles from vertex 1](../_static/figures/polygon_fan.png)

The amplituhedron for $k=1$ and $m=2$ with five points is a convex pentagon, tiled by a fan of three triangles from vertex $1$.

![A cyclic polytope in three dimensions with six vertices on the moment curve](../_static/figures/cyclic_polytope.png)

The amplituhedron for $k=1$ and $m=3$ with six points is a cyclic polytope with 12 edges and 8 triangular facets, and this projection of it does not contain all information about the polytope.

![Sign sequences of brackets for a point inside and a point outside the m = 2 amplituhedron](../_static/figures/sign_flips.png)

The sign sequence of the brackets $\langle Y\,1\,i\rangle$ for a point inside the amplituhedron changes sign exactly twice, while the sequence for a point outside changes sign once.

## Status

:::{note}
**Status.** The definition of the amplituhedron follows [ArkaniHamedTrnka2014]. The sign-flip characterisation for $m=1$ is a theorem [KarpWilliams2019], and the one for $m=2$ is a theorem [ParisiShermanBennettWilliams2023]. For $m=4$ the necessity of the conditions is a theorem (`thm.signflip-m4-necessity`), and their sufficiency is a conjecture (`conj.signflip-m4`), which the membership report labels `conjectural`. The facet description of cyclic polytopes is a theorem [Gale1963]. The doctests are exact computations. The API pages are {doc}`mapping <../api/generated/amplituhedron.tree.mapping>`, {doc}`membership <../api/generated/amplituhedron.tree.membership>`, {doc}`brackets <../api/generated/amplituhedron.tree.brackets>` and {doc}`cyclic_polytope <../api/generated/amplituhedron.tree.cyclic_polytope>`. The related notebook is `notebooks/05_amplituhedron_mapping.ipynb`.
:::
