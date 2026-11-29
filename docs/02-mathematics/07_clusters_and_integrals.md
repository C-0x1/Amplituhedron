# Cluster algebras and integrals

Cluster algebras organise many of the functions that appear in amplitudes: the Plücker coordinates of the Grassmannian form clusters [FominZelevinsky2002, Scott2006], and the symbols of the amplitude integrals are built from cluster-like letters [GoldenEtAl2014]. This page gives the cluster structure of small Grassmannians and the integral functions that the laboratory evaluates, with their status.

## Quivers and mutation

A *seed* consists of a set of cluster variables and a quiver, a directed graph with integer arrow multiplicities, and some vertices are frozen. Mutation at a mutable vertex $k$ replaces $x_k$ by a new variable through the exchange relation $x_k x_k' = \prod x_{\text{in}} + \prod x_{\text{out}}$, and reverses the arrows at $k$ [FominZelevinsky2002]. The library represents quivers and mutates them exactly:

```python
>>> from amplituhedron.cluster.exploration import cluster_count, is_finite_type
>>> cluster_count(2, 5)
5
>>> cluster_count(2, 6)
14
>>> is_finite_type(3, 6)
True

```

The Grassmannian $\mathrm{Gr}(2,n)$ has the cluster structure of type $A_{n-3}$. Its clusters are the triangulations of an $n$-gon, so their number is the Catalan number, five for $n=5$ and fourteen for $n=6$. The mutations are the flips of diagonals, and the exchange graph is the skeleton of an associahedron.

## The cluster structure of Gr(3,6)

The rectangles quiver of $\mathrm{Gr}(3,6)$ has one vertex for each rectangle Plücker coordinate, and six of its vertices are frozen. The remaining four are mutable, and the cluster algebra is of finite type $D_4$ [Scott2006]:

```python
>>> from amplituhedron.cluster.rectangles import rectangles_quiver
>>> rectangles_quiver(3, 6)
Quiver(10 vertices, 13 arrows, 6 frozen)

```

The cluster structure of the Grassmannian is a theorem [Scott2006]. Cluster adjacency of amplitude symbols is a separate statement [DrummondFosterGurdogan2018], and the library provides a check for it, `check_symbol_adjacency`.

## Polylogarithms and symbols

The dilogarithm is the basic polylogarithm of weight two, and the box function of two variables has a closed form in dilogarithms [UsyukinaDavydychev1993]. The library evaluates these functions at high precision. Two values serve as checks: the Rogers function at $x=\tfrac12$ equals $\pi^2/12$, and $\mathrm{Li}_2(\tfrac12)=\pi^2/12-\tfrac12(\ln 2)^2$:

```python
>>> from fractions import Fraction as F
>>> from amplituhedron.integrals.polylog import rogers_L, li
>>> round(float(rogers_L(F(1, 2))), 6)
0.822467
>>> round(float(li(2, F(1, 2))), 6)
0.582241

```

The symbol of a polylogarithm records its discontinuities as a tensor of logarithms of cluster-like letters [GoncharovEtAl2010]. The library represents symbols exactly, and it provides the symbol of the five-term relation of the dilogarithm.

## Landau analysis

The singularities of a one-loop integral are found from the Landau equations [Landau1959]. For a bubble with masses $m_1$ and $m_2$ the leading singularities sit at the normal threshold $(m_1+m_2)^2$ and the pseudo-threshold $(m_1-m_2)^2$, which the library reports symbolically [DennenSpradlinVolovich2016]. The library reports the triangle and box cases in the same symbolic form.

## Figures

![The rectangles quiver of Gr(3,6), with ten vertices, four mutable and six frozen](../_static/figures/quiver_gr36.png)

The initial seed of the cluster algebra of $\mathrm{Gr}(3,6)$, with ten Plücker coordinates joined by the arrows of the quiver.

![The fourteen clusters of Gr(2,6) as triangulations of a hexagon](../_static/figures/associahedron.png)

The fourteen clusters of $\mathrm{Gr}(2,6)$ drawn as triangulations of a hexagon, a projection of the three-dimensional associahedron onto the page.

![The Davydychev-Usyukina box function on a logarithmic grid](../_static/figures/box_function.png)

The box function on a logarithmic grid, computed from its closed form in dilogarithms, with the blank band marking where that closed form is not used.

## Status

:::{note}
**Status.** The cluster structure of the Grassmannian is a theorem [Scott2006]. The counts of clusters and the finite-type check are exact computations for the small cases shown. The dilogarithm identities are exact checks at the rational points used, and the high-precision values are numeric. The closed form of the box function is a theorem [UsyukinaDavydychev1993], and its agreement with numerical integration is a numeric check to the stated number of digits. The Landau thresholds are symbolic results [Landau1959]. The API pages are {doc}`exploration <../api/generated/amplituhedron.cluster.exploration>`, {doc}`rectangles <../api/generated/amplituhedron.cluster.rectangles>`, {doc}`polylog <../api/generated/amplituhedron.integrals.polylog>` and {doc}`landau <../api/generated/amplituhedron.integrals.landau>`. The related notebooks are `notebooks/17_cluster_algebras.ipynb` and `notebooks/16_symbolic_integration_differential_equations.ipynb`.
:::
