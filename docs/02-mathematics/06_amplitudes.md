# Scattering amplitudes

Tree-level scattering amplitudes of massless gauge bosons are rational functions of spinor variables, and their simplest forms are the Parke–Taylor and R-invariant expressions. This page sets out the spinor and momentum-twistor language used by the library, and the identities that connect the different expressions. It also records which of the computed checks are exact.

## Spinors

A massless momentum $p_i$ in four dimensions factorises as $p_i = \lambda_i\,\tilde\lambda_i$, where $\lambda_i$ and $\tilde\lambda_i$ are two-component spinors. The angle and square brackets are $\langle ij\rangle = \det(\lambda_i,\lambda_j)$ and $[ij] = \det(\tilde\lambda_i,\tilde\lambda_j)$, and the invariant $s_{ij} = (p_i+p_j)^2$ equals $\langle ij\rangle[ij]$ up to a convention [ElvangHuang2015]. The library represents these objects in `physics.spinors`, and the Schouten identity relating four spinors is checked exactly.

## Momentum twistors

Momentum twistors $Z_i\in\mathbb{C}^4$ encode the momenta as points of projective space [MasonSkinner2009]. The four-brackets $\langle i\,i{+}1\,i{+}2\,i{+}3\rangle$ are the natural invariants, and external data for the amplituhedron is the same as a configuration of momentum twistors whose consecutive four-brackets are positive. Positivity is therefore a property of the kinematics, not of the labels.

```python
>>> from amplituhedron.physics.momentum_twistors import positive_twistors, four_bracket
>>> Z = positive_twistors(5)
>>> four_bracket(Z, 1, 2, 3, 4)
Fraction(12, 1)

```

The positive twistors of the library lie on the moment curve, so every four-bracket with increasing labels is positive.

## Parke–Taylor

The maximally helicity-violating (MHV) gluon amplitude with negative helicities on $i$ and $j$ has the Parke–Taylor form

$$
A_n^{\mathrm{MHV}} = \frac{\langle ij\rangle^4}{\langle 12\rangle\langle 23\rangle\cdots\langle n1\rangle},
$$

for the colour ordering $1,2,\dots,n$ [ParkeTaylor1986]. For a seeded random point in five-point kinematics, the library gives the exact value:

```python
>>> from amplituhedron.physics.kinematics import random_kinematics
>>> from amplituhedron.physics.parke_taylor import mhv_amplitude
>>> kin = random_kinematics(5, seed=3)
>>> mhv_amplitude(kin, 1, 2)
Fraction(567, 166)

```

## Berends–Giele recursion

The Berends–Giele recursion builds tree amplitudes from off-shell currents, one subset of particles at a time [BerendsGiele1988]. It does not use the closed Parke–Taylor formula, so agreement between the two is a real test. The library computes the same MHV amplitude with the recursion:

```python
>>> from amplituhedron.physics.berends_giele import standard_amplitude
>>> standard_amplitude(kin, [-1, -1, 1, 1, 1]) == mhv_amplitude(kin, 1, 2)
True

```

The two methods agree exactly at every point sampled in the figure below.

## R-invariants and the NMHV tree

Next-to-MHV amplitudes are sums of R-invariants in momentum twistors, and the seven-point NMHV tree is a sum of six of them [DrummondHenn2009]. Each R-invariant is a ratio of brackets with five labels. The sum depends on a reference label: the same tree written with different reference labels has terms that differ in size and sign, while the total is unchanged. The library evaluates R-invariants on bosonised five-component twistors, which is the setting of the figure below.

## Identities

Tree amplitudes satisfy linear identities that reduce the number of independent orderings. The Kleiss–Kuijf relations [KleissKuijf1989] and the BCJ relations [BernCarrascoJohansson2008] are the standard examples. The library checks cyclicity, reflection and the fundamental BCJ relation exactly:

```python
>>> from amplituhedron.physics.identities import cyclicity, reflection, bcj_fundamental
>>> cyclicity(kin).value
True
>>> reflection(kin).value
True
>>> bcj_fundamental(kin).value
True

```

## Figures

![Eight momentum twistors on the moment curve, drawn in two coordinate projections](../_static/figures/twistors.png)

A positive configuration of eight momentum twistors, shown in two coordinate projections that together do not contain all information about it.

![The seven-point NMHV tree written as six R-invariants with two reference labels](../_static/figures/r_invariants.png)

The same seven-point NMHV tree with reference labels 1 and 2, whose individual terms differ while both sums give the same exact value.

![Parke-Taylor and Berends-Giele values at forty kinematic points](../_static/figures/pt_vs_bg.png)

The MHV amplitude at forty random kinematic points, computed by the Parke–Taylor formula and by the Berends–Giele recursion, which agree exactly at every point.

## Status

:::{note}
**Status.** The Parke–Taylor formula [ParkeTaylor1986], the Berends–Giele recursion [BerendsGiele1988], the NMHV sum of R-invariants [DrummondHenn2009] and the Kleiss–Kuijf and BCJ relations [KleissKuijf1989, BernCarrascoJohansson2008] are theorems about the gluon amplitude. The library's agreement checks are exact computations for the points shown and are not a proof of the identities. Conventions for brackets follow [ElvangHuang2015]. The API pages are {doc}`parke_taylor <../api/generated/amplituhedron.physics.parke_taylor>`, {doc}`berends_giele <../api/generated/amplituhedron.physics.berends_giele>`, {doc}`r_invariants <../api/generated/amplituhedron.physics.r_invariants>` and {doc}`identities <../api/generated/amplituhedron.physics.identities>`. The related notebook is `notebooks/09_scattering_amplitudes.ipynb`.
:::
