# Amplitudes and identities

This tutorial builds random kinematics, evaluates the Parke–Taylor formula for maximally helicity-violating gluons, checks the standard identities of the amplitudes and examines two limits: the soft limit and the cross-ratios of six particles. The values are exact rational numbers, except where the page says that a limit is numerical.

## Kinematics

A massless momentum in four dimensions factorises as $p_i = \lambda_i \tilde\lambda_i$, a rank-one $2 \times 2$ matrix built from two spinors. Momentum conservation is a constraint on the set of momenta, and the library draws seeded kinematic points from a generator:

```python
>>> from amplituhedron.physics.kinematics import random_kinematics
>>> kin = random_kinematics(5, seed=3)
>>> len(kin.lam)
5

```

## The Parke–Taylor formula

For gluons of helicity $-$ at two positions and $+$ at the others, the tree amplitude is the Parke–Taylor formula [ParkeTaylor1986]. It is a product of angle brackets over a cyclic chain of consecutive brackets, and at five points it has the value below for the seeded kinematics:

```python
>>> from amplituhedron.physics.parke_taylor import mhv_amplitude
>>> mhv_amplitude(kin, 1, 2)
Fraction(567, 166)

```

The Berends–Giele recursion computes the same amplitude from Feynman rules without choosing a formula in advance [BerendsGiele1988]. For this helicity assignment the two methods agree exactly:

```python
>>> from amplituhedron.physics.berends_giele import standard_amplitude
>>> standard_amplitude(kin, [-1, -1, 1, 1, 1]) == mhv_amplitude(kin, 1, 2)
True

```

## Identities

The amplitudes obey the Kleiss–Kuijf and BCJ relations [KleissKuijf1989, BernCarrascoJohansson2008]. The library checks three of them on the same kinematics: cyclicity, reflection and the fundamental BCJ relation. Each check returns a result whose value is `True` when the identity holds exactly:

```python
>>> from amplituhedron.physics.identities import cyclicity, reflection, bcj_fundamental
>>> cyclicity(kin).value
True
>>> reflection(kin).value
True
>>> bcj_fundamental(kin).value
True

```

## Cross-ratios of positive kinematics

Momentum twistors $Z_i$ turn the kinematics into a set of brackets of four twistors [Hodges2013]. Dual-conformal cross-ratios are built from the squared distances $x_{ij}^2$ between dual points. Two adjacent points have zero distance, so a cross-ratio that contains one vanishes, as the first example shows. A cross-ratio of four non-adjacent points is a positive rational number:

```python
>>> from amplituhedron.physics.momentum_twistors import positive_twistors
>>> from amplituhedron.physics.dual_coordinates import cross_ratio, hexagon_cross_ratios
>>> Z = positive_twistors(6)
>>> cross_ratio(Z, 1, 2, 3, 4)
Fraction(0, 1)
>>> cross_ratio(Z, 1, 3, 4, 6)
Fraction(1, 9)
>>> hexagon_cross_ratios(Z)
(Fraction(1, 9), Fraction(1, 9), Fraction(5, 9))

```

The figure shows the three hexagon cross-ratios of many sampled positive configurations, which all lie in the unit cube:

![A scatter plot filling a triangle below a dashed diagonal line, coloured by a third quantity](../_static/figures/cross_ratios.png)

The three cross-ratios $u$, $v$, $w$ of six hundred sampled positive configurations of six momentum twistors, each lying in the unit cube, with their sum below one in every sample.

## Limits

When one gluon becomes soft, its momentum scales to zero, and the amplitude approaches a soft factor times the lower-point amplitude. The check below computes the relative error at three scales and reports whether it falls. The result is numerical, so its status is `numeric`, and the convergence flag is the only claim it makes:

```python
>>> from amplituhedron.physics.limits import soft_limit_check
>>> result = soft_limit_check(5, seed=3)
>>> result.value["converges"]
True
>>> result.status.value
'numeric'

```

The figure shows the error for a six-gluon amplitude at three random configurations:

![Three straight falling lines on logarithmic axes, with a dashed guide line of the same slope](../_static/figures/soft_limit.png)

The relative error of the soft theorem for a six-gluon NMHV amplitude as one gluon becomes soft, for three random configurations, which falls as a power of the soft scale.

The one-loop integrand has a sign on the amplituhedron that the figure below displays along a plane of lines:

![An irregular coloured region on a blank background, light in the middle and dark along its border](../_static/figures/one_loop_slice.png)

The five-point one-loop MHV integrand on a plane of lines through three lines inside the one-loop amplituhedron, positive at every grid point of the region.

## Status

The Parke–Taylor formula [ParkeTaylor1986], the Berends–Giele recursion [BerendsGiele1988], the Kleiss–Kuijf and BCJ relations [KleissKuijf1989, BernCarrascoJohansson2008] are theorems about the gluon amplitude. The library's checks at the points shown are exact computations, and they are not a proof of the identities. The soft-limit check is numerical and carries the label `numeric`. The API pages for this tutorial are {doc}`parke_taylor <../api/generated/amplituhedron.physics.parke_taylor>`, {doc}`identities <../api/generated/amplituhedron.physics.identities>` and {doc}`limits <../api/generated/amplituhedron.physics.limits>`. The related notebook is `notebooks/09_scattering_amplitudes.ipynb`.
