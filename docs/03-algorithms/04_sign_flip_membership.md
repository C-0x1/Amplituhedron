# Sign-flip membership

Deciding whether a point $Y$ lies in the amplituhedron is a finite computation: the test needs the signs of a few brackets of $Y$ with the external data, and nothing else. The sign-flip test is the most used of these, and this page gives its steps, its treatment of signs and zeros, and the status that the library assigns to each value of $m$.

## The algorithm

Let $Y$ be a $k\times(k+m)$ matrix and $Z$ an $n\times(k+m)$ matrix of external data, with $m\in\{1,2,4\}$. The test has four steps.

1. Compute the flip sequence: the brackets $\langle Y\,1\cdots(m-1)\,i\rangle$ for $i=m,\dots,n$. For $m=1$ this is $\langle Y\,i\rangle$. Count its sign changes, skipping zeros.
2. For $m=2$ and $m=4$, compute the boundary brackets of the form $\langle Y\,i\,i{+}1\rangle$, or $\langle Y\,i\,i{+}1\,j\,j{+}1\rangle$ for $m=4$, and the wrapping brackets with the twist $(-1)^{k-1}$.
3. Normalise the overall orientation by the sign of the first boundary bracket, so that the answer depends only on the row space of $Y$.
4. Accept $Y$ when every normalised boundary bracket is strictly positive and the number of sign changes of the flip sequence equals $k$.

For $m=2$ the cost is $O(n)$ determinants of size $k+2$, computed exactly. For $m=4$ the number of boundary brackets grows like $n^2$.

```python
>>> from amplituhedron.tree.external_data import moment_curve_data
>>> from amplituhedron.tree.mapping import amplituhedron_map
>>> from amplituhedron.tree.membership import membership_report, in_interior
>>> Z = moment_curve_data([1, 2, 3, 4, 5, 6], 4)
>>> Y = amplituhedron_map([[1, 1, 1, 1, 1, 1], [0, 1, 2, 3, 4, 5]], Z)
>>> report = membership_report(Y, Z, 2)
>>> report.value['inside'], report.value['var']
(True, 2)
>>> report.provenance.status.value
'theorem'

```

## Orientation

Replacing one row of $Y$ by its negative is a change of basis with determinant $-1$, and it multiplies every bracket by $-1$. A test that compared signs directly would reject the same subspace in the other orientation. Step 3 removes this dependence, and the report records the orientation it used:

```python
>>> Yflip = [[-x for x in Y[0]], Y[1]]
>>> membership_report(Yflip, Z, 2).value['orientation']
-1
>>> in_interior(Yflip, Z, 2)
True

```

Rejection can come from either step. The point $\begin{pmatrix}1&0&0&0\\0&1&0&0\end{pmatrix}$ has only positive boundary brackets, but its flip sequence has no sign change, so the count $0$ differs from $k=2$ and the point is rejected:

```python
>>> in_interior([[1, 0, 0, 0], [0, 1, 0, 0]], Z, 2)
False
>>> membership_report([[1, 0, 0, 0], [0, 1, 0, 0]], Z, 2).value['var']
0

```

## Zeros

A zero boundary bracket means that the point lies on the boundary of the amplituhedron. The open test is strict, so such a point is rejected. A zero in the flip sequence is treated differently: sign changes are counted with zeros skipped, so a zero neither adds nor removes a change. The library implements the closed test only for $m=1$, through `in_closed_m1`, and the open test for the other values.

## Status for each m

The status depends on $m$, and the library reports it with every answer:

| $m$ | Statement | Status |
|---|---|---|
| 1 | Sign changes of $\langle Y\,i\rangle$ give membership | theorem [KarpWilliams2019] |
| 2 | Boundary brackets and sign changes give membership | theorem [ParisiShermanBennettWilliams2023] |
| 4 | Necessity of the conditions | theorem, `thm.signflip-m4-necessity` |
| 4 | Sufficiency of the conditions | conjecture, `conj.signflip-m4` [ArkaniHamedThomasTrnka2018] |

For $m=4$ the test reports `conjectural`, because the answer rests on the sufficiency conjecture.

## Figure

![Two projections of six hundred sampled points of the four-dimensional amplituhedron with n = 6, k = 2, m = 2](../_static/figures/cloud_projection.png)

Six hundred sampled points of the four-dimensional amplituhedron shown in two two-dimensional projections, which together do not contain all information about it.

## Status

:::{note}
**Status.** The sign-flip characterisations for $m=1$ and $m=2$ are theorems [KarpWilliams2019, ParisiShermanBennettWilliams2023]. For $m=4$ the necessity of the conditions is a theorem in the catalogue, and their sufficiency is a conjecture [ArkaniHamedThomasTrnka2018]; the library labels every $m=4$ answer `conjectural`. The brackets and the sign counts are exact computations. The sample in the figure is a numeric sample, not a proof. The API pages are {doc}`membership <../api/generated/amplituhedron.tree.membership>` and {doc}`sign_variation <../api/generated/amplituhedron.tree.sign_variation>`. The related notebook is `notebooks/05_amplituhedron_mapping.ipynb`.
:::
