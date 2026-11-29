# Python SDK

The Python interface is the `Lab` facade and the result objects that it returns. A `Lab` holds the parameters and a seed, and each of its methods returns a summary with a provenance record that states the status of the result, the method that produced it and the references it relies on. Every interface of the laboratory calls the same functions, so the Python answer and the command-line answer agree.

## The facade

The class `Lab` is exported by the package `amplituhedron.sdk`. Its constructor takes the parameters, a seed and a working precision in digits, and its representation shows the parameters:

```python
>>> from amplituhedron.sdk import Lab
>>> lab = Lab(seed=12345)
>>> lab
Lab(A(n=6,k=2,m=4), seed=12345)

```

The methods group into four families. The matrix methods, such as `positive_matrix`, `sample`, `positivity` and `plucker`, work with the Grassmannian. The cell methods, such as `cell`, `cells` and `cell_summary`, work with positroid cells. The tree methods, such as `external_data`, `point` and `membership`, work with the amplituhedron. The form and physics methods, such as `canonical_function` and `amplitude`, compute forms and amplitudes. Each method is documented in the API pages linked at the end of this page.

## Result objects

A result from the facade is a dataclass, and the summaries share one shape. The positivity summary states the classification of a matrix, its shape, the number of its minors and the number of zero minors, and its provenance gives the status:

```python
>>> C = lab.positive_matrix()
>>> summary = lab.positivity(C)
>>> summary.classification, summary.shape, summary.num_minors
('totally-positive', (2, 6), 15)
>>> summary.provenance.status.value
'exact'
>>> summary.provenance.references
('Postnikov2006',)

```

The provenance records the method in words, so a reader can see what was computed. For the cell of a matrix it names the affine permutation statistics, and it cites the reference for the bijection between cells and permutations:

```python
>>> cell = lab.cell_summary(lab.cell(C))
>>> cell.dimension
8
>>> cell.provenance.method
'affine permutation statistics (length, loops, coloops, dimension)'

```

The membership summary states whether a point lies in the amplituhedron, and its status depends on $m$. For $m=4$ the report carries the label `conjectural`, because the sufficiency of the sign-flip conditions is a conjecture:

```python
>>> Y = lab.point(C)
>>> membership = lab.membership(Y)
>>> membership.inside, membership.provenance.status.value
(True, 'conjectural')

```

The figure shows the same question asked through each interface, and each of them returns the same number.

![Five cards, each with the name of an interface, an example call and the answer it returned](../_static/figures/sdk_surfaces.png)

The number of cells of $\mathrm{Gr}(2,5)$, asked through the Python SDK, the command line, the REST interface and the tool registry served over MCP, where each of them returns the same count.

## Experiments, explanations and reports

The facade also starts experiments, explains topics and builds reports. The method `experiment` runs a registered task and returns its record, the method `explain` returns the glossary entry of a topic, and the method `report` returns a builder for a document:

```python
>>> lab.explain("sign flips").topic
'sign flips'
>>> lab.report([], title="Demo").render_markdown().splitlines()[0]
'# Demo'

```

## Status

The facade is a thin layer, so its values are the values of the functions it calls, and their statuses are those of those functions. The examples on this page are exact computations, except the membership status, which is `conjectural` for $m=4$ as the statement says. The API pages for this section are {doc}`lab <../api/generated/amplituhedron.sdk.lab>` and {doc}`results <../api/generated/amplituhedron.sdk.results>`. The related notebook is `notebooks/01_mathematical_foundations.ipynb`.
