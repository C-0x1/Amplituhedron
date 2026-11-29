# Interoperability

The laboratory writes its results in the formats of other systems, so a result can be typeset in a paper, checked in a computer algebra system or shared as a bundle that another person can verify. This page shows the LaTeX writer, the exports to Mathematica, Macaulay2 and Sage, and the research bundles, with an example of each whose output is exact.

## LaTeX

A matrix is written as a `pmatrix` environment, and a bracket is written with the angle notation of the physics literature. A string that contains a bracket is balanced when every opening brace has a closing brace:

```python
>>> from amplituhedron.interop.latex import matrix_to_latex, bracket_to_latex, balanced
>>> print(matrix_to_latex([[1, 0, -1], [0, 1, 2]]))
\begin{pmatrix}
1 & 0 & -1 \\
0 & 1 & 2
\end{pmatrix}
>>> print(bracket_to_latex((1, 2)))
\langle Y\, 1 2\rangle
>>> balanced(matrix_to_latex([[1, 0], [0, 1]]))
True

```

The function `latex_document` wraps a body in a complete document with a title, so that a set of results can be compiled on its own.

## Computer algebra systems

The functions `to_mathematica`, `to_macaulay2` and `to_sage` write a matrix in the input syntax of each system. The three outputs below are the same matrix in three syntaxes, and each one can be pasted into its system:

```python
>>> from amplituhedron.interop.cas import to_mathematica, to_macaulay2, to_sage
>>> to_mathematica([[1, 0], [0, 1]])
'{{1, 0}, {0, 1}}'
>>> to_macaulay2([[1, 0], [0, 1]])
'matrix {{1, 0}, {0, 1}}'
>>> to_sage([[1, 0], [0, 1]])
'Matrix(QQ, [[1, 0], [0, 1]])'

```

The function `export_cells` writes the cells of $\mathrm{Gr}_{\ge 0}(k,n)$ to a file in one of these systems. Fractions are written as `a/b`, and the file begins with a comment that names the export.

## Research bundles

A research bundle is a zip archive that holds records, notebooks, datasets and figures, together with a manifest that lists each member and its digest. The function `create_bundle` writes one, `verify_bundle` checks every digest against the manifest and reports the problems it finds, and `extract_bundle` unpacks it into a folder:

```python
>>> import tempfile
>>> from pathlib import Path
>>> from amplituhedron.interop.bundle import create_bundle, verify_bundle
>>> folder = tempfile.mkdtemp()
>>> bundle = create_bundle(Path(folder) / "demo.zip", extra={"note": "demo"})
>>> report = verify_bundle(bundle)
>>> report["ok"], report["problems"]
(True, [])

```

A bundle is verified by its digests, so a change to any member is reported. The member names are checked before extraction, so a bundle cannot write outside its folder.

## Status

The LaTeX, the syntax of the systems and the bundle digests are exact computations on strings and bytes, and the examples on this page are exact. The bundle format is a convention of this laboratory, and it does not depend on the mathematics it carries. The API pages for this page are {doc}`latex <../api/generated/amplituhedron.interop.latex>`, {doc}`cas <../api/generated/amplituhedron.interop.cas>` and {doc}`bundle <../api/generated/amplituhedron.interop.bundle>`. The related notebook is `notebooks/21_research_pattern_discovery.ipynb`.
