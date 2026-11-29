# References

Every source that the laboratory cites is kept in one reference database, and every citation in the documentation uses a key from that database. The database is a data file in the package, and a check verifies that its entries are well formed, so a key that is missing or malformed is found before a page is built. This page shows how an entry is read, how a list of sources is rendered for a reader, and how the same entry becomes a BibTeX record.

## The database

Each entry has a key, the authors, a title, a year, a venue, and identifiers such as an arXiv number or a DOI, together with a few tags. The key is what a citation names, such as [Lam2015], and the function `get_reference` returns the entry for a key. The function `validate_database` returns the list of problems it found, and an empty list means that the database is well formed:

```python
>>> from amplituhedron.research.references import get_reference, validate_database
>>> get_reference("Lam2015").title
'Totally nonnegative Grassmannian and Grassmann polytopes'
>>> validate_database()
[]

```

## Searching

The function `search_references` finds entries by a word in their text, by a tag, by an author or by a year. The example below finds the entries that list an author named Postnikov:

```python
>>> from amplituhedron.research.references import search_references
>>> [reference.key for reference in search_references(author="Postnikov")]
['ArkaniHamedEtAl2016', 'Postnikov2006']

```

## Rendering a bibliography

The function `bibliography_markdown` renders a list of keys as a bibliography for a reader, with one line for each source and its arXiv number where there is one. The example renders one entry, and the trailing newline is removed by the printing:

```python
>>> from amplituhedron.research.citations import bibliography_markdown
>>> print(bibliography_markdown(["Postnikov2006"]), end="")
- `Postnikov2006`: A. Postnikov (2006). Total positivity, Grassmannians, and networks. preprint. arXiv:math/0609764.

```

The function `to_bibtex` writes the same entry as a BibTeX record, so that a reader can import it into a reference manager. The first line of the record gives its type and key:

```python
>>> from amplituhedron.research.citations import to_bibtex
>>> from amplituhedron.research.references import get_reference
>>> to_bibtex(get_reference("Postnikov2006")).splitlines()[0]
'@misc{Postnikov2006,'

```

## Citations in the documentation

A citation in the text of a page is a key in square brackets, such as [Postnikov2006] for the cell counts in the benchmark page. The citations in the docstrings of the code are read by the function `references_for_module`, which lists the keys that one module cites, and `all_cited_keys` collects them across the package. The function `uncited_keys` lists the entries of the database that no module cites.

## Status

The database lists sources, and it does not make a mathematical statement of its own. A citation supports a statement only in the place where it is given, and the status of each statement is recorded in {doc}`the status of statements <../02-mathematics/08_status_of_statements>`. The API pages for the modules on this page are {doc}`references <../api/generated/amplituhedron.research.references>` and {doc}`citations <../api/generated/amplituhedron.research.citations>`.
