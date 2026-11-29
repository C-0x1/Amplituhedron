# Changelog

All notable changes are recorded here. The format follows Keep a Changelog and the project uses semantic versioning.

## [0.1.0] - 2026-12-01

The first release: a computational laboratory for positive geometry and scattering amplitudes, with exact
arithmetic, a status label on every result, and reproducible experiments. The entries are grouped by engine.

### Foundation

- Exact rational linear algebra, parameter validation, subsets and permutations, seeded random streams and
  serialisation.
- The status scale `theorem`, `exact`, `certified`, `numeric`, `experimental`, `conjectural` and
  `ai-unverified`; a combined result takes the weakest status of its inputs.
- A feature catalogue whose implementation status is derived from the source tree, and automatic discovery
  of public names, commands, routes, tools and figures.

### Positive Grassmannian

- Exact maximal minors and Plücker coordinates, the Plücker relations, and positivity classification with a
  report that names every violation.
- Totally positive matrices from the moment curve, Vandermonde and Cauchy constructions, coordinate charts
  and transformations, duality and sampling.
- Minimal positivity tests on a cluster of minors, boundary detection and stability analysis.

### Positroids and plabic graphs

- Positroid cells as bounded affine permutations, decorated permutations, Grassmann necklaces, Le-diagrams
  and matroids, with conversions between them and the cell of a given matrix.
- Enumeration of all cells, cell dimensions, boundaries, the closure poset, symmetries and reference
  datasets with content hashes.
- Bridge decompositions, Le-diagram networks, plabic graphs with trips and face labels, and square moves.

### Tree amplituhedron

- Positive external data, the map Y = C Z, brackets and the Cauchy-Binet expansion.
- Membership by sign flips for m = 1, 2 and 4; the sufficiency of the m = 4 conditions is labelled as a
  conjecture.
- Cyclic polytopes, facets, strata, tilings, degenerations, point clouds and projections that state what
  they do not show.

### Canonical forms

- Exterior calculus, residues, and push-forwards of forms through the amplituhedron map (experimental).
- Exact canonical functions of simplices, polygons and polytopes, the adjoint, and forms of the k = 1 and
  m = 2 amplituhedra.
- Triangulations with a check that the canonical function does not depend on the triangulation.

### Amplitudes and kinematics

- Spinors, momentum twistors, dual coordinates and seeded exact kinematics.
- Parke-Taylor amplitudes, Berends-Giele recursion, R-invariants, amplitude identities, soft and collinear
  limits, and one-loop MHV integrands.
- A benchmark library of reference values, each with its status and sources.

### Integrals and cluster algebras

- Polylogarithms, symbols, iterated integrals, the box function, differential equations and Landau analysis.
- Quivers, seeds and mutations, exchange-graph exploration, the clusters of Gr(2, n) and cluster adjacency.

### Numerical, algebraic and high-performance methods

- Working-precision control, adaptive precision, conditioning, error propagation, interval certification
  and cross-validation between independent algorithms.
- The Plücker ideal, Gröbner bases, positroid varieties and numerical algebraic geometry.
- Batched and sparse kernels, an optional JAX backend, order-preserving parallel maps with deterministic
  seeds, and profiling with empirical scaling exponents.

### Experiments and research tools

- Experiment configurations, a runner, a registry, sweeps, comparison of runs and environment capture.
- A reference database, a catalogue of theorems and conjectures, citation export to BibTeX, pattern search,
  property testing, and reports in several formats.
- A conjecture notebook with safe falsifiers: a test can support or refute a conjecture and never makes it a
  theorem.

### Visualisation

- Static figures for matrices, posets, geometry, forms and physics in one palette, interactive 3D figures, a
  dashboard, animations and figure export.
- A gallery of 66 figures rendered from computed data by `scripts/make_figures.py`, with a manifest of
  captions and alternative text.

### Assistant

- An optional assistant for OpenAI, Anthropic, xAI and OpenAI-compatible servers, with an offline mock that
  is used when no key is set.
- Tool calling into the laboratory's exact functions, guardrails that label every answer as
  `verified-by-computation`, `cited`, `unverified` or `speculative`, and research copilots.
- Usage budgets, response caching, transcripts with redaction, a Model Context Protocol server, a capability
  manifest and `llms.txt`.
- Keys are read from the environment and are never printed.

### Interfaces

- The `Lab` facade for Python, the `amplituhedron` command line, a REST API with an OpenAPI document, and a
  JavaScript client with TypeScript declarations.
- A plugin interface, and export to LaTeX, Mathematica, Macaulay2 and Sage, and research bundles verified by
  SHA-256 digests.

### Documentation and notebooks

- Twenty-two research notebooks, generated from Jupytext sources and executed by the build.
- Documentation in eight sections: getting started, mathematics, algorithms, tutorials, the assistant,
  interfaces, architecture and research notes. Its examples run as doctests.

### Quality and verification

- A unit-test file for every module, structure tests, notebook tests, and a coverage requirement of 80
  percent; continuous integration on Python 3.11 to 3.14.
- `amplituhedron verify`, a functional self-test, with `--live` to check the assistant against a provider;
  `scripts/verify.sh` runs every check of the workflow in one command.
