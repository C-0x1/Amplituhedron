# Amplituhedron example plugin

This folder holds a small, installable plugin for Amplituhedron. It shows the three things a plugin
usually does: add an algorithm to a cross-validated task, add an experiment task, and advertise itself
so that the library finds it without any code change.

## What it adds

| Kind | Name | Purpose |
|---|---|---|
| Method for the task `det` | `laplace` | Determinant by cofactor expansion, exact for integers and rationals |
| Experiment task | `laplace-check` | Draws a random integer matrix and checks that every determinant method agrees |

## Writing a plugin

A plugin is any module or object with a `name`, a `version` and a callable `register(api)`.
Upper-case `NAME` and `VERSION` attributes are accepted for modules, as in this example.
`register` receives a `PluginAPI` and should use only its methods:

- `add_method(task, name, fn, exact=True)` adds an algorithm to a cross-validated task.
- `add_task(name, fn)` adds an experiment task.
- `add_benchmark(name, compute, kind, tolerance, description)` adds a regression benchmark.
- `add_figure(id, title, caption, alt, make)` adds a figure to the catalogue.
- `add_tool(name, description, fn, schema)` holds a tool for the AI layer.
- `add_parameterization(name, fn)` adds a named parameterization.

Every call is recorded. If `register` raises, the registrations made so far are rolled back, and the
failure is reported without affecting other plugins.

## Installing the example

```bash
pip install ./examples/plugin_example
```

Then, from Python:

```python
from amplituhedron.plugins.registry import discover_plugins, loaded_plugins

discover_plugins()
for info in loaded_plugins():
    print(info.name, info.status, info.registered)
```

## Loading without installing

```python
from amplituhedron.plugins.registry import load_plugin

info = load_plugin("examples/plugin_example/amp_example_plugin.py")
print(info.status, info.registered)
```

## Removing plugins

`unload_all()` rolls back every plugin's registrations and forgets the load attempts.
