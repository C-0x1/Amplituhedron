# Automatic discovery

Several parts of the laboratory are found from the code itself, so that no list has to be kept up to date by hand. A module declares the catalogue features it implements, a function registered as a tool appears in the manifest, the command-line commands are read from the parser, the REST routes are read from the application, and the figures are recorded in a manifest. This page explains each mechanism and checks it with an example.

## Features

A module declares the catalogue features it implements in a tuple named `__features__`. The catalogue is the data file `src/amplituhedron/data/features.json`, in which each feature has an identifier, a kind, a category and a title. The status of a feature and the modules that implement it are derived from the source tree. The function `implemented_features` reads the declarations in the package and maps each feature identifier to the modules that declare it:

```python
>>> from amplituhedron.core.features import implemented_features
>>> "AI02" in implemented_features()
True

```

The identifier `AI02` is titled provider auto-detection and explicit selection, and the module that declares it is the assistant's configuration module.

## Tools

A tool is a function registered with the decorator `tool`, which is defined in the toolkit of the assistant. The package manifest lists every registered tool by name, and the example below checks three of them:

```python
>>> from amplituhedron.ai.manifest import capability_manifest
>>> tools = {tool["name"] for tool in capability_manifest()["tools"]}
>>> {"count_cells", "classify_positivity", "membership"} <= tools
True

```

## Commands

The command-line parser is a tree of sub-commands. The manifest records each command with its help text, so the list of commands can be compared with the parser. The example checks that the assistant command is recorded:

```python
>>> commands = capability_manifest()["cli"]
>>> any(entry["command"] == "amplituhedron ai" for entry in commands)
True

```

## Routes

The REST application takes its routes from the route modules, which are the health route and the mathematical, scientific and assistant routes. The function `route_modules` lists them. The OpenAPI document that is committed to the repository must match the application's routes, and a test fails when the two differ:

```python
>>> from amplituhedron.server.app import route_modules
>>> {"health", "ai"} <= set(route_modules())
True

```

## Figures and pages

The figures of the documentation are drawn by the gallery modules, and each one is recorded in a manifest with its identifier, title, caption, alt text, source module and size. The features page and the gallery page of the documentation are written when the documentation is built, from the catalogue and the figure manifest, so neither is edited by hand.

## Plugins

A plugin declares its registrations through the plugin interface, with calls such as `add_tool` and `add_method`. Loading a plugin returns a record of what it registered and whether loading succeeded, so a failed plugin is reported and does not stop the others.

## Status

The discovery mechanisms are checks on the code and the manifest, and they carry no mathematical status. The API pages for this page are {doc}`features <../api/generated/amplituhedron.core.features>`, {doc}`toolkit <../api/generated/amplituhedron.ai.toolkit>` and {doc}`manifest <../api/generated/amplituhedron.ai.manifest>`. The related notebook is `notebooks/22_independent_verification_benchmarking.ipynb`.
