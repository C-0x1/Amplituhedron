# Writing plugins

A plugin adds to the laboratory without changing its source. A plugin is an object with a name, a version and a `register` method, and the laboratory calls that method with an API object through which the plugin adds tools, tasks and benchmarks. Plugins are loaded from installed packages that advertise them in an entry point group, or from an object given directly, and a plugin that fails to load is reported without stopping the others.

## The interface

A plugin must satisfy three rules. Its name is a simple identifier, its version is a non-empty string, and its `register` method is callable with one argument, the API object. The function `validate_plugin` checks these rules and returns the name and the version when they hold:

```python
>>> from amplituhedron.plugins.interface import validate_plugin
>>> class Demo:
...     name = "demo_plugin"
...     version = "0.1.0"
...     def register(self, api):
...         pass
>>> validate_plugin(Demo())
('demo_plugin', '0.1.0')

```

An object without a callable `register` is rejected with a validation error, and the error says what is missing.

## Entry points

An installed package advertises its plugins in the entry point group named by the constant `ENTRY_POINT_GROUP`. The function `discover_plugins` reads that group and loads every plugin it finds, and the function `loaded_plugins` lists the plugins that were loaded in the current process:

```python
>>> from amplituhedron.plugins.registry import ENTRY_POINT_GROUP
>>> ENTRY_POINT_GROUP
'amplituhedron.plugins'

```

A package declares the entry point in its own packaging metadata, under that group name, and it points the name at a module or an object that satisfies the interface above.

## The example plugin

The example below registers one tool with the API object. The tool is a plain function, and the plugin reports it by name when it is loaded. Loading the plugin reports its status and the names it registered:

```python
>>> from amplituhedron.plugins.registry import load_plugin
>>> class Greeter:
...     name = "greeter"
...     version = "0.1.0"
...     def register(self, api):
...         api.add_tool("greet", "Return a greeting for a name.", lambda who: f"hello, {who}")
>>> info = load_plugin(Greeter())
>>> info.status, info.registered
('loaded', ('tool:greet',))

```

A plugin that fails is reported, not raised. An object that is not a plugin gives a record with the status `failed` and the reason:

```python
>>> failed = load_plugin(object())
>>> failed.status
'failed'
>>> failed.error
'a plugin must provide a callable register(api)'

```

The API object records every change it makes, so a plugin that fails part-way can be rolled back with the method `rollback`, and the laboratory is left as it was before the plugin was loaded.

## Status

Plugins add code, and the laboratory does not check the mathematics of that code. A plugin's results carry the status that the plugin gives them, and the plugin interface itself makes no mathematical claim. The API pages for this page are {doc}`interface <../api/generated/amplituhedron.plugins.interface>` and {doc}`registry <../api/generated/amplituhedron.plugins.registry>`. The related notebook is `notebooks/22_independent_verification_benchmarking.ipynb`.
