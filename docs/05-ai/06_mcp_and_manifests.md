# MCP server and manifests

This page explains how other assistants can use the laboratory: through the Model Context Protocol, through the `llms.txt` index that a language model reads first, and through the capability manifest that lists every tool, command and route. All three are generated from the package itself, so they cannot drift from the code without a test failing.

## The Model Context Protocol

The Model Context Protocol is a set of JSON-RPC messages over standard input and output. The laboratory's server answers the handshake, lists its tools and runs them. The command below starts the server for a client that launches it as a subprocess:

```bash
amplituhedron ai mcp
```

A client first sends an `initialize` request, and the server replies with its name, its capabilities and instructions. The handler below answers the request in the same way without a subprocess:

```python
>>> from amplituhedron.ai.mcp_server import handle
>>> reply = handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
>>> sorted(reply["result"])
['capabilities', 'instructions', 'protocolVersion', 'serverInfo']

```

A `tools/list` request returns the tools with their schemas, and a `tools/call` request runs one of them. Both read the same registry as the assistant, so an MCP client sees the same tools. The names include `count_cells`, which counts the positroid cells of a Grassmannian:

```python
>>> names = [tool["name"] for tool in handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})["result"]["tools"]]
>>> "count_cells" in names
True

```

A client that wants to know what a tool does reads its description and its schema from the same reply, so the description is the one the registry holds.

## The llms.txt index

The file `llms.txt` at the root of the repository is a short Markdown index for language models. It lists the install steps, the entry points, the tools, the conventions, the status labels and the documentation pages, and every link in it points to a file of the repository. The function `llms_text` returns the text, and its first line is the title:

```python
>>> from amplituhedron.ai.manifest import llms_text
>>> llms_text().splitlines()[0]
'# Amplituhedron'

```

## The capability manifest

The capability manifest is the same information as a JSON document. It holds the name and the version of the package, its packages and features, its tools, its command-line commands and its REST routes. The function `capability_manifest` builds it from the live registry:

```python
>>> from amplituhedron.ai.manifest import capability_manifest
>>> manifest = capability_manifest()
>>> manifest["name"]
'amplituhedron'
>>> sorted(manifest)[:4]
['answer_labels', 'cli', 'features', 'mcp']

```

The functions `write_llms_txt` and `write_manifest` write the two files to a path of the caller's choice, so a release can regenerate them. A stale `llms.txt` fails a test, which prints the command that regenerates it.

## Status

The manifest and the index are generated from the code, and the tests check that every tool is listed and that every link resolves, so they are exact computations about the repository. They describe the laboratory and carry no mathematical statement. The API pages for this section are {doc}`mcp_server <../api/generated/amplituhedron.ai.mcp_server>` and {doc}`manifest <../api/generated/amplituhedron.ai.manifest>`. The related notebook is `notebooks/22_independent_verification_benchmarking.ipynb`.
