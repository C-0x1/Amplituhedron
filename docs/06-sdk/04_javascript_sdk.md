# JavaScript and TypeScript SDK

The JavaScript client is a small package with no runtime dependencies. It runs on Node 20 and later and in browsers, it calls the REST API of the previous page, and it ships type declarations for TypeScript. The package lives in the repository under `sdk/js`, and it is tested by its own test suite in the continuous integration workflow.

## Installing

From a checkout of the repository, the client is used directly from its folder. Its test suite runs with Node's built-in test runner:

```bash
cd sdk/js
npm test
```

The package declares its name, its version and its Node requirement in `package.json`. The Python tests read the same file, so the two cannot disagree about the package name or the minimum Node version:

```python
>>> import json
>>> from pathlib import Path
>>> import amplituhedron
>>> root = Path(amplituhedron.__file__).resolve().parents[2]
>>> package = json.loads((root / "sdk" / "js" / "package.json").read_text(encoding="utf-8"))
>>> package["name"], package["engines"]["node"]
('amplituhedron-client', '>=20')

```

## Calling the API

The client is a class. Its constructor takes the address of the server, which defaults to the local address of the REST server, and a method for each kind of request. The method `countCells` returns the envelope of the cell count, and the method `classify` returns the classification of a matrix:

```javascript
import { AmplituhedronClient } from "./amplituhedron.js";

const client = new AmplituhedronClient({ baseUrl: "http://127.0.0.1:8000" });
const reply = await client.countCells(2, 5);
console.log(reply.result.count, reply.status); // 131 "exact"
```

The methods follow the routes. They include `health`, `features`, `minors`, `classify`, `cellOfMatrix`, `membership`, `polygonForm`, `mhv`, `benchmarks`, `ask` and `tools`, and each of them returns the envelope, with its `ok` flag, `result`, `status` and `references`. An error from the server is raised as an `AmplituhedronError`, which carries the status code and the payload of the reply.

## Typing

The file `index.d.ts` declares the types of the client. A matrix is an array of rows of scalars, a scalar is a number, a string of the form `p/q`, or a big integer, and an exact rational is a pair of big integers with a positive denominator. The generic envelope type carries the result type as a parameter:

```python
>>> declarations = (root / "sdk" / "js" / "index.d.ts").read_text(encoding="utf-8")
>>> "export type Scalar = number | string | bigint;" in declarations
True
>>> "export interface ApiResult<T = unknown>" in declarations
True

```

Because a result is typed as the envelope, a program that uses `status` can check the label of a value before it uses the value, and a program written in TypeScript receives an error when it reads a field the envelope does not have.

## Status

The client does no mathematics of its own. It passes the requests to the server and returns the envelopes, so the labels it returns are the labels of the server, and the server's labels are those of the functions it calls. The checks on this page read files and are exact. The client's own tests run in the continuous integration workflow under the name `JavaScript SDK`, which runs the check script's `js` command. The related notebook is `notebooks/11_visualization.ipynb`.
