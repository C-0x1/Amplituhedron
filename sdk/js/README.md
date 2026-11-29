# amplituhedron-client

A zero-dependency JavaScript client for the Amplituhedron REST API. It runs on Node 20 and later, and in modern browsers, with typed declarations in `index.d.ts`.

Every method resolves to the server's envelope, `{ ok, result, status, references }`. The `status` field carries the label of the computation (for example `exact`, `theorem`, or `unverified`), so a number is never shown without its status.

## Install

```bash
npm install amplituhedron-client
```

The package has no runtime dependencies. Start the server from the Python package with `python -m amplituhedron.server.app`. It listens on `http://127.0.0.1:8000`.

## Node example

```js
import { AmplituhedronClient, fraction } from "amplituhedron-client";

const lab = new AmplituhedronClient({ baseUrl: "http://127.0.0.1:8000" });

const cells = await lab.countCells(2, 5);
console.log(cells.result.count, cells.status); // 131 exact

const verdict = await lab.classify([
  [1, 0, -1, -2],
  [0, 1, 3, 4],
]);
console.log(verdict.result.classification, verdict.status);

console.log(fraction("-6/4")); // { num: -3n, den: 2n }
```

## Browser example

```html
<script type="module">
  import { AmplituhedronClient, AmplituhedronError } from "./amplituhedron.js";

  const lab = new AmplituhedronClient({ baseUrl: "http://127.0.0.1:8000" });

  try {
    const { result, status } = await lab.countCells(2, 4);
    document.querySelector("#cells").textContent = `${result.count} cells (${status})`;
  } catch (error) {
    if (error instanceof AmplituhedronError) {
      document.querySelector("#cells").textContent = `Server error ${error.status}: ${error.message}`;
    }
  }
</script>
<p id="cells">Loading...</p>
```

The server does not send cross-origin (CORS) headers in this version, so a browser page must be served from the same origin as the API or through a proxy. Extra headers, such as an authorisation header, can be passed through the `headers` option.

## Methods

| Method | Request | Returns |
| --- | --- | --- |
| `health()` | `GET /health` | server status and version |
| `features({ kind })` | `GET /v1/features` | the feature catalogue |
| `minors(matrix)` | `POST /v1/grassmannian/minors` | every maximal minor |
| `classify(matrix)` | `POST /v1/grassmannian/classify` | positivity classification |
| `cellOfMatrix(matrix)` | `POST /v1/cells/of-matrix` | the positroid cell |
| `countCells(k, n)` | `GET /v1/cells/count` | the number of cells of Gr(k, n) |
| `membership({ n, k, m, Y, Z })` | `POST /v1/tree/membership` | membership in the amplituhedron |
| `polygonForm({ points, at })` | `POST /v1/forms/polygon` | the canonical form of a polygon |
| `mhv({ n, i, j, seed })` | `POST /v1/amplitudes/mhv` | an MHV amplitude |
| `benchmarks({ key })` | `GET /v1/benchmarks` | the benchmark list, or one outcome |
| `ask(question, { maxSteps })` | `POST /v1/ai/ask` | a labelled answer from the assistant |
| `tools()` | `GET /v1/ai/tools` | the assistant's tools |

Matrices are arrays of rows. Entries may be integers, `"p/q"` strings, or BigInt values.

## Errors

A non-2xx response, or a body with `ok: false`, raises an `AmplituhedronError`. Its `status` field holds the HTTP status code, and its `payload` field holds the decoded body. Invalid input gives status 422, and a missing optional dependency on the server gives 503.

## Tests

```bash
npm test
```

The tests use `node:test` with an injected fake `fetch`, so they need neither a server nor a network connection.

## Licence

MIT.
