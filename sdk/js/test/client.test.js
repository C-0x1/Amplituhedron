/**
 * Tests of the client with an injected fake fetch: no server and no network.
 */

import { test } from "node:test";
import assert from "node:assert/strict";

import { AmplituhedronClient, AmplituhedronError, fraction } from "../amplituhedron.js";

/**
 * A fake fetch that records each call and answers with a fixed status and body.
 *
 * @param {number} status The HTTP status to answer with.
 * @param {unknown} body The JSON body to answer with; a string is sent as raw text.
 */
function fakeFetch(status, body) {
  const calls = [];
  const fetch = async (url, init) => {
    calls.push({ url, init });
    const text = typeof body === "string" ? body : JSON.stringify(body);
    return {
      ok: status >= 200 && status < 300,
      status,
      json: async () => JSON.parse(text),
    };
  };
  return { fetch, calls };
}

const OK = { ok: true, result: { status: "ok" }, status: null, references: [] };

test("health sends a GET to /health without a body", async () => {
  const { fetch, calls } = fakeFetch(200, OK);
  const client = new AmplituhedronClient({ baseUrl: "http://example.test/", fetch });
  const envelope = await client.health();
  assert.equal(calls[0].url, "http://example.test/health");
  assert.equal(calls[0].init.method, "GET");
  assert.equal(calls[0].init.body, undefined);
  assert.deepEqual(envelope, OK);
});

test("the default base URL is the local server", async () => {
  const { fetch, calls } = fakeFetch(200, OK);
  await new AmplituhedronClient({ fetch }).health();
  assert.equal(calls[0].url, "http://127.0.0.1:8000/health");
});

test("countCells puts k and n in the query string", async () => {
  const { fetch, calls } = fakeFetch(200, { ok: true, result: { k: 2, n: 5, count: 131 }, status: "exact", references: [] });
  const envelope = await new AmplituhedronClient({ fetch }).countCells(2, 5);
  assert.equal(calls[0].url, "http://127.0.0.1:8000/v1/cells/count?k=2&n=5");
  assert.equal(calls[0].init.method, "GET");
  assert.equal(envelope.result.count, 131);
  assert.equal(envelope.status, "exact");
});

test("features passes the kind filter only when it is given", async () => {
  const { fetch, calls } = fakeFetch(200, OK);
  const client = new AmplituhedronClient({ fetch });
  await client.features();
  await client.features({ kind: "research" });
  assert.equal(calls[0].url, "http://127.0.0.1:8000/v1/features");
  assert.equal(calls[1].url, "http://127.0.0.1:8000/v1/features?kind=research");
});

test("matrices are sent as JSON rows of exact entries", async () => {
  const { fetch, calls } = fakeFetch(200, OK);
  const client = new AmplituhedronClient({ fetch });
  const matrix = [
    [1, 0, -1, -2],
    ["3/2", 1, 3, 4],
  ];
  await client.classify(matrix);
  assert.equal(calls[0].url, "http://127.0.0.1:8000/v1/grassmannian/classify");
  assert.equal(calls[0].init.method, "POST");
  assert.equal(calls[0].init.headers["Content-Type"], "application/json");
  assert.deepEqual(JSON.parse(calls[0].init.body), { rows: matrix });
});

test("BigInt entries are encoded as decimal strings", async () => {
  const { fetch, calls } = fakeFetch(200, OK);
  await new AmplituhedronClient({ fetch }).minors([[1n, 0n], [0n, 12345678901234567890n]]);
  assert.deepEqual(JSON.parse(calls[0].init.body), { rows: [["1", "0"], ["0", "12345678901234567890"]] });
});

test("membership sends Y, Z, n, k and m in the planned body", async () => {
  const { fetch, calls } = fakeFetch(200, OK);
  await new AmplituhedronClient({ fetch }).membership({
    n: 5,
    k: 2,
    Y: [[-5, -20, -70, -254], [13, 39, 129, 453]],
    Z: null,
  });
  assert.equal(calls[0].url, "http://127.0.0.1:8000/v1/tree/membership");
  assert.deepEqual(JSON.parse(calls[0].init.body), {
    n: 5,
    k: 2,
    m: 2,
    Y: { rows: [[-5, -20, -70, -254], [13, 39, 129, 453]] },
    Z: null,
  });
});

test("polygonForm and mhv send their fields", async () => {
  const { fetch, calls } = fakeFetch(200, OK);
  const client = new AmplituhedronClient({ fetch });
  await client.polygonForm({ points: [[0, 0], [1, 1], [2, 4]], at: [1, 2] });
  await client.mhv({ n: 4, i: 1, j: 2 });
  assert.deepEqual(JSON.parse(calls[0].init.body), { points: [[0, 0], [1, 1], [2, 4]], at: [1, 2] });
  assert.equal(calls[1].url, "http://127.0.0.1:8000/v1/amplitudes/mhv");
  assert.deepEqual(JSON.parse(calls[1].init.body), { n: 4, i: 1, j: 2, seed: 0 });
});

test("benchmarks and ask use the query string and the body the server expects", async () => {
  const { fetch, calls } = fakeFetch(200, OK);
  const client = new AmplituhedronClient({ fetch });
  await client.benchmarks({ key: "mhv-4" });
  await client.ask("how many cells does Gr(2, 5) have?", { maxSteps: 4 });
  assert.equal(calls[0].url, "http://127.0.0.1:8000/v1/benchmarks?key=mhv-4");
  assert.equal(calls[1].url, "http://127.0.0.1:8000/v1/ai/ask");
  assert.deepEqual(JSON.parse(calls[1].init.body), { question: "how many cells does Gr(2, 5) have?", max_steps: 4 });
});

test("tools is a GET to the assistant tool list", async () => {
  const { fetch, calls } = fakeFetch(200, OK);
  await new AmplituhedronClient({ fetch }).tools();
  assert.equal(calls[0].url, "http://127.0.0.1:8000/v1/ai/tools");
  assert.equal(calls[0].init.method, "GET");
});

test("a 422 response becomes an AmplituhedronError with status and payload", async () => {
  const payload = { ok: false, error: "invalid_request", message: "rows: must not be empty" };
  const { fetch } = fakeFetch(422, payload);
  const client = new AmplituhedronClient({ fetch });
  await assert.rejects(
    () => client.minors([]),
    (error) => {
      assert.ok(error instanceof AmplituhedronError);
      assert.equal(error.name, "AmplituhedronError");
      assert.equal(error.status, 422);
      assert.deepEqual(error.payload, payload);
      assert.equal(error.message, "rows: must not be empty");
      return true;
    },
  );
});

test("a 200 response with ok false is also an error", async () => {
  const { fetch } = fakeFetch(200, { ok: false, error: "x", message: "odd" });
  await assert.rejects(() => new AmplituhedronClient({ fetch }).health(), AmplituhedronError);
});

test("a body that is not JSON is an error with a null payload", async () => {
  const { fetch } = fakeFetch(502, "<html>bad gateway</html>");
  await assert.rejects(
    () => new AmplituhedronClient({ fetch }).health(),
    (error) => error.status === 502 && error.payload === null,
  );
});

test("extra headers are sent with every request", async () => {
  const { fetch, calls } = fakeFetch(200, OK);
  await new AmplituhedronClient({ fetch, headers: { Authorization: "Bearer token" } }).health();
  assert.equal(calls[0].init.headers.Authorization, "Bearer token");
  assert.equal(calls[0].init.headers.Accept, "application/json");
});

test("fraction parses p/q and integers into reduced BigInt parts", () => {
  assert.deepEqual(fraction("3/7"), { num: 3n, den: 7n });
  assert.deepEqual(fraction("-6/4"), { num: -3n, den: 2n });
  assert.deepEqual(fraction("6/-4"), { num: -3n, den: 2n });
  assert.deepEqual(fraction("5"), { num: 5n, den: 1n });
  assert.deepEqual(fraction(0), { num: 0n, den: 1n });
  assert.deepEqual(fraction(7n), { num: 7n, den: 1n });
});

test("fraction rejects a zero denominator and malformed text", () => {
  assert.throws(() => fraction("1/0"), AmplituhedronError);
  assert.throws(() => fraction("one half"), AmplituhedronError);
  assert.throws(() => fraction("1.5"), AmplituhedronError);
});
