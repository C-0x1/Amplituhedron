/**
 * Amplituhedron REST client: a zero-dependency ES module for Node 20+ and modern browsers.
 *
 * Every method returns the response envelope of the server, `{ ok, result, status, references }`,
 * so the status label of each computation (exact, theorem, unverified, ...) stays visible.
 * Matrices are arrays of rows whose entries are integers or "p/q" strings; BigInt entries are
 * accepted and sent as decimal strings, because JSON has no BigInt.
 *
 * @example
 * import { AmplituhedronClient } from "amplituhedron-client";
 * const lab = new AmplituhedronClient({ baseUrl: "http://127.0.0.1:8000" });
 * const { result, status } = await lab.countCells(2, 5);
 * console.log(result.count, status); // 131 exact
 */

/** Error raised for a non-2xx response or a response with `ok: false`. */
export class AmplituhedronError extends Error {
  /**
   * @param {string} message A human-readable description.
   * @param {{ status?: number, payload?: unknown }} [details] The HTTP status and the decoded body.
   */
  constructor(message, { status = 0, payload = null } = {}) {
    super(message);
    this.name = "AmplituhedronError";
    this.status = status;
    this.payload = payload;
  }
}

/**
 * Parse an exact rational written as "p/q" (or an integer) into reduced BigInt parts.
 *
 * The denominator is positive and the sign sits in the numerator, so `fraction("-6/4")`
 * gives `{ num: -3n, den: 2n }`.
 *
 * @param {string | number | bigint} text The value to parse.
 * @returns {{ num: bigint, den: bigint }} The reduced fraction.
 * @throws {AmplituhedronError} If the text is not an integer or a "p/q" fraction, or q is zero.
 */
export function fraction(text) {
  const source = typeof text === "bigint" ? text.toString() : String(text).trim();
  const match = /^([+-]?\d+)(?:\/([+-]?\d+))?$/.exec(source);
  if (match === null) {
    throw new AmplituhedronError(`not an exact rational: ${JSON.stringify(text)}`);
  }
  let num = BigInt(match[1]);
  let den = match[2] === undefined ? 1n : BigInt(match[2]);
  if (den === 0n) {
    throw new AmplituhedronError("a rational needs a non-zero denominator");
  }
  if (den < 0n) {
    num = -num;
    den = -den;
  }
  const divisor = gcd(num < 0n ? -num : num, den);
  return { num: num / divisor, den: den / divisor };
}

function gcd(a, b) {
  let x = a;
  let y = b;
  while (y !== 0n) {
    [x, y] = [y, x % y];
  }
  return x === 0n ? 1n : x;
}

/** Replace BigInt values by decimal strings, recursively, so that the value can be serialised. */
function encodeBigInts(value) {
  if (typeof value === "bigint") {
    return value.toString();
  }
  if (Array.isArray(value)) {
    return value.map(encodeBigInts);
  }
  if (value !== null && typeof value === "object") {
    return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, encodeBigInts(item)]));
  }
  return value;
}

/** The client of the REST API. */
export class AmplituhedronClient {
  /**
   * @param {object} [options]
   * @param {string} [options.baseUrl] The address of the server, without a trailing path.
   * @param {typeof fetch} [options.fetch] The fetch implementation; defaults to the global one.
   * @param {Record<string, string>} [options.headers] Extra headers sent with every request.
   */
  constructor({ baseUrl = "http://127.0.0.1:8000", fetch = globalThis.fetch, headers = {} } = {}) {
    this.baseUrl = String(baseUrl).replace(/\/+$/, "");
    this.fetch = fetch;
    this.headers = { ...headers };
  }

  /**
   * Send one request and return the decoded envelope.
   *
   * @private
   * @param {string} method The HTTP method.
   * @param {string} path The path, starting with a slash.
   * @param {unknown} [body] A JSON body; BigInt values are encoded as strings.
   * @param {URLSearchParams} [query] Query parameters.
   * @returns {Promise<object>} The envelope `{ ok, result, status, references }`.
   * @throws {AmplituhedronError} On a non-2xx response or a body with `ok: false`.
   */
  async request(method, path, body, query) {
    const url = `${this.baseUrl}${path}${query && query.toString() ? `?${query.toString()}` : ""}`;
    const init = {
      method,
      headers: { Accept: "application/json", ...this.headers },
    };
    if (body !== undefined) {
      init.headers["Content-Type"] = "application/json";
      init.body = JSON.stringify(encodeBigInts(body));
    }
    const response = await this.fetch(url, init);
    let payload = null;
    try {
      payload = await response.json();
    } catch {
      payload = null;
    }
    if (!response.ok || payload === null || payload.ok !== true) {
      const message = payload && payload.message ? payload.message : `request failed with status ${response.status}`;
      throw new AmplituhedronError(message, { status: response.status, payload });
    }
    return payload;
  }

  /** Liveness check and the version of the server. @returns {Promise<object>} */
  health() {
    return this.request("GET", "/health");
  }

  /**
   * The feature catalogue.
   * @param {{ kind?: "core" | "research" | "ai" }} [options]
   * @returns {Promise<object>}
   */
  features({ kind } = {}) {
    const query = new URLSearchParams();
    if (kind !== undefined) {
      query.set("kind", kind);
    }
    return this.request("GET", "/v1/features", undefined, query);
  }

  /**
   * Every maximal minor of a k x n matrix, exactly.
   * @param {Array<Array<number | string | bigint>>} matrix The rows of the matrix.
   * @returns {Promise<object>}
   */
  minors(matrix) {
    return this.request("POST", "/v1/grassmannian/minors", { rows: matrix });
  }

  /**
   * Classify a matrix for positivity: its minors, their signs and any violations.
   * @param {Array<Array<number | string | bigint>>} matrix The rows of the matrix.
   * @returns {Promise<object>}
   */
  classify(matrix) {
    return this.request("POST", "/v1/grassmannian/classify", { rows: matrix });
  }

  /**
   * The positroid cell that contains a totally nonnegative matrix.
   * @param {Array<Array<number | string | bigint>>} matrix The rows of the matrix.
   * @returns {Promise<object>}
   */
  cellOfMatrix(matrix) {
    return this.request("POST", "/v1/cells/of-matrix", { rows: matrix });
  }

  /**
   * The number of positroid cells of the positive Grassmannian Gr(k, n).
   * @param {number} k The rank.
   * @param {number} n The number of columns.
   * @returns {Promise<object>}
   */
  countCells(k, n) {
    const query = new URLSearchParams({ k: String(k), n: String(n) });
    return this.request("GET", "/v1/cells/count", undefined, query);
  }

  /**
   * Whether the point Y lies in the amplituhedron, given the external data Z when it is supplied.
   *
   * The server needs the number of external points `n` and the rank `k`, so both are required here.
   *
   * @param {object} input
   * @param {number} input.n The number of external points.
   * @param {number} input.k The rank.
   * @param {number} [input.m] The parameter m (2 or 4); defaults to 2.
   * @param {Array<Array<number | string | bigint>>} input.Y The rows of the point Y.
   * @param {Array<Array<number | string | bigint>> | null} [input.Z] The rows of the external data Z.
   * @returns {Promise<object>}
   */
  membership({ n, k, m = 2, Y, Z = null }) {
    const body = { n, k, m, Y: { rows: Y }, Z: Z === null ? null : { rows: Z } };
    return this.request("POST", "/v1/tree/membership", body);
  }

  /**
   * The canonical form of the polygon with the given counter-clockwise vertices, at a point.
   * @param {object} input
   * @param {Array<[number | string, number | string]>} input.points The vertices, counter-clockwise.
   * @param {[number | string, number | string]} input.at The point at which to evaluate.
   * @returns {Promise<object>}
   */
  polygonForm({ points, at }) {
    return this.request("POST", "/v1/forms/polygon", { points, at });
  }

  /**
   * The MHV amplitude with negative helicities i and j, for random rational kinematics of n particles.
   *
   * The server draws the kinematics from `seed`, so the value is reproducible. The argument
   * `twistors` of the planned interface is not accepted by the server and is not offered here.
   *
   * @param {object} input
   * @param {number} input.n The number of particles, from 4 to 12.
   * @param {number} input.i The first negative-helicity label, from 1 to n.
   * @param {number} input.j The second negative-helicity label, different from i.
   * @param {number} [input.seed] The seed of the kinematics; defaults to 0.
   * @returns {Promise<object>}
   */
  mhv({ n, i, j, seed = 0 }) {
    return this.request("POST", "/v1/amplitudes/mhv", { n, i, j, seed });
  }

  /**
   * The benchmark catalogue, or the outcome of one benchmark when `key` is given.
   * @param {{ key?: string }} [options]
   * @returns {Promise<object>}
   */
  benchmarks({ key } = {}) {
    const query = new URLSearchParams();
    if (key !== undefined) {
      query.set("key", key);
    }
    return this.request("GET", "/v1/benchmarks", undefined, query);
  }

  /**
   * Ask the laboratory assistant a question. The answer carries its label, and it is never
   * presented as verified unless the server computed it.
   * @param {string} question The question in plain words.
   * @param {{ maxSteps?: number }} [options]
   * @returns {Promise<object>}
   */
  ask(question, { maxSteps } = {}) {
    const body = { question };
    if (maxSteps !== undefined) {
      body.max_steps = maxSteps;
    }
    return this.request("POST", "/v1/ai/ask", body);
  }

  /** The tools the assistant may call, with their status and parameters. @returns {Promise<object>} */
  tools() {
    return this.request("GET", "/v1/ai/tools");
  }
}
