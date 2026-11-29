/**
 * Type declarations of the Amplituhedron REST client.
 *
 * Every method resolves to the response envelope of the server. The status label of each
 * computation is kept in `status`, using the labels of the library (exact, theorem, unverified, ...).
 */

/** An entry of a matrix: an integer, a "p/q" string, or a BigInt. */
export type Scalar = number | string | bigint;

/** A matrix as an array of rows. */
export type Matrix = Scalar[][];

/** An exact rational with a positive denominator and a reduced form. */
export interface Fraction {
  num: bigint;
  den: bigint;
}

/** The envelope of a successful response. */
export interface ApiResult<T = unknown> {
  ok: true;
  result: T;
  /** The status label of the result, or null when the endpoint does not label it. */
  status: string | null;
  references: string[];
}

/** The body of a failed request. */
export interface ApiErrorBody {
  ok: false;
  error: string;
  message: string;
}

/** Error raised for a non-2xx response or a body with `ok: false`. */
export class AmplituhedronError extends Error {
  constructor(message: string, details?: { status?: number; payload?: unknown });
  /** The HTTP status code, or 0 when no response was received. */
  status: number;
  /** The decoded body, when there was one. */
  payload: unknown;
}

/** Parse an exact rational written as "p/q" or an integer into reduced BigInt parts. */
export function fraction(text: string | number | bigint): Fraction;

/** Options of the client. */
export interface ClientOptions {
  /** The server address; defaults to http://127.0.0.1:8000. */
  baseUrl?: string;
  /** The fetch implementation; defaults to the global fetch. */
  fetch?: typeof fetch;
  /** Extra headers sent with every request. */
  headers?: Record<string, string>;
}

export interface HealthResult {
  status: "ok";
  version: string;
}

export interface FeatureRow {
  id: string;
  title: string;
  kind: string;
  status: string;
}

export interface MinorsResult {
  k: number;
  n: number;
  minors: Record<string, string>;
}

export interface ClassifyResult {
  classification: string;
  num_minors: number;
  num_zero: number;
  min_abs_nonzero: string | null;
  global_sign: number | null;
  violations: unknown[];
}

export interface CellResult {
  k: number;
  n: number;
  window: number[];
  dimension: number;
  length: number;
  loops: number[];
  coloops: number[];
}

export interface CellCountResult {
  k: number;
  n: number;
  count: number;
}

export interface MembershipInput {
  n: number;
  k: number;
  m?: number;
  Y: Matrix;
  Z?: Matrix | null;
}

export interface MembershipResult {
  inside: boolean;
  k: number;
  m: number;
  orientation: string;
  flip_count: number;
  var: string;
  required_flips: number;
  nonpositive_brackets: unknown[];
}

export interface PolygonInput {
  points: Array<[number | string, number | string]>;
  at: [number | string, number | string];
}

export interface PolygonResult {
  value: string;
  inside: boolean;
}

export interface MhvInput {
  n: number;
  i: number;
  j: number;
  seed?: number;
}

export interface MhvResult {
  helicities: number[];
  value: string;
}

export interface BenchmarkRow {
  key: string;
  title: string;
  status: string;
  references: string[];
}

export interface BenchmarkOutcome {
  key: string;
  value: unknown;
  expected: unknown;
  passed: boolean;
}

export interface AskResult {
  text: string;
  label: string;
  provider: string;
  model: string;
  feature: string | null;
  warnings: string[];
  citations: unknown[];
}

export interface ToolRow {
  name: string;
  description: string;
  status: string;
  module: string;
  parameters: unknown;
}

/** The client of the REST API. */
export class AmplituhedronClient {
  constructor(options?: ClientOptions);
  baseUrl: string;
  fetch: typeof fetch;
  headers: Record<string, string>;

  /** Send one request and return the decoded envelope. */
  private request<T = unknown>(
    method: "GET" | "POST",
    path: string,
    body?: unknown,
    query?: URLSearchParams,
  ): Promise<ApiResult<T>>;

  health(): Promise<ApiResult<HealthResult>>;
  features(options?: { kind?: "core" | "research" | "ai" }): Promise<ApiResult<FeatureRow[]>>;
  minors(matrix: Matrix): Promise<ApiResult<MinorsResult>>;
  classify(matrix: Matrix): Promise<ApiResult<ClassifyResult>>;
  cellOfMatrix(matrix: Matrix): Promise<ApiResult<CellResult>>;
  countCells(k: number, n: number): Promise<ApiResult<CellCountResult>>;
  membership(input: MembershipInput): Promise<ApiResult<MembershipResult>>;
  polygonForm(input: PolygonInput): Promise<ApiResult<PolygonResult>>;
  mhv(input: MhvInput): Promise<ApiResult<MhvResult>>;
  benchmarks(options?: { key?: string }): Promise<ApiResult<BenchmarkRow[] | BenchmarkOutcome>>;
  ask(question: string, options?: { maxSteps?: number }): Promise<ApiResult<AskResult>>;
  tools(): Promise<ApiResult<ToolRow[]>>;
}
