import { isUnsafeMethod, readCsrfToken } from '../auth/csrf';
import { ApiError, toApiError } from './errors';
import { etagOf } from './etag';

/** The seams of the API layer: where the gateway is, which `fetch` reaches it, and what the app
 * does on a 401 or a `license_required`. Tests point `base` and `fetch` at a real gateway. */
export const runtime: {
  base: string;
  fetch: typeof fetch;
  onUnauthorized: (() => void) | undefined;
  onLicenseRequired: ((feature: string) => void) | undefined;
} = {
  base: '',
  fetch: (...args) => globalThis.fetch(...args),
  onUnauthorized: undefined,
  onLicenseRequired: undefined,
};

export interface RequestOptions {
  body?: unknown;
  /** The quoted version of the last read (see `ifMatchOf`). */
  ifMatch?: string;
  idempotencyKey?: string;
  /** Extra request headers (the lockout confirmation). */
  headers?: Readonly<Record<string, string>>;
  signal?: AbortSignal;
}

export interface Reply<T> {
  data: T;
  etag: string | undefined;
}

function jsonHeaders(opts: RequestOptions): Headers {
  const headers = new Headers({ accept: 'application/json' });
  if (opts.body !== undefined) headers.set('content-type', 'application/json');
  if (opts.ifMatch !== undefined) headers.set('if-match', opts.ifMatch);
  if (opts.idempotencyKey !== undefined) headers.set('idempotency-key', opts.idempotencyKey);
  for (const [name, value] of Object.entries(opts.headers ?? {})) headers.set(name, value);
  return headers;
}

async function parse<T>(resp: Response): Promise<Reply<T>> {
  if (!resp.ok) {
    const error = await toApiError(resp);
    if (error.status === 401) runtime.onUnauthorized?.();
    const feature = error.licenseFeature;
    if (feature !== undefined) runtime.onLicenseRequired?.(feature);
    throw error;
  }
  const data = resp.status === 204 ? undefined : ((await resp.json()) as unknown);
  return { data: data as T, etag: etagOf(resp) };
}

/** A management call: same origin, session cookie, and the CSRF token on unsafe methods only. */
export async function request<T>(
  method: string,
  path: string,
  opts: RequestOptions = {},
): Promise<Reply<T>> {
  const headers = jsonHeaders(opts);
  if (isUnsafeMethod(method)) {
    const token = readCsrfToken();
    if (token !== undefined) headers.set('x-csrf-token', token);
  }
  const init: RequestInit = { method, headers, credentials: 'same-origin' };
  if (opts.body !== undefined) init.body = JSON.stringify(opts.body);
  if (opts.signal !== undefined) init.signal = opts.signal;
  return parse<T>(await runtime.fetch(`${runtime.base}${path}`, init));
}

/** A data-plane call (playground, assistant): never a cookie, always the caller's Bearer key. */
export async function dataPlaneRequest<T>(
  method: string,
  url: string,
  bearer: string,
  opts: RequestOptions = {},
): Promise<Reply<T>> {
  const headers = jsonHeaders(opts);
  headers.set('authorization', `Bearer ${bearer}`);
  const init: RequestInit = { method, headers, credentials: 'omit' };
  if (opts.body !== undefined) init.body = JSON.stringify(opts.body);
  if (opts.signal !== undefined) init.signal = opts.signal;
  return parse<T>(await runtime.fetch(url, init));
}

export { ApiError };
