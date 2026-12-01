import { request } from '../../api/request';
import type { RequestOptions } from '../../api/request';
import type { Field, Submit } from './types';

export type Values = Readonly<Record<string, string>>;

/** The path with each `{name}` taken from `source`, escaped as one path segment. */
export function fillPath(path: string, source: Readonly<Record<string, unknown>>): string {
  return path.replace(/\{(\w+)\}/g, (_, name: string) => {
    const value = source[name];
    if (typeof value !== 'string' && typeof value !== 'number') {
      throw new FieldError(name);
    }
    return encodeURIComponent(String(value));
  });
}

export function pathParams(path: string): string[] {
  return [...path.matchAll(/\{(\w+)\}/g)].map((match) => match[1] ?? '');
}

/** A form value that could not be turned into what the field asks for. */
export class FieldError extends Error {
  readonly field: string;

  constructor(field: string) {
    super(`invalid field: ${field}`);
    this.name = 'FieldError';
    this.field = field;
  }
}

function typed(field: Field, raw: string): unknown {
  switch (field.type ?? 'text') {
    case 'number': {
      const value = Number(raw);
      if (!Number.isFinite(value)) throw new FieldError(field.name);
      return value;
    }
    case 'bool':
      return raw === 'true';
    case 'list':
      return raw
        .split(',')
        .map((item) => item.trim())
        .filter((item) => item !== '');
    case 'json':
    case 'secret_json':
      try {
        return JSON.parse(raw) as unknown;
      } catch {
        throw new FieldError(field.name);
      }
    default:
      return raw;
  }
}

/** The body a form makes: its typed, non-empty fields over the fixed body. Path fields stay out. */
export function bodyOf(submit: Submit, values: Values): Record<string, unknown> | undefined {
  const inPath = new Set(pathParams(submit.path));
  if (submit.ifMatchFrom !== undefined) inPath.add(submit.ifMatchFrom);
  const body: Record<string, unknown> = { ...(submit.body ?? {}) };
  for (const field of submit.fields ?? []) {
    if (inPath.has(field.name)) continue;
    const raw = values[field.name] ?? '';
    if (raw.trim() === '' && field.type !== 'bool') {
      if (field.required === true) throw new FieldError(field.name);
      continue;
    }
    const value = typed(field, raw);
    // A field named `body` holds the whole JSON object of the request, for resources whose shape
    // the gateway owns (provider kinds, policies).
    if (field.name === 'body' && field.type === 'json' && typeof value === 'object' && value !== null && !Array.isArray(value)) {
      Object.assign(body, value);
    } else {
      body[field.name] = value;
    }
  }
  if (submit.prefix !== undefined) {
    const held = body[submit.prefix.field];
    body[submit.prefix.field] = `${submit.prefix.value}${typeof held === 'string' ? held : ''}`;
  }
  return Object.keys(body).length === 0 && submit.method !== 'POST' ? undefined : body;
}

export interface Done {
  data: unknown;
  /** The secret the reply carried, when the write names one. */
  secret: string | undefined;
}

/** Performs one write: a fresh `Idempotency-Key` on every POST, the `If-Match` from the last read
 * when the write names one. The reply's secret is returned to the caller, never stored here. */
export async function perform(
  submit: Submit,
  values: Values,
  context: Readonly<Record<string, unknown>> = {},
): Promise<Done> {
  const source = { ...values, ...context };
  const path = fillPath(submit.path, source);
  const fromRow = Object.fromEntries((submit.rowFields ?? []).map((name) => [name, source[name]]));
  const typedBody = bodyOf(submit, values);
  const body = Object.keys(fromRow).length === 0 ? typedBody : { ...(typedBody ?? {}), ...fromRow };
  let ifMatch: string | undefined;
  if (submit.etagFrom !== undefined) {
    const read = await request<unknown>('GET', fillPath(submit.etagFrom, source));
    if (read.etag !== undefined) ifMatch = read.etag;
  }
  if (submit.ifMatchFrom !== undefined) {
    const held = source[submit.ifMatchFrom];
    if (typeof held !== 'string' && typeof held !== 'number') throw new FieldError(submit.ifMatchFrom);
    const version = String(held).trim();
    if (!/^\d+$/.test(version)) throw new FieldError(submit.ifMatchFrom);
    ifMatch = `"${version}"`;
  }
  const opts: RequestOptions = {};
  if (body !== undefined) opts.body = body;
  if (ifMatch !== undefined) opts.ifMatch = ifMatch;
  if (submit.method === 'POST') opts.idempotencyKey = crypto.randomUUID();
  const reply = await request<unknown>(submit.method, path, opts);
  const secret =
    submit.secret === undefined ? undefined : stringField(reply.data, submit.secret);
  return { data: reply.data, secret };
}

function stringField(data: unknown, name: string): string | undefined {
  if (typeof data !== 'object' || data === null) return undefined;
  const value = (data as Record<string, unknown>)[name];
  return typeof value === 'string' ? value : undefined;
}
