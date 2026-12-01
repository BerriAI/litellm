import { request } from '../api/request';

/** What the assistant may do on the management API. The catalog is an allowlist: a call the
 * model names outside it, or with an argument the entry does not declare, is refused before any
 * request is made. A `write` entry runs only after the user confirms it on a card. */
export type ArgKind = 'string' | 'number' | 'boolean';

export interface ArgSpec {
  kind: ArgKind;
  required: boolean;
  /** Where the argument goes: into the path, the query string or the JSON body. */
  in: 'path' | 'query' | 'body';
  description: string;
}

export interface Operation {
  name: string;
  kind: 'read' | 'write';
  method: 'GET' | 'POST';
  /** `{name}` segments are path arguments. */
  path: string;
  description: string;
  args: Record<string, ArgSpec>;
  /** Writes that create or act must carry an idempotency key. */
  idempotent: boolean;
}

const str = (description: string, where: ArgSpec['in'], required = false): ArgSpec => ({
  kind: 'string',
  required,
  in: where,
  description,
});
const num = (description: string, where: ArgSpec['in'], required = false): ArgSpec => ({
  kind: 'number',
  required,
  in: where,
  description,
});

export const OPERATIONS: readonly Operation[] = [
  {
    name: 'get_spend',
    kind: 'read',
    method: 'GET',
    path: '/admin/v1/spend',
    description: 'Spend for a period, optionally grouped.',
    args: {
      from: str('Start of the period, RFC 3339.', 'query'),
      to: str('End of the period, RFC 3339.', 'query'),
      group_by: str('Dimension to group by.', 'query'),
      limit: num('Rows to return.', 'query'),
    },
    idempotent: false,
  },
  {
    name: 'get_analytics',
    kind: 'read',
    method: 'GET',
    path: '/admin/v1/analytics/{report}',
    description: 'One analytics report by name.',
    args: {
      report: str('Report name.', 'path', true),
      from: str('Start of the period, RFC 3339.', 'query'),
      to: str('End of the period, RFC 3339.', 'query'),
    },
    idempotent: false,
  },
  {
    name: 'list_request_logs',
    kind: 'read',
    method: 'GET',
    path: '/admin/v1/request-logs',
    description: 'Recent request log rows the caller may see.',
    args: {
      limit: num('Rows to return.', 'query'),
      cursor: str('Page cursor.', 'query'),
      model: str('Model name filter.', 'query'),
    },
    idempotent: false,
  },
  {
    name: 'list_keys',
    kind: 'read',
    method: 'GET',
    path: '/admin/v1/keys',
    description: 'API keys the caller may see.',
    args: { limit: num('Rows to return.', 'query'), q: str('Name prefix.', 'query') },
    idempotent: false,
  },
  {
    name: 'list_teams',
    kind: 'read',
    method: 'GET',
    path: '/admin/v1/teams',
    description: 'Teams the caller may see.',
    args: { limit: num('Rows to return.', 'query'), q: str('Name prefix.', 'query') },
    idempotent: false,
  },
  {
    name: 'list_users',
    kind: 'read',
    method: 'GET',
    path: '/admin/v1/users',
    description: 'Users the caller may see.',
    args: { limit: num('Rows to return.', 'query'), q: str('Email prefix.', 'query') },
    idempotent: false,
  },
  {
    name: 'create_key',
    kind: 'write',
    method: 'POST',
    path: '/admin/v1/keys',
    description: 'Issue an API key for a team.',
    args: {
      team_id: str('Team id.', 'body', true),
      name: str('Key name.', 'body', true),
    },
    idempotent: true,
  },
  {
    name: 'revoke_key',
    kind: 'write',
    method: 'POST',
    path: '/admin/v1/keys/{key_id}/revoke',
    description: 'Revoke an API key.',
    args: { key_id: str('Key id.', 'path', true) },
    idempotent: true,
  },
  {
    name: 'create_budget_adjustment',
    kind: 'write',
    method: 'POST',
    path: '/admin/v1/budget-adjustments',
    description: 'Credit a budget account.',
    args: {
      scope_type: str('team, project, key or user.', 'body', true),
      scope_id: str('Id of that scope.', 'body', true),
      amount: num('Amount, greater than zero.', 'body', true),
      reason: str('Why, 1 to 1000 characters.', 'body', true),
    },
    idempotent: true,
  },
  {
    name: 'create_invitation',
    kind: 'write',
    method: 'POST',
    path: '/admin/v1/invitations',
    description: 'Invite a person to an organization or team.',
    args: {
      org_id: str('Organization id.', 'body', true),
      team_id: str('Team id.', 'body'),
      email: str('Invitee email.', 'body', true),
      role: str('Role to grant.', 'body', true),
    },
    idempotent: true,
  },
];

const SAFE_SEGMENT = /^[A-Za-z0-9_.-]{1,128}$/;

export class OperationError extends Error {}

export function operationNamed(name: string): Operation {
  const found = OPERATIONS.find((operation) => operation.name === name);
  if (found === undefined) throw new OperationError(`unknown operation: ${name}`);
  return found;
}

function checkKind(name: string, spec: ArgSpec, value: unknown): void {
  if (typeof value !== spec.kind) throw new OperationError(`argument ${name} must be ${spec.kind}`);
}

export interface Prepared {
  operation: Operation;
  method: string;
  path: string;
  body: Record<string, unknown> | undefined;
}

/** Turns the model's arguments into a request, or throws: unknown arguments, wrong types, missing
 * required ones and path segments that could leave the intended route are all refused. */
export function prepare(name: string, args: unknown): Prepared {
  const operation = operationNamed(name);
  if (typeof args !== 'object' || args === null || Array.isArray(args)) {
    throw new OperationError('arguments must be an object');
  }
  const given = args as Record<string, unknown>;
  for (const key of Object.keys(given)) {
    if (!(key in operation.args)) throw new OperationError(`unknown argument: ${key}`);
  }
  let path = operation.path;
  const query = new URLSearchParams();
  const body: Record<string, unknown> = {};
  for (const [key, spec] of Object.entries(operation.args)) {
    const value = given[key];
    if (value === undefined) {
      if (spec.required) throw new OperationError(`missing argument: ${key}`);
      continue;
    }
    checkKind(key, spec, value);
    if (spec.in === 'path') {
      if (typeof value !== 'string' || !SAFE_SEGMENT.test(value)) {
        throw new OperationError(`argument ${key} is not a valid path segment`);
      }
      path = path.replace(`{${key}}`, encodeURIComponent(value));
    } else if (spec.in === 'query') {
      query.set(key, String(value));
    } else {
      body[key] = value;
    }
  }
  const search = query.toString();
  return {
    operation,
    method: operation.method,
    path: search === '' ? path : `${path}?${search}`,
    body: operation.method === 'POST' ? body : undefined,
  };
}

/** Runs a prepared call on the management API as the signed-in user: the session cookie and the
 * CSRF token, so the server applies the same permissions and audit as a direct call. */
export async function execute(prepared: Prepared): Promise<unknown> {
  const opts: Parameters<typeof request>[2] = {};
  if (prepared.body !== undefined) opts.body = prepared.body;
  if (prepared.operation.idempotent) opts.idempotencyKey = crypto.randomUUID();
  const { data } = await request<unknown>(prepared.method, prepared.path, opts);
  return data;
}

/** The function-calling tool list for the model. Without the license only reads are offered. */
export function toolsFor(allowWrites: boolean) {
  return OPERATIONS.filter((operation) => allowWrites || operation.kind === 'read').map(
    (operation) => ({
      type: 'function' as const,
      function: {
        name: operation.name,
        description: operation.description,
        parameters: {
          type: 'object',
          additionalProperties: false,
          properties: Object.fromEntries(
            Object.entries(operation.args).map(([key, spec]) => [
              key,
              { type: spec.kind, description: spec.description },
            ]),
          ),
          required: Object.entries(operation.args)
            .filter(([, spec]) => spec.required)
            .map(([key]) => key),
        },
      },
    }),
  );
}
