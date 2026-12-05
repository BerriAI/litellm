/** The console's half of an MCP OAuth authorization it starts (user ruling 59, 2026-12-05): the
 * `state` of the authorization URL the gateway issued, kept in this tab's session storage until the
 * callback page takes it, and the one way the console leaves for another document. Nothing here
 * holds a code or a token. */

const PENDING_KEY = 'litellm.console.mcp_oauth.pending';
/** How long a started authorization is waited for in this tab. The gateway parks the flow under its
 * own, configured bound and refuses a late callback whatever this says. */
const PENDING_TTL_MS = 10 * 60 * 1000;
/** Where the callback page sends the reader back to when the pending entry names nowhere usable. */
export const DEFAULT_RETURN = '/mcp-servers';

export interface Pending {
  state: string;
  /** The console path (router path, same origin) the reader came from. */
  return_to: string;
  expires_at: number;
}

/** Leaving the console: tests replace `go` to see where the page would send the browser. */
export const browser: { go: (url: string) => void } = {
  go: (url) => window.location.assign(url),
};

/** Keeps the state of a started authorization; false when the browser refuses to keep it (the
 * flow is then not started, because its callback could not be checked). */
export function rememberPending(state: string, returnTo: string): boolean {
  const pending: Pending = { state, return_to: returnTo, expires_at: Date.now() + PENDING_TTL_MS };
  try {
    window.sessionStorage.setItem(PENDING_KEY, JSON.stringify(pending));
    return true;
  } catch {
    return false;
  }
}

/** Takes the pending authorization out of storage: it is removed whether or not it is usable, so a
 * state is checked at most once. Undefined when there is none, it is malformed or it expired. */
export function takePending(): Pending | undefined {
  let raw: string | null;
  try {
    raw = window.sessionStorage.getItem(PENDING_KEY);
    window.sessionStorage.removeItem(PENDING_KEY);
  } catch {
    return undefined;
  }
  if (raw === null) return undefined;
  let held: unknown;
  try {
    held = JSON.parse(raw) as unknown;
  } catch {
    return undefined;
  }
  if (typeof held !== 'object' || held === null) return undefined;
  const { state, return_to: returnTo, expires_at: expiresAt } = held as Record<string, unknown>;
  if (typeof state !== 'string' || state === '' || typeof returnTo !== 'string' || typeof expiresAt !== 'number') {
    return undefined;
  }
  return expiresAt > Date.now() ? { state, return_to: returnTo, expires_at: expiresAt } : undefined;
}

/** The `state` of an authorization URL the gateway issued, or undefined for a URL the console will
 * not follow: one that does not parse, is not https, or carries no state. */
export function stateOf(authorizationUrl: string): string | undefined {
  let url: URL;
  try {
    url = new URL(authorizationUrl);
  } catch {
    return undefined;
  }
  if (url.protocol !== 'https:') return undefined;
  const state = url.searchParams.get('state');
  return state === null || state === '' ? undefined : state;
}
