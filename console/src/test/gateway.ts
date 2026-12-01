import { runtime } from '../api/request';

/** The principals a test run signs in as, seeded by the Rust harness next to a real gateway
 * process: the URL and the credentials arrive as one JSON value. */
export interface Credentials {
  email: string;
  password: string;
}

export interface Seed {
  base_url: string;
  admin: Credentials;
  member: Credentials & { team_id: string; user_id: string };
  org_admin: Credentials & { team_id: string; org_id: string; user_id: string };
  /** A user with no grant at all: holds no permission. */
  bare: Credentials;
}

export function seed(): Seed {
  const raw = process.env['LITELLM_CONSOLE_SEED'];
  if (raw === undefined || raw === '') {
    throw new Error('LITELLM_CONSOLE_SEED is not set: run these tests through the Rust harness');
  }
  return JSON.parse(raw) as Seed;
}

/** What a browser keeps for one site: Node's `fetch` has no cookie jar, so this stands in. */
export class CookieJar {
  private readonly cookies = new Map<string, string>();

  header(): string {
    return [...this.cookies].map(([name, value]) => `${name}=${value}`).join('; ');
  }

  store(setCookie: string): void {
    const [pair = '', ...attributes] = setCookie.split(';').map((part) => part.trim());
    const at = pair.indexOf('=');
    if (at < 0) return;
    const name = pair.slice(0, at);
    const value = pair.slice(at + 1);
    const gone =
      value === '' || attributes.some((a) => a.toLowerCase() === 'max-age=0');
    if (gone) this.cookies.delete(name);
    else this.cookies.set(name, value);
    // A script can read the cookies the server did not mark HttpOnly.
    if (!attributes.some((a) => a.toLowerCase() === 'httponly')) {
      document.cookie = gone ? `${name}=; max-age=0; path=/` : `${name}=${value}; path=/`;
    }
  }
}

/** A `fetch` that keeps the gateway's cookies and sends them back, as a browser would for
 * `credentials: 'same-origin'`; `credentials: 'omit'` calls get none. */
export function jarFetch(jar: CookieJar): typeof fetch {
  return async (input, init) => {
    const headers = new Headers(init?.headers);
    const cookie = jar.header();
    if (init?.credentials !== 'omit' && cookie !== '') headers.set('cookie', cookie);
    const resp = await globalThis.fetch(input, { ...init, headers, redirect: 'manual' });
    if (init?.credentials !== 'omit') {
      for (const line of resp.headers.getSetCookie()) jar.store(line);
    }
    return resp;
  };
}

/** Points the API layer at the seeded gateway with a fresh, empty cookie jar. */
export function connectGateway(): Seed {
  const gateway = seed();
  clearBrowserCookies();
  runtime.base = gateway.base_url;
  runtime.fetch = jarFetch(new CookieJar());
  runtime.onUnauthorized = undefined;
  runtime.onLicenseRequired = undefined;
  return gateway;
}

export function clearBrowserCookies(): void {
  for (const part of document.cookie.split(';')) {
    const name = part.split('=')[0]?.trim();
    if (name !== undefined && name !== '') document.cookie = `${name}=; max-age=0; path=/`;
  }
}
