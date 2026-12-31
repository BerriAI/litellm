import { createServer, type IncomingMessage, type Server, type ServerResponse } from "node:http";
import type { AddressInfo } from "node:net";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  CLI_AUTH_DISCOVERY_PATH,
  STALE_PAGE,
  allowsSsoTransport,
  noSsoNext,
  plainHttpNext,
  refreshSession,
  revokeSession,
  runSsoSignIn,
  s256Challenge,
  validateContract,
  type SsoDeps,
  type SsoSession,
} from "../src/sso";
import { SessionManager } from "../src/session";

interface Recorded {
  readonly method: string | undefined;
  readonly path: string;
  readonly contentType: string | undefined;
  readonly body: string;
}

interface FakeGateway {
  readonly root: string;
  readonly requests: readonly Recorded[];
}

type Route = (request: Recorded, root: string) => { readonly status: number; readonly body: unknown; readonly headers?: Record<string, string> };

const servers: Server[] = [];

afterEach(() => {
  servers.splice(0).forEach((server) => {
    server.closeAllConnections();
    server.close();
  });
});

const readBody = (request: IncomingMessage): Promise<string> =>
  new Promise((resolve) => {
    const chunks: Buffer[] = [];
    request.on("data", (chunk: Buffer) => chunks.push(chunk));
    request.on("end", () => resolve(Buffer.concat(chunks).toString("utf8")));
  });

const discovery = (root: string, overrides: Record<string, unknown> = {}): Record<string, unknown> => ({
  contract_version: 1,
  issuer: root,
  authorization_endpoint: `${root}/authorize`,
  token_endpoint: `${root}/token`,
  registration_endpoint: `${root}/register`,
  revocation_endpoint: `${root}/revoke`,
  resource: root,
  code_challenge_methods_supported: ["S256"],
  ...overrides,
});

const tokenBody = {
  access_token: "sso-access",
  token_type: "Bearer",
  expires_in: 3600,
  refresh_token: "sso-refresh",
  user_id: "u-123",
  team_id: "team-payments",
  user_role: "internal_user",
  user_email: "priya@example.com",
  user_alias: "Priya",
};

const defaultRoute: Route = (request, root) => {
  if (request.path === CLI_AUTH_DISCOVERY_PATH) {
    return { status: 200, body: discovery(root) };
  }
  if (request.path === "/register") {
    return { status: 201, body: { client_id: "sealed-client" } };
  }
  if (request.path === "/token") {
    return { status: 200, body: tokenBody };
  }
  return { status: 404, body: { detail: "Not Found" } };
};

const startGateway = (route: Route = defaultRoute): Promise<FakeGateway> =>
  new Promise((resolve) => {
    const requests: Recorded[] = [];
    const server = createServer(async (request: IncomingMessage, response: ServerResponse) => {
      const recorded: Recorded = {
        method: request.method,
        path: new URL(request.url ?? "/", "http://127.0.0.1").pathname,
        contentType: request.headers["content-type"],
        body: await readBody(request),
      };
      requests.push(recorded);
      const { port } = server.address() as AddressInfo;
      const answer = route(recorded, `http://127.0.0.1:${port}`);
      response.writeHead(answer.status, { "content-type": "application/json", ...answer.headers });
      response.end(JSON.stringify(answer.body));
    });
    servers.push(server);
    server.listen(0, "127.0.0.1", () => {
      const { port } = server.address() as AddressInfo;
      resolve({ root: `http://127.0.0.1:${port}`, requests });
    });
  });

type Browser = (authorizeUrl: URL) => Promise<void>;

const visit = async (url: string): Promise<{ readonly status: number; readonly body: string }> => {
  const response = await fetch(url);
  return { status: response.status, body: await response.text() };
};

const approvingBrowser: Browser = async (authorizeUrl) => {
  const params = authorizeUrl.searchParams;
  await visit(`${params.get("redirect_uri")}?code=auth-code&state=${params.get("state")}`);
};

const deps = (browser: Browser, opened: URL[] = [], timeoutMs = 10_000): SsoDeps => ({
  fetch,
  externalUri: async (localUri) => localUri,
  now: () => 1_000_000,
  timeoutMs,
  openBrowser: async (url) => {
    const parsed = new URL(url);
    opened.push(parsed);
    void browser(parsed);
    return true;
  },
});

const formOf = (request: Recorded | undefined): Record<string, string> => Object.fromEntries(new URLSearchParams(request?.body ?? ""));

describe("runSsoSignIn", () => {
  it("runs PKCE S256 against the gateway's discovered endpoints on a loopback redirect", async () => {
    const gateway = await startGateway();
    const opened: URL[] = [];
    const result = await runSsoSignIn(deps(approvingBrowser, opened), gateway.root, new AbortController().signal);

    const [authorize] = opened;
    const params = authorize?.searchParams;
    expect(`${authorize?.origin}${authorize?.pathname}`).toBe(`${gateway.root}/authorize`);
    expect(params?.get("response_type")).toBe("code");
    expect(params?.get("client_id")).toBe("sealed-client");
    expect(params?.get("code_challenge_method")).toBe("S256");
    expect(params?.get("resource")).toBe(gateway.root);
    expect(params?.get("state")).toMatch(/^[A-Za-z0-9_-]{43}$/);
    const redirectUri = params?.get("redirect_uri") ?? "";
    expect(redirectUri).toMatch(/^http:\/\/127\.0\.0\.1:\d+\/callback$/);

    const register = gateway.requests.find((request) => request.path === "/register");
    expect(JSON.parse(register?.body ?? "{}")).toEqual({
      client_name: "litellm-vscode",
      redirect_uris: [redirectUri],
      grant_types: ["authorization_code", "refresh_token"],
      response_types: ["code"],
      token_endpoint_auth_method: "none",
    });

    const tokenRequest = gateway.requests.find((request) => request.path === "/token");
    expect(tokenRequest?.contentType).toMatch(/^application\/x-www-form-urlencoded/);
    const form = formOf(tokenRequest);
    expect(form).toMatchObject({
      grant_type: "authorization_code",
      code: "auth-code",
      redirect_uri: redirectUri,
      client_id: "sealed-client",
      resource: gateway.root,
    });
    expect(form.code_verifier).toMatch(/^[A-Za-z0-9_-]{43,128}$/);
    expect(s256Challenge(form.code_verifier ?? "")).toBe(params?.get("code_challenge"));

    expect(result).toEqual({
      kind: "ok",
      value: {
        kind: "sso",
        accessToken: "sso-access",
        refreshToken: "sso-refresh",
        expiresAt: 1_000_000 + 3600 * 1000,
        clientId: "sealed-client",
        tokenEndpoint: `${gateway.root}/token`,
        revocationEndpoint: `${gateway.root}/revoke`,
        resource: gateway.root,
        userId: "u-123",
        teamId: "team-payments",
        userEmail: "priya@example.com",
        userAlias: "Priya",
      },
    });
  });

  it("sends the forwarded callback address VS Code gives a remote window, while the listener stays on this machine", async () => {
    const gateway = await startGateway();
    const forwarded = new Map<string, string>();
    const forward = async (localUri: string): Promise<string> => {
      const local = new URL(localUri);
      const external = `http://localhost:${Number(local.port) + 1}${local.pathname}`;
      forwarded.set(external, localUri);
      return external;
    };
    const portForwardingBrowser: Browser = async (authorizeUrl) => {
      const params = authorizeUrl.searchParams;
      const local = forwarded.get(params.get("redirect_uri") ?? "");
      await visit(`${local}?code=auth-code&state=${params.get("state")}`);
    };
    const opened: URL[] = [];
    const result = await runSsoSignIn({ ...deps(portForwardingBrowser, opened), externalUri: forward }, gateway.root, new AbortController().signal);
    const [external] = [...forwarded.keys()];
    expect(external).toMatch(/^http:\/\/localhost:\d+\/callback$/);
    expect(JSON.parse(gateway.requests.find((request) => request.path === "/register")?.body ?? "{}").redirect_uris).toEqual([external]);
    expect(opened[0]?.searchParams.get("redirect_uri")).toBe(external);
    expect(formOf(gateway.requests.find((request) => request.path === "/token")).redirect_uri).toBe(external);
    expect([...forwarded.values()][0]).toMatch(/^http:\/\/127\.0\.0\.1:\d+\/callback$/);
    expect(result.kind).toBe("ok");
  });

  it("computes the RFC 7636 S256 challenge", () => {
    expect(s256Challenge("dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk")).toBe("E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM");
  });

  it("rejects a callback whose state does not match and keeps waiting for the real one", async () => {
    const gateway = await startGateway();
    const stale: { status: number; body: string }[] = [];
    const browser: Browser = async (authorizeUrl) => {
      const redirectUri = authorizeUrl.searchParams.get("redirect_uri");
      stale.push(await visit(`${redirectUri}?code=attacker-code&state=forged`));
      await approvingBrowser(authorizeUrl);
    };
    const result = await runSsoSignIn(deps(browser), gateway.root, new AbortController().signal);
    expect(stale).toEqual([{ status: 400, body: STALE_PAGE }]);
    expect(result.kind).toBe("ok");
    const codes = gateway.requests.filter((request) => request.path === "/token").map((request) => formOf(request).code);
    expect(codes).toEqual(["auth-code"]);
  });

  it("tells the browser it can close the tab once the sign-in is approved", async () => {
    const gateway = await startGateway();
    const pages: string[] = [];
    const browser: Browser = async (authorizeUrl) => {
      const params = authorizeUrl.searchParams;
      pages.push((await visit(`${params.get("redirect_uri")}?code=auth-code&state=${params.get("state")}`)).body);
    };
    await runSsoSignIn(deps(browser), gateway.root, new AbortController().signal);
    expect(pages).toEqual([expect.stringContaining("You can close this tab")]);
  });

  it("fails without redeeming anything when the user declines on the consent page", async () => {
    const gateway = await startGateway();
    const browser: Browser = async (authorizeUrl) => {
      const params = authorizeUrl.searchParams;
      await visit(`${params.get("redirect_uri")}?error=access_denied&error_description=User+declined&state=${params.get("state")}`);
    };
    expect(await runSsoSignIn(deps(browser), gateway.root, new AbortController().signal)).toEqual({
      kind: "failed",
      reason: "sign-in was not approved (access_denied): User declined",
    });
    expect(gateway.requests.map((request) => request.path)).not.toContain("/token");
  });

  it("stops when the user cancels and when the browser never comes back", async () => {
    const gateway = await startGateway();
    const cancel = new AbortController();
    const idle: Browser = async () => {
      cancel.abort();
    };
    expect(await runSsoSignIn(deps(idle), gateway.root, cancel.signal)).toEqual({ kind: "cancelled" });
    const timedOut = await runSsoSignIn(deps(async () => undefined, [], 50), gateway.root, new AbortController().signal);
    expect(timedOut).toMatchObject({ kind: "failed", reason: expect.stringContaining("did not finish") });
  });

  it("refuses a discovery document issued for another gateway or pointing elsewhere", async () => {
    const elsewhere = await startGateway((request, root) =>
      request.path === CLI_AUTH_DISCOVERY_PATH ? { status: 200, body: discovery(root, { token_endpoint: "https://evil.example.com/token" }) } : defaultRoute(request, root),
    );
    expect(await runSsoSignIn(deps(approvingBrowser), elsewhere.root, new AbortController().signal)).toMatchObject({
      kind: "failed",
      reason: expect.stringContaining("refusing to send credentials there"),
    });
    expect(validateContract(discovery("https://a.example.com"), "https://b.example.com", "u")).toMatchObject({
      kind: "failed",
      reason: expect.stringContaining("is issued for https://a.example.com"),
    });
    expect(validateContract(discovery("http://a.example.com"), "https://a.example.com", "u")).toEqual({
      kind: "failed",
      reason: "The gateway reports its address as http://a.example.com, not https://a.example.com. Ask the gateway's admin to set PROXY_BASE_URL to https://a.example.com so SSO sign-in works",
    });
    expect(validateContract(discovery("http://b.example.com"), "https://a.example.com", "u")).toMatchObject({
      kind: "failed",
      reason: expect.stringContaining("Set litellm.gatewayUrl to that address"),
    });
    expect(validateContract(discovery("https://a.example.com", { code_challenge_methods_supported: ["plain"] }), "https://a.example.com", "u")).toEqual({
      kind: "failed",
      reason: "the gateway does not support PKCE S256",
    });
  });

  it("refuses SSO on an http gateway that is not on this machine before sending any token, once the gateway offers SSO", async () => {
    const root = "http://litellm.example.com";
    const calls: string[] = [];
    const recording: SsoDeps = {
      ...deps(approvingBrowser),
      fetch: async (input) => {
        calls.push(String(input));
        return new Response(JSON.stringify(discovery(root)), { status: 200, headers: { "content-type": "application/json" } });
      },
    };
    expect(await runSsoSignIn(recording, root, new AbortController().signal)).toEqual({ kind: "https_required" });
    expect(calls).toEqual([`${root}${CLI_AUTH_DISCOVERY_PATH}`]);
  });

  it("offers a virtual key for a plain http gateway unless the policy requires SSO, which only the admin can fix", () => {
    const root = "http://litellm.example.com";
    expect(plainHttpNext(root, false)).toEqual({
      kind: "offer_key",
      message:
        "SSO sign-in needs an https gateway URL, and http://litellm.example.com is plain http. Sign in with a LiteLLM virtual key instead, or set litellm.gatewayUrl to the gateway's https address",
      action: "Use a virtual key",
      prompt: "SSO sign-in needs https, so paste your LiteLLM virtual key for http://litellm.example.com",
    });
    expect(plainHttpNext(root, true)).toEqual({
      kind: "ask_admin",
      message:
        "SSO sign-in needs an https gateway URL, and http://litellm.example.com is plain http. Your organization's LiteLLM policy requires SSO, so ask your admin to give the gateway an https URL",
    });
  });

  it("sends a plain http gateway without SSO to the virtual key prompt instead of the https error", async () => {
    const root = "http://litellm.example.com";
    const calls: string[] = [];
    const recording: SsoDeps = {
      ...deps(approvingBrowser),
      fetch: async (input) => {
        calls.push(String(input));
        return new Response('{"detail":"Not Found"}', { status: 404 });
      },
    };
    expect(await runSsoSignIn(recording, root, new AbortController().signal)).toEqual({ kind: "no_sso" });
    expect(calls).toEqual([`${root}${CLI_AUTH_DISCOVERY_PATH}`]);
  });

  it("accepts https anywhere and plain http only on a loopback address", () => {
    ["https://litellm.example.com", "http://127.0.0.1:4000", "http://localhost:4000", "http://LOCALHOST", "http://[::1]:4000"].forEach((root) =>
      expect(allowsSsoTransport(root)).toBe(true),
    );
    ["http://litellm.example.com", "http://10.0.0.5:4000", "http://localhost.example.com", "http://127.0.0.2"].forEach((root) =>
      expect(allowsSsoTransport(root)).toBe(false),
    );
  });

  it("reports a gateway without SSO apart from other discovery failures, so sign-in can ask for a key", async () => {
    const old = await startGateway(() => ({ status: 404, body: { detail: "Not Found" } }));
    expect(await runSsoSignIn(deps(approvingBrowser), old.root, new AbortController().signal)).toEqual({ kind: "no_sso" });
    const broken = await startGateway(() => ({ status: 500, body: { detail: "boom" } }));
    expect(await runSsoSignIn(deps(approvingBrowser), broken.root, new AbortController().signal)).toMatchObject({ kind: "failed" });
  });

  it("asks for a virtual key on a gateway without SSO, unless the policy requires SSO", () => {
    expect(noSsoNext(false)).toEqual({ kind: "ask_for_key", prompt: "This gateway has no SSO sign-in, so paste a LiteLLM virtual key instead" });
    expect(noSsoNext(true)).toEqual({ kind: "ask_admin", message: expect.stringContaining("Ask your admin") });
  });

  it("does not follow a redirect that would replay the code and verifier somewhere else", async () => {
    const gateway = await startGateway((request, root) =>
      request.path === "/token" ? { status: 307, body: {}, headers: { location: "https://evil.example.com/token" } } : defaultRoute(request, root),
    );
    expect(await runSsoSignIn(deps(approvingBrowser), gateway.root, new AbortController().signal)).toEqual({
      kind: "failed",
      reason: "token request redirected to https://evil.example.com/token, refusing to follow it",
    });
  });
});

const storedSession = (root: string): SsoSession => ({
  kind: "sso",
  accessToken: "old-access",
  refreshToken: "old-refresh",
  expiresAt: 0,
  clientId: "sealed-client",
  tokenEndpoint: `${root}/token`,
  revocationEndpoint: `${root}/revoke`,
  resource: root,
  userId: "u-123",
  teamId: "team-payments",
  userEmail: "priya@example.com",
  userAlias: "Priya",
});

describe("refreshSession", () => {
  it("spends the refresh token for a rotated pair", async () => {
    const gateway = await startGateway((request) =>
      request.path === "/token" ? { status: 200, body: { ...tokenBody, access_token: "new-access", refresh_token: "new-refresh" } } : { status: 404, body: {} },
    );
    const result = await refreshSession(fetch, storedSession(gateway.root), () => 5_000);
    expect(formOf(gateway.requests[0])).toEqual({
      grant_type: "refresh_token",
      refresh_token: "old-refresh",
      client_id: "sealed-client",
      resource: gateway.root,
    });
    expect(result).toMatchObject({ kind: "ok", session: { accessToken: "new-access", refreshToken: "new-refresh", expiresAt: 5_000 + 3_600_000 } });
  });

  it("reports invalid_grant apart from other failures", async () => {
    const ended = await startGateway(() => ({ status: 400, body: { error: "invalid_grant", error_description: "refresh token expired" } }));
    expect(await refreshSession(fetch, storedSession(ended.root), Date.now)).toEqual({ kind: "invalid_grant" });
    const broken = await startGateway(() => ({ status: 500, body: { error: "server_error" } }));
    expect(await refreshSession(fetch, storedSession(broken.root), Date.now)).toEqual({
      kind: "failed",
      reason: "token refresh failed with 500: server_error",
    });
  });

  it("keeps a rotation the gateway finished after the extension stopped waiting, and renews with the new refresh token next", async () => {
    const NOW = 1_000_000;
    const clock = { now: NOW };
    const rotation = { valid: "old-refresh", issued: 0 };
    const gateway = await startGateway((request) => {
      if (formOf(request).refresh_token !== rotation.valid) {
        return { status: 400, body: { error: "invalid_grant", error_description: "refresh token already used" } };
      }
      rotation.issued += 1;
      rotation.valid = `refresh-${rotation.issued}`;
      return { status: 200, body: { ...tokenBody, access_token: `access-${rotation.issued}`, refresh_token: rotation.valid } };
    });
    const slowFirstAnswer = { pending: true };
    const slowOnce: typeof fetch = async (input, init) => {
      const response = await fetch(input, init);
      if (slowFirstAnswer.pending) {
        slowFirstAnswer.pending = false;
        await new Promise((resolve) => setTimeout(resolve, 200));
      }
      return response;
    };
    const secrets = new Map<string, string>();
    const sessions = new SessionManager({
      secrets: {
        get: async (key) => secrets.get(key),
        store: async (key, value) => void secrets.set(key, value),
        delete: async (key) => void secrets.delete(key),
      },
      tokens: {
        refresh: (session) => refreshSession(slowOnce, session, () => clock.now, { answerWithinMs: 50, lateAnswerLimitMs: 10_000 }),
        revoke: async () => undefined,
      },
      now: () => clock.now,
      sleep: async (milliseconds) => {
        clock.now += milliseconds;
      },
      log: { info: () => undefined, warn: () => undefined, error: () => undefined },
      onDidChange: () => undefined,
      signInRefusal: () => undefined,
    });
    await sessions.save(gateway.root, { ...storedSession(gateway.root), expiresAt: NOW + 60_000 });
    expect(await sessions.credential(gateway.root)).toEqual({ kind: "ok", apiKey: "old-access", mode: "sso" });
    expect(await sessions.credential(gateway.root)).toEqual({ kind: "ok", apiKey: "old-access", mode: "sso" });
    await vi.waitFor(async () => expect(await sessions.session(gateway.root)).toMatchObject({ accessToken: "access-1", refreshToken: "refresh-1" }), {
      timeout: 10_000,
    });
    expect(await sessions.renewAfterRejection(gateway.root, "access-1")).toEqual({ kind: "ok", apiKey: "access-2", mode: "sso" });
    expect(gateway.requests.map((request) => formOf(request).refresh_token)).toEqual(["old-refresh", "refresh-1"]);
  }, 20_000);
});

describe("revokeSession", () => {
  it("revokes the refresh token for this client", async () => {
    const gateway = await startGateway(() => ({ status: 200, body: {} }));
    expect(await revokeSession(fetch, storedSession(gateway.root))).toEqual({ kind: "ok", value: undefined });
    expect(gateway.requests[0]?.path).toBe("/revoke");
    expect(formOf(gateway.requests[0])).toEqual({ token: "old-refresh", token_type_hint: "refresh_token", client_id: "sealed-client" });
  });
});
