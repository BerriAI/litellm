import { createHash, randomBytes } from "node:crypto";
import { createServer, type IncomingMessage, type ServerResponse } from "node:http";
import type { AddressInfo } from "node:net";
import { HTTP_TIMEOUT_MS, isRecord, optionalNumber, optionalString, parseJson, sendRequest, type HttpResult } from "./http";

export const CLI_AUTH_DISCOVERY_PATH = "/.well-known/litellm-cli-auth";
export const CALLBACK_PATH = "/callback";
export const SIGN_IN_TIMEOUT_MS = 5 * 60 * 1000;
export const CLIENT_NAME = "litellm-vscode";

export interface TokenEndpoints {
  readonly tokenEndpoint: string;
  readonly revocationEndpoint: string;
  readonly resource: string;
}

export interface CliAuthContract extends TokenEndpoints {
  readonly issuer: string;
  readonly authorizationEndpoint: string;
  readonly registrationEndpoint: string;
}

export interface SsoSession extends TokenEndpoints {
  readonly kind: "sso";
  readonly accessToken: string;
  readonly refreshToken: string;
  readonly expiresAt: number;
  readonly clientId: string;
  readonly userId: string | undefined;
  readonly teamId: string | undefined;
  readonly userEmail: string | undefined;
  readonly userAlias: string | undefined;
}

export type SsoResult<T> = { readonly kind: "ok"; readonly value: T } | { readonly kind: "failed"; readonly reason: string };

export type SignInResult = SsoResult<SsoSession> | { readonly kind: "cancelled" } | { readonly kind: "no_sso" } | { readonly kind: "https_required" };

export type Discovery = SsoResult<CliAuthContract> | { readonly kind: "no_sso" };

export type NoSsoNext = { readonly kind: "ask_for_key"; readonly prompt: string } | { readonly kind: "ask_admin"; readonly message: string };

export const NO_SSO_KEY_PROMPT = "This gateway has no SSO sign-in, so paste a LiteLLM virtual key instead";

export const noSsoNext = (ssoRequiredByPolicy: boolean): NoSsoNext =>
  ssoRequiredByPolicy
    ? {
        kind: "ask_admin",
        message:
          'This gateway has no SSO sign-in, but your organization\'s LiteLLM policy requires SSO. Ask your admin to turn on SSO sign-in on the gateway or to set litellm.signIn to "key" in the policy',
      }
    : { kind: "ask_for_key", prompt: NO_SSO_KEY_PROMPT };

export type SettledRefresh =
  | { readonly kind: "ok"; readonly session: SsoSession }
  | { readonly kind: "invalid_grant" }
  | { readonly kind: "failed"; readonly reason: string };

export type RefreshResult = SettledRefresh | { readonly kind: "still_waiting"; readonly reason: string; readonly answer: Promise<SettledRefresh> };

export interface RefreshTiming {
  readonly answerWithinMs: number;
  readonly lateAnswerLimitMs: number;
}

export const REFRESH_TIMING: RefreshTiming = { answerWithinMs: HTTP_TIMEOUT_MS, lateAnswerLimitMs: 2 * 60 * 1000 };

export type CallbackOutcome =
  | { readonly kind: "code"; readonly code: string }
  | { readonly kind: "denied"; readonly error: string; readonly description: string | undefined };

export interface Loopback {
  readonly redirectUri: string;
  readonly outcome: Promise<CallbackOutcome>;
  close(): void;
}

export interface SsoDeps {
  readonly fetch: typeof fetch;
  readonly openBrowser: (url: string) => Promise<boolean>;
  readonly externalUri: (localUri: string) => Promise<string>;
  readonly now: () => number;
  readonly timeoutMs: number;
}

const failed = (reason: string): { readonly kind: "failed"; readonly reason: string } => ({ kind: "failed", reason });

const canonicalUrl = (url: string): string | undefined => {
  try {
    const parsed = new URL(url);
    return parsed.protocol === "http:" || parsed.protocol === "https:" ? `${parsed.origin}${parsed.pathname.replace(/\/+$/, "")}` : undefined;
  } catch {
    return undefined;
  }
};

const originOf = (url: string): string | undefined => {
  try {
    return new URL(url).origin;
  } catch {
    return undefined;
  }
};

const errorDetail = (body: string): string => {
  const parsed = parseJson(body);
  const nested = isRecord(parsed) && isRecord(parsed.error) ? optionalString(parsed.error.message) : undefined;
  const detail = isRecord(parsed)
    ? (optionalString(parsed.error_description) ?? optionalString(parsed.error) ?? optionalString(parsed.detail) ?? nested)
    : undefined;
  return (detail ?? body).slice(0, 200);
};

const unexpected = (request: string, result: Exclude<HttpResult, { kind: "ok" }>): string => {
  switch (result.kind) {
    case "http_error":
      return `${request} failed with ${result.status}: ${errorDetail(result.body)}`;
    case "redirected":
      return `${request} redirected to ${result.location ?? "another address"}, refusing to follow it`;
    case "invalid_json":
      return `${request} returned a body that is not JSON`;
    case "unreachable":
      return `${request} could not reach the gateway: ${result.reason}`;
  }
};

const stringFields = <K extends string>(body: Record<string, unknown>, keys: readonly K[]): Record<K, string> | undefined => {
  const entries = keys.map((key) => [key, optionalString(body[key])] as const);
  return entries.every(([, value]) => value !== undefined) ? (Object.fromEntries(entries) as Record<K, string>) : undefined;
};

const CONTRACT_FIELDS = [
  "issuer",
  "authorization_endpoint",
  "token_endpoint",
  "registration_endpoint",
  "revocation_endpoint",
  "resource",
] as const;

const reportsHttpForHttps = (issuer: string, root: string): boolean => {
  try {
    const issued = new URL(issuer);
    const configured = new URL(root);
    return (
      issued.protocol === "http:" &&
      configured.protocol === "https:" &&
      issued.hostname === configured.hostname &&
      issued.pathname.replace(/\/+$/, "") === configured.pathname.replace(/\/+$/, "")
    );
  } catch {
    return false;
  }
};

const issuerMismatch = (issuer: string, root: string, url: string): string =>
  reportsHttpForHttps(issuer, root)
    ? `The gateway reports its address as ${issuer}, not ${root}. Ask the gateway's admin to set PROXY_BASE_URL to ${root} so SSO sign-in works`
    : `${url} is issued for ${issuer}, not ${root}. Set litellm.gatewayUrl to that address`;

export const validateContract = (body: unknown, root: string, url: string): SsoResult<CliAuthContract> => {
  if (!isRecord(body) || body.contract_version !== 1) {
    return failed(`${url} returned an unsupported discovery document`);
  }
  const fields = stringFields(body, CONTRACT_FIELDS);
  if (fields === undefined) {
    return failed(`${url} returned a discovery document without its endpoints`);
  }
  const methods = Array.isArray(body.code_challenge_methods_supported) ? body.code_challenge_methods_supported : [];
  if (!methods.includes("S256")) {
    return failed("the gateway does not support PKCE S256");
  }
  if (canonicalUrl(fields.issuer) !== canonicalUrl(root)) {
    return failed(issuerMismatch(fields.issuer, root, url));
  }
  const rootOrigin = originOf(root);
  const foreign = [fields.authorization_endpoint, fields.token_endpoint, fields.registration_endpoint, fields.revocation_endpoint, fields.resource].filter(
    (endpoint) => originOf(endpoint) !== rootOrigin,
  );
  if (foreign.length > 0) {
    return failed(`${url} names endpoints outside ${root} (${foreign.join(", ")}), refusing to send credentials there`);
  }
  return {
    kind: "ok",
    value: {
      issuer: fields.issuer,
      authorizationEndpoint: fields.authorization_endpoint,
      tokenEndpoint: fields.token_endpoint,
      registrationEndpoint: fields.registration_endpoint,
      revocationEndpoint: fields.revocation_endpoint,
      resource: fields.resource,
    },
  };
};

export const discoverCliAuth = async (fetchImpl: typeof fetch, root: string, signal?: AbortSignal): Promise<Discovery> => {
  const url = `${root}${CLI_AUTH_DISCOVERY_PATH}`;
  const result = await sendRequest(fetchImpl, { method: "GET", url, signal });
  if (result.kind === "http_error" && result.status === 404) {
    return { kind: "no_sso" };
  }
  if (result.kind === "http_error") {
    return failed(`${url} answered ${result.status}. This gateway does not support SSO sign-in from VS Code, so upgrade it or set litellm.signIn to "key"`);
  }
  return result.kind === "ok" ? validateContract(result.body, root, url) : failed(unexpected("SSO discovery", result));
};

export const registerClient = async (
  fetchImpl: typeof fetch,
  contract: CliAuthContract,
  redirectUri: string,
  signal?: AbortSignal,
): Promise<SsoResult<string>> => {
  const result = await sendRequest(fetchImpl, {
    method: "POST",
    url: contract.registrationEndpoint,
    body: {
      json: {
        client_name: CLIENT_NAME,
        redirect_uris: [redirectUri],
        grant_types: ["authorization_code", "refresh_token"],
        response_types: ["code"],
        token_endpoint_auth_method: "none",
      },
    },
    signal,
  });
  if (result.kind !== "ok") {
    return failed(unexpected("client registration", result));
  }
  const clientId = isRecord(result.body) ? optionalString(result.body.client_id) : undefined;
  return clientId === undefined ? failed("client registration returned no client_id") : { kind: "ok", value: clientId };
};

export const pkcePair = (): { readonly verifier: string; readonly challenge: string } => {
  const verifier = randomBytes(64).toString("base64url");
  return { verifier, challenge: s256Challenge(verifier) };
};

export const s256Challenge = (verifier: string): string => createHash("sha256").update(verifier, "ascii").digest("base64url");

export const authorizeUrl = (contract: CliAuthContract, clientId: string, redirectUri: string, state: string, codeChallenge: string): string => {
  const query = new URLSearchParams({
    response_type: "code",
    client_id: clientId,
    redirect_uri: redirectUri,
    state,
    code_challenge: codeChallenge,
    code_challenge_method: "S256",
    resource: contract.resource,
  });
  return `${contract.authorizationEndpoint}?${query.toString()}`;
};

const sessionFrom = (body: unknown, endpoints: TokenEndpoints, clientId: string, now: number): SsoSession | undefined => {
  if (!isRecord(body)) {
    return undefined;
  }
  const accessToken = optionalString(body.access_token);
  const refreshToken = optionalString(body.refresh_token);
  const expiresIn = optionalNumber(body.expires_in);
  if (accessToken === undefined || refreshToken === undefined || expiresIn === undefined || expiresIn <= 0) {
    return undefined;
  }
  return {
    kind: "sso",
    accessToken,
    refreshToken,
    expiresAt: now + expiresIn * 1000,
    clientId,
    tokenEndpoint: endpoints.tokenEndpoint,
    revocationEndpoint: endpoints.revocationEndpoint,
    resource: endpoints.resource,
    userId: optionalString(body.user_id),
    teamId: optionalString(body.team_id),
    userEmail: optionalString(body.user_email),
    userAlias: optionalString(body.user_alias),
  };
};

const tokenRequest = (fetchImpl: typeof fetch, endpoints: TokenEndpoints, form: Readonly<Record<string, string>>, signal?: AbortSignal): Promise<HttpResult> =>
  sendRequest(fetchImpl, { method: "POST", url: endpoints.tokenEndpoint, body: { form }, signal });

export const redeemCode = async (
  fetchImpl: typeof fetch,
  contract: CliAuthContract,
  clientId: string,
  redirectUri: string,
  code: string,
  codeVerifier: string,
  now: () => number,
): Promise<SsoResult<SsoSession>> => {
  const result = await tokenRequest(fetchImpl, contract, {
    grant_type: "authorization_code",
    code,
    redirect_uri: redirectUri,
    client_id: clientId,
    code_verifier: codeVerifier,
    resource: contract.resource,
  });
  if (result.kind !== "ok") {
    return failed(unexpected("token request", result));
  }
  const session = sessionFrom(result.body, contract, clientId, now());
  return session === undefined ? failed("token endpoint returned an unexpected body") : { kind: "ok", value: session };
};

const isInvalidGrant = (result: HttpResult): boolean => {
  if (result.kind !== "http_error" || result.status !== 400) {
    return false;
  }
  const parsed = parseJson(result.body);
  return isRecord(parsed) && parsed.error === "invalid_grant";
};

const refreshOutcome = (result: HttpResult, session: SsoSession, now: () => number): SettledRefresh => {
  if (isInvalidGrant(result)) {
    return { kind: "invalid_grant" };
  }
  if (result.kind !== "ok") {
    return failed(unexpected("token refresh", result));
  }
  const refreshed = sessionFrom(result.body, session, session.clientId, now());
  return refreshed === undefined ? failed("token endpoint returned an unexpected body") : { kind: "ok", session: refreshed };
};

const settledWithin = <T>(promise: Promise<T>, milliseconds: number): Promise<T | undefined> =>
  new Promise((resolve) => {
    const timer = setTimeout(() => resolve(undefined), milliseconds);
    void promise.then((value) => {
      clearTimeout(timer);
      resolve(value);
    });
  });

export const refreshSession = async (
  fetchImpl: typeof fetch,
  session: SsoSession,
  now: () => number,
  timing: RefreshTiming = REFRESH_TIMING,
): Promise<RefreshResult> => {
  const form = { grant_type: "refresh_token", refresh_token: session.refreshToken, client_id: session.clientId, resource: session.resource };
  const answer = sendRequest(fetchImpl, { method: "POST", url: session.tokenEndpoint, body: { form } }, timing.lateAnswerLimitMs).then((result) =>
    refreshOutcome(result, session, now),
  );
  const settled = await settledWithin(answer, timing.answerWithinMs);
  return settled ?? { kind: "still_waiting", reason: `no answer within ${timing.answerWithinMs / 1000} seconds`, answer };
};

export const revokeSession = async (fetchImpl: typeof fetch, session: SsoSession): Promise<SsoResult<undefined>> => {
  const result = await sendRequest(fetchImpl, {
    method: "POST",
    url: session.revocationEndpoint,
    body: { form: { token: session.refreshToken, token_type_hint: "refresh_token", client_id: session.clientId } },
  });
  return result.kind === "ok" ? { kind: "ok", value: undefined } : failed(unexpected("revocation", result));
};

const page = (title: string, text: string): string =>
  `<!doctype html><html lang="en"><head><meta charset="utf-8"><title>${title}</title></head>` +
  `<body style="font-family: system-ui, sans-serif; max-width: 32rem; margin: 4rem auto; text-align: center">` +
  `<h1>${title}</h1><p>${text}</p></body></html>`;

export const SIGNED_IN_PAGE = page("Signed in to LiteLLM", "You can close this tab and go back to VS Code.");
export const DENIED_PAGE = page("Sign-in was not approved", "You can close this tab and go back to VS Code.");
export const STALE_PAGE = page("Unknown sign-in", "This response does not belong to the sign-in VS Code is waiting for.");

const respond = (response: ServerResponse, status: number, html: string): void => {
  response.writeHead(status, {
    "Content-Type": "text/html; charset=utf-8",
    "Cache-Control": "no-store",
    "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'",
  });
  response.end(html);
};

const handleCallback = (request: IncomingMessage, response: ServerResponse, expectedState: string, settle: (outcome: CallbackOutcome) => void): void => {
  const url = new URL(request.url ?? "/", "http://127.0.0.1");
  if (request.method !== "GET" || url.pathname !== CALLBACK_PATH) {
    respond(response, 404, page("Not found", "Nothing is served here."));
    return;
  }
  if (url.searchParams.get("state") !== expectedState) {
    respond(response, 400, STALE_PAGE);
    return;
  }
  const error = url.searchParams.get("error");
  if (error !== null) {
    settle({ kind: "denied", error, description: url.searchParams.get("error_description") ?? undefined });
    respond(response, 200, DENIED_PAGE);
    return;
  }
  const code = url.searchParams.get("code");
  if (code === null || code === "") {
    respond(response, 400, page("No authorization code", "The sign-in response carried no code. VS Code is still waiting."));
    return;
  }
  settle({ kind: "code", code });
  respond(response, 200, SIGNED_IN_PAGE);
};

export const startLoopback = (expectedState: string): Promise<Loopback> =>
  new Promise((resolveLoopback, rejectLoopback) => {
    const outcome = new Promise<CallbackOutcome>((settle) => {
      const server = createServer((request, response) => handleCallback(request, response, expectedState, settle));
      server.once("error", rejectLoopback);
      server.listen(0, "127.0.0.1", () => {
        const { port } = server.address() as AddressInfo;
        resolveLoopback({
          redirectUri: `http://127.0.0.1:${port}${CALLBACK_PATH}`,
          outcome,
          close: () => {
            server.closeAllConnections();
            server.close();
          },
        });
      });
    });
  });

type Waited<T> = { readonly kind: "settled"; readonly value: T } | { readonly kind: "cancelled" } | { readonly kind: "timed_out" };

const waitFor = <T>(promise: Promise<T>, cancel: AbortSignal, timeoutMs: number): Promise<Waited<T>> => {
  const stop = AbortSignal.any([cancel, AbortSignal.timeout(timeoutMs)]);
  const stopped = new Promise<Waited<T>>((resolve) => {
    const settle = (): void => resolve(cancel.aborted ? { kind: "cancelled" } : { kind: "timed_out" });
    if (stop.aborted) {
      settle();
      return;
    }
    stop.addEventListener("abort", settle, { once: true });
  });
  return Promise.race([promise.then((value): Waited<T> => ({ kind: "settled", value })), stopped]);
};

const awaitCallback = async (
  deps: SsoDeps,
  contract: CliAuthContract,
  loopback: Loopback,
  state: string,
  cancel: AbortSignal,
): Promise<SignInResult> => {
  const redirectUri = await deps.externalUri(loopback.redirectUri);
  const clientId = await registerClient(deps.fetch, contract, redirectUri, cancel);
  if (clientId.kind !== "ok") {
    return clientId;
  }
  const { verifier, challenge } = pkcePair();
  const opened = await deps.openBrowser(authorizeUrl(contract, clientId.value, redirectUri, state, challenge));
  if (!opened) {
    return failed("VS Code could not open the browser to sign in");
  }
  const waited = await waitFor(loopback.outcome, cancel, deps.timeoutMs);
  switch (waited.kind) {
    case "cancelled":
      return waited;
    case "timed_out":
      return failed(`the browser sign-in did not finish within ${Math.round(deps.timeoutMs / 60000)} minutes`);
    case "settled":
      return waited.value.kind === "denied"
        ? failed(`sign-in was not approved (${waited.value.error}): ${waited.value.description ?? "no details"}`)
        : redeemCode(deps.fetch, contract, clientId.value, redirectUri, waited.value.code, verifier, deps.now);
  }
};

const LOOPBACK_HOSTS: ReadonlySet<string> = new Set(["127.0.0.1", "[::1]", "localhost"]);

export type PlainHttpNext =
  | { readonly kind: "offer_key"; readonly message: string; readonly action: string; readonly prompt: string }
  | { readonly kind: "ask_admin"; readonly message: string };

export const USE_VIRTUAL_KEY = "Use a virtual key";

export const plainHttpNext = (root: string, ssoRequiredByPolicy: boolean): PlainHttpNext =>
  ssoRequiredByPolicy
    ? {
        kind: "ask_admin",
        message: `SSO sign-in needs an https gateway URL, and ${root} is plain http. Your organization's LiteLLM policy requires SSO, so ask your admin to give the gateway an https URL`,
      }
    : {
        kind: "offer_key",
        message: `SSO sign-in needs an https gateway URL, and ${root} is plain http. Sign in with a LiteLLM virtual key instead, or set litellm.gatewayUrl to the gateway's https address`,
        action: USE_VIRTUAL_KEY,
        prompt: `SSO sign-in needs https, so paste your LiteLLM virtual key for ${root}`,
      };

export const allowsSsoTransport = (root: string): boolean => {
  const url = new URL(root);
  return url.protocol === "https:" || (url.protocol === "http:" && LOOPBACK_HOSTS.has(url.hostname.toLowerCase()));
};

export const runSsoSignIn = async (deps: SsoDeps, root: string, cancel: AbortSignal): Promise<SignInResult> => {
  const contract = await discoverCliAuth(deps.fetch, root, cancel);
  if (contract.kind !== "ok") {
    return contract;
  }
  if (!allowsSsoTransport(root)) {
    return { kind: "https_required" };
  }
  const state = randomBytes(32).toString("base64url");
  const loopback = await startLoopback(state);
  try {
    return await awaitCallback(deps, contract.value, loopback, state, cancel);
  } finally {
    loopback.close();
  }
};
