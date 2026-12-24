import { isRecord, optionalNumber, optionalString, parseJson } from "./http";
import type { Logger } from "./ids";
import type { RefreshResult, SsoSession } from "./sso";

export interface KeySession {
  readonly kind: "key";
  readonly apiKey: string;
}

export type StoredSession = SsoSession | KeySession;

export interface SecretStore {
  get(key: string): PromiseLike<string | undefined>;
  store(key: string, value: string): PromiseLike<void>;
  delete(key: string): PromiseLike<void>;
}

export interface TokenClient {
  refresh(session: SsoSession): Promise<RefreshResult>;
  revoke(session: SsoSession): Promise<void>;
}

export type CredentialLookup =
  | { readonly kind: "ok"; readonly apiKey: string; readonly mode: StoredSession["kind"] }
  | { readonly kind: "renewal_unavailable"; readonly reason: string }
  | { readonly kind: "signed_out" };

export interface SessionAccess {
  credential(root: string): Promise<CredentialLookup>;
  renewAfterRejection(root: string, rejectedApiKey: string): Promise<CredentialLookup>;
  endSession(root: string, rejectedApiKey: string): Promise<void>;
}

export type SessionChange = "signed_in" | "signed_out" | "session_ended";

export interface SessionDeps {
  readonly secrets: SecretStore;
  readonly tokens: TokenClient;
  readonly now: () => number;
  readonly sleep: (milliseconds: number) => Promise<void>;
  readonly log: Logger;
  readonly onDidChange: (change: SessionChange) => void;
}

export const RENEW_BEFORE_EXPIRY_MS = 5 * 60 * 1000;
export const ROTATION_GRACE_MS = 3000;
export const ROTATION_POLL_MS = 250;
export const SESSION_KEY_PREFIX = "litellm.session:";

export const sessionKey = (root: string): string => `${SESSION_KEY_PREFIX}${root}`;

const SIGNED_OUT: CredentialLookup = { kind: "signed_out" };

type Renewal = { readonly kind: "settled"; readonly lookup: CredentialLookup } | { readonly kind: "failed"; readonly reason: string };

const lookupAfter = (renewal: Renewal): CredentialLookup =>
  renewal.kind === "settled" ? renewal.lookup : { kind: "renewal_unavailable", reason: renewal.reason };

const usable = (session: StoredSession): CredentialLookup =>
  session.kind === "key" ? { kind: "ok", apiKey: session.apiKey, mode: "key" } : { kind: "ok", apiKey: session.accessToken, mode: "sso" };

const parseSsoSession = (value: Record<string, unknown>): SsoSession | undefined => {
  const accessToken = optionalString(value.accessToken);
  const refreshToken = optionalString(value.refreshToken);
  const expiresAt = optionalNumber(value.expiresAt);
  const clientId = optionalString(value.clientId);
  const tokenEndpoint = optionalString(value.tokenEndpoint);
  const revocationEndpoint = optionalString(value.revocationEndpoint);
  const resource = optionalString(value.resource);
  if (
    accessToken === undefined ||
    refreshToken === undefined ||
    expiresAt === undefined ||
    clientId === undefined ||
    tokenEndpoint === undefined ||
    revocationEndpoint === undefined ||
    resource === undefined
  ) {
    return undefined;
  }
  return {
    kind: "sso",
    accessToken,
    refreshToken,
    expiresAt,
    clientId,
    tokenEndpoint,
    revocationEndpoint,
    resource,
    userId: optionalString(value.userId),
    teamId: optionalString(value.teamId),
    userEmail: optionalString(value.userEmail),
    userAlias: optionalString(value.userAlias),
  };
};

export const parseStoredSession = (text: string | undefined): StoredSession | undefined => {
  const value = text === undefined ? undefined : parseJson(text);
  if (!isRecord(value)) {
    return undefined;
  }
  if (value.kind === "key") {
    const apiKey = optionalString(value.apiKey);
    return apiKey === undefined ? undefined : { kind: "key", apiKey };
  }
  return value.kind === "sso" ? parseSsoSession(value) : undefined;
};

export class SessionManager implements SessionAccess {
  private readonly renewals = new Map<string, Promise<Renewal>>();

  constructor(private readonly deps: SessionDeps) {}

  async session(root: string): Promise<StoredSession | undefined> {
    return parseStoredSession(await this.deps.secrets.get(sessionKey(root)));
  }

  async credential(root: string): Promise<CredentialLookup> {
    const session = await this.session(root);
    if (session === undefined) {
      return SIGNED_OUT;
    }
    if (session.kind === "key" || session.expiresAt - this.deps.now() > RENEW_BEFORE_EXPIRY_MS) {
      return usable(session);
    }
    const renewal = await this.renewOnce(root);
    return renewal.kind === "failed" && session.expiresAt > this.deps.now() ? usable(session) : lookupAfter(renewal);
  }

  async renewAfterRejection(root: string, rejectedApiKey: string): Promise<CredentialLookup> {
    const session = await this.session(root);
    if (session?.kind !== "sso") {
      return SIGNED_OUT;
    }
    return session.accessToken === rejectedApiKey ? lookupAfter(await this.renewOnce(root)) : usable(session);
  }

  async endSession(root: string, rejectedApiKey: string): Promise<void> {
    const session = await this.session(root);
    const current = session === undefined ? undefined : usable(session);
    if (current?.kind !== "ok" || current.apiKey !== rejectedApiKey) {
      return;
    }
    await this.deps.secrets.delete(sessionKey(root));
    this.deps.log.warn(`The gateway at ${root} rejected your LiteLLM sign-in, so it was cleared. Sign in again`);
    this.deps.onDidChange("session_ended");
  }

  async save(root: string, session: StoredSession): Promise<void> {
    const previous = await this.session(root);
    await this.deps.secrets.store(sessionKey(root), JSON.stringify(session));
    if (previous?.kind === "sso" && (session.kind !== "sso" || previous.refreshToken !== session.refreshToken)) {
      void this.deps.tokens.revoke(previous);
    }
    this.deps.onDidChange("signed_in");
  }

  async signOut(root: string): Promise<void> {
    const session = await this.session(root);
    if (session?.kind === "sso") {
      await this.deps.tokens.revoke(session);
    }
    await this.deps.secrets.delete(sessionKey(root));
    this.deps.onDidChange("signed_out");
  }

  private renewOnce(root: string): Promise<Renewal> {
    const pending = this.renewals.get(root);
    if (pending !== undefined) {
      return pending;
    }
    const renewal = this.renew(root).finally(() => this.renewals.delete(root));
    this.renewals.set(root, renewal);
    return renewal;
  }

  private async renew(root: string): Promise<Renewal> {
    const session = await this.session(root);
    if (session === undefined) {
      return { kind: "settled", lookup: SIGNED_OUT };
    }
    if (session.kind === "key") {
      return { kind: "settled", lookup: usable(session) };
    }
    const result = await this.deps.tokens.refresh(session);
    switch (result.kind) {
      case "ok":
        return { kind: "settled", lookup: await this.storeRenewal(root, session, result.session) };
      case "invalid_grant":
        return { kind: "settled", lookup: await this.afterInvalidGrant(root, session) };
      case "failed":
        this.deps.log.warn(`Could not renew the LiteLLM sign-in for ${root}, keeping it: ${result.reason}`);
        return { kind: "failed", reason: result.reason };
    }
  }

  private async storeRenewal(root: string, renewed: SsoSession, refreshed: SsoSession): Promise<CredentialLookup> {
    const current = await this.session(root);
    if (current?.kind === "sso" && current.refreshToken === renewed.refreshToken) {
      await this.deps.secrets.store(sessionKey(root), JSON.stringify(refreshed));
      return usable(refreshed);
    }
    void this.deps.tokens.revoke(refreshed);
    return current === undefined ? SIGNED_OUT : usable(current);
  }

  private async afterInvalidGrant(root: string, spent: SsoSession): Promise<CredentialLookup> {
    const rotated = await this.rotatedElsewhere(root, spent, this.deps.now() + ROTATION_GRACE_MS);
    if (rotated !== "still_spent") {
      return rotated;
    }
    await this.deps.secrets.delete(sessionKey(root));
    this.deps.log.warn(`The LiteLLM sign-in for ${root} ended and cannot be renewed. Sign in again`);
    this.deps.onDidChange("session_ended");
    return SIGNED_OUT;
  }

  private async rotatedElsewhere(root: string, spent: SsoSession, deadline: number): Promise<CredentialLookup | "still_spent"> {
    const current = await this.session(root);
    if (current === undefined) {
      return SIGNED_OUT;
    }
    if (current.kind !== "sso" || current.refreshToken !== spent.refreshToken) {
      return usable(current);
    }
    if (this.deps.now() >= deadline) {
      return "still_spent";
    }
    await this.deps.sleep(ROTATION_POLL_MS);
    return this.rotatedElsewhere(root, spent, deadline);
  }
}

export type SessionCall<T> =
  | { readonly kind: "signed_out"; readonly renewalFailed: boolean }
  | { readonly kind: "renewal_unavailable"; readonly reason: string }
  | { readonly kind: "done"; readonly value: T; readonly apiKey: string; readonly mode: StoredSession["kind"] };


export const callWithSession = async <T>(
  sessions: SessionAccess,
  root: string,
  call: (apiKey: string, mode: StoredSession["kind"]) => Promise<T>,
  rejectedAsExpired: (value: T) => boolean,
): Promise<SessionCall<T>> => {
  const first = await sessions.credential(root);
  if (first.kind === "renewal_unavailable") {
    return first;
  }
  if (first.kind !== "ok") {
    return { kind: "signed_out", renewalFailed: false };
  }
  const value = await call(first.apiKey, first.mode);
  if (first.mode !== "sso" || !rejectedAsExpired(value)) {
    return { kind: "done", value, apiKey: first.apiKey, mode: first.mode };
  }
  const renewed = await sessions.renewAfterRejection(root, first.apiKey);
  switch (renewed.kind) {
    case "ok":
      return { kind: "done", value: await call(renewed.apiKey, renewed.mode), apiKey: renewed.apiKey, mode: renewed.mode };
    case "renewal_unavailable":
      return renewed;
    case "signed_out":
      return { kind: "signed_out", renewalFailed: true };
  }
};
