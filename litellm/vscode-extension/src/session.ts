import { createHash } from "node:crypto";
import { isRecord, optionalNumber, optionalString, parseJson } from "./http";
import type { Logger } from "./ids";
import type { RefreshResult, SettledRefresh, SsoSession } from "./sso";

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
  | { readonly kind: "wrong_sign_in"; readonly message: string; readonly apiKey: string }
  | { readonly kind: "signed_out" };

export interface SessionAccess {
  credential(root: string): Promise<CredentialLookup>;
  renewAfterRejection(root: string, rejectedApiKey: string): Promise<CredentialLookup>;
  endSession(root: string, rejectedApiKey: string): Promise<SessionEnd>;
}

export type SessionEnd = "ended" | "newer_kept";

export type SessionChange = "signed_in" | "signed_out" | "session_ended" | "renewed_late";

export interface SessionDeps {
  readonly secrets: SecretStore;
  readonly tokens: TokenClient;
  readonly now: () => number;
  readonly sleep: (milliseconds: number) => Promise<void>;
  readonly log: Logger;
  readonly onDidChange: (change: SessionChange) => void;
  readonly signInRefusal: (mode: StoredSession["kind"]) => string | undefined;
}

type StoredState =
  | { readonly kind: "empty" }
  | { readonly kind: "signed_out_marker" }
  | { readonly kind: "session"; readonly session: StoredSession };

const SIGNED_OUT_MARKER = JSON.stringify({ kind: "signed_out" });

export const RENEW_BEFORE_EXPIRY_MS = 5 * 60 * 1000;
export const ROTATION_GRACE_MS = 3000;
export const ROTATION_POLL_MS = 250;
export const SESSION_KEY_PREFIX = "litellm.session:";

export const NO_COPILOT_SEAT_KEY_PREFIX = "litellm.noCopilotSeat:";

export const sessionKey = (root: string): string => `${SESSION_KEY_PREFIX}${root}`;

const noCopilotSeatKey = (root: string): string => `${NO_COPILOT_SEAT_KEY_PREFIX}${root}`;

const seatOwner = (session: StoredSession): string =>
  session.kind === "key" ? `key ${createHash("sha256").update(session.apiKey).digest("hex")}` : `sso ${session.userId ?? session.clientId}`;

const SIGNED_OUT: CredentialLookup = { kind: "signed_out" };

type Renewal = { readonly kind: "settled"; readonly lookup: CredentialLookup } | { readonly kind: "failed"; readonly reason: string };

const lookupAfter = (renewal: Renewal): CredentialLookup =>
  renewal.kind === "settled" ? renewal.lookup : { kind: "renewal_unavailable", reason: renewal.reason };

const usableKey = (session: StoredSession): string => (session.kind === "key" ? session.apiKey : session.accessToken);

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
  private readonly lateRenewals = new Map<string, string>();

  constructor(private readonly deps: SessionDeps) {}

  async session(root: string): Promise<StoredSession | undefined> {
    return parseStoredSession(await this.deps.secrets.get(sessionKey(root)));
  }

  async credential(root: string): Promise<CredentialLookup> {
    const session = await this.session(root);
    if (session === undefined) {
      return SIGNED_OUT;
    }
    const refusal = this.refusalFor(session);
    if (refusal !== undefined) {
      return refusal;
    }
    if (session.kind === "key" || session.expiresAt - this.deps.now() > RENEW_BEFORE_EXPIRY_MS) {
      return usable(session);
    }
    const renewal = await this.renewOnce(root);
    return renewal.kind === "failed" && session.expiresAt > this.deps.now() ? this.storedLookup(root) : lookupAfter(renewal);
  }

  async renewAfterRejection(root: string, rejectedApiKey: string): Promise<CredentialLookup> {
    const session = await this.session(root);
    if (session?.kind !== "sso") {
      return SIGNED_OUT;
    }
    const refusal = this.refusalFor(session);
    if (refusal !== undefined) {
      return refusal;
    }
    return session.accessToken === rejectedApiKey ? lookupAfter(await this.renewOnce(root)) : usable(session);
  }

  async endSession(root: string, rejectedApiKey: string): Promise<SessionEnd> {
    const session = await this.session(root);
    if (session === undefined) {
      return "ended";
    }
    if (usableKey(session) !== rejectedApiKey) {
      return "newer_kept";
    }
    await this.deps.secrets.store(sessionKey(root), SIGNED_OUT_MARKER);
    this.deps.log.warn(`The gateway at ${root} rejected your LiteLLM sign-in, so it was cleared. Sign in again`);
    this.deps.onDidChange("session_ended");
    return "ended";
  }

  async save(root: string, session: StoredSession): Promise<void> {
    const previous = await this.session(root);
    await this.deps.secrets.store(sessionKey(root), JSON.stringify(session));
    if (previous?.kind === "sso" && (session.kind !== "sso" || previous.refreshToken !== session.refreshToken)) {
      void this.deps.tokens.revoke(previous);
    }
    this.deps.onDidChange("signed_in");
  }

  async noCopilotSeat(root: string): Promise<boolean> {
    const session = await this.session(root);
    return session !== undefined && (await this.deps.secrets.get(noCopilotSeatKey(root))) === seatOwner(session);
  }

  async copilotSeatOwner(root: string): Promise<string | undefined> {
    const session = await this.session(root);
    return session === undefined ? undefined : seatOwner(session);
  }

  async rememberNoCopilotSeat(root: string, owner: string): Promise<boolean> {
    if ((await this.copilotSeatOwner(root)) !== owner) {
      return false;
    }
    await this.deps.secrets.store(noCopilotSeatKey(root), owner);
    return true;
  }

  async forgetNoCopilotSeat(root: string, owner: string): Promise<boolean> {
    if ((await this.copilotSeatOwner(root)) !== owner) {
      return false;
    }
    await this.deps.secrets.delete(noCopilotSeatKey(root));
    return true;
  }

  async signOut(root: string): Promise<void> {
    const session = await this.session(root);
    if (session?.kind === "sso") {
      await this.deps.tokens.revoke(session);
    }
    await this.deps.secrets.store(sessionKey(root), SIGNED_OUT_MARKER);
    this.deps.onDidChange("signed_out");
  }

  private refusalFor(session: StoredSession): CredentialLookup | undefined {
    const message = this.deps.signInRefusal(session.kind);
    return message === undefined ? undefined : { kind: "wrong_sign_in", message, apiKey: usableKey(session) };
  }

  private lookupFor(session: StoredSession): CredentialLookup {
    return this.refusalFor(session) ?? usable(session);
  }

  private async storedLookup(root: string): Promise<CredentialLookup> {
    const current = await this.session(root);
    return current === undefined ? SIGNED_OUT : this.lookupFor(current);
  }

  private async storedState(root: string): Promise<StoredState> {
    const text = await this.deps.secrets.get(sessionKey(root));
    if (text === undefined) {
      return { kind: "empty" };
    }
    if (text === SIGNED_OUT_MARKER) {
      return { kind: "signed_out_marker" };
    }
    const session = parseStoredSession(text);
    return session === undefined ? { kind: "empty" } : { kind: "session", session };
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
    if (this.lateRenewals.get(root) === session.refreshToken) {
      return { kind: "failed", reason: "the gateway has not answered the last renewal yet" };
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
      case "still_waiting":
        this.deps.log.warn(
          `The gateway at ${root} has not answered the LiteLLM sign-in renewal yet (${result.reason}). The current sign-in is kept, and the renewed one is saved if the gateway still answers`,
        );
        this.keepLateAnswer(root, session, result.answer);
        return { kind: "failed", reason: result.reason };
    }
  }

  private keepLateAnswer(root: string, spent: SsoSession, answer: Promise<SettledRefresh>): void {
    this.lateRenewals.set(root, spent.refreshToken);
    void answer
      .then((late) => this.settleLateAnswer(root, spent, late))
      .finally(() => {
        if (this.lateRenewals.get(root) === spent.refreshToken) {
          this.lateRenewals.delete(root);
        }
      });
  }

  private async settleLateAnswer(root: string, spent: SsoSession, late: SettledRefresh): Promise<void> {
    switch (late.kind) {
      case "ok": {
        const lookup = await this.storeRenewal(root, spent, late.session);
        if (lookup.kind === "ok" && lookup.apiKey === late.session.accessToken) {
          this.deps.log.info(`The gateway at ${root} answered the LiteLLM sign-in renewal late, and the renewed sign-in was saved`);
          this.deps.onDidChange("renewed_late");
          return;
        }
        this.deps.log.info(`The gateway at ${root} answered the LiteLLM sign-in renewal late, but the sign-in had changed by then, so the answer was not used`);
        return;
      }
      case "invalid_grant":
        this.deps.log.warn(`The gateway at ${root} rejected the late LiteLLM sign-in renewal (invalid_grant)`);
        await this.afterInvalidGrant(root, spent);
        return;
      case "failed":
        this.deps.log.warn(`The late LiteLLM sign-in renewal for ${root} did not succeed: ${late.reason}`);
        return;
    }
  }

  private async storeRenewal(root: string, renewed: SsoSession, refreshed: SsoSession): Promise<CredentialLookup> {
    const state = await this.storedState(root);
    switch (state.kind) {
      case "signed_out_marker":
        void this.deps.tokens.revoke(refreshed);
        return SIGNED_OUT;
      case "session":
        if (state.session.kind !== "sso" || state.session.refreshToken !== renewed.refreshToken) {
          return this.lookupFor(state.session);
        }
        await this.deps.secrets.store(sessionKey(root), JSON.stringify(refreshed));
        return usable(refreshed);
      case "empty":
        await this.deps.secrets.store(sessionKey(root), JSON.stringify(refreshed));
        return usable(refreshed);
    }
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
      return this.lookupFor(current);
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
  | { readonly kind: "wrong_sign_in"; readonly message: string; readonly apiKey: string }
  | { readonly kind: "done"; readonly value: T; readonly apiKey: string; readonly mode: StoredSession["kind"] };


export const callWithSession = async <T>(
  sessions: SessionAccess,
  root: string,
  call: (apiKey: string, mode: StoredSession["kind"]) => Promise<T>,
  rejectedAsExpired: (value: T) => boolean,
): Promise<SessionCall<T>> => {
  const first = await sessions.credential(root);
  if (first.kind === "renewal_unavailable" || first.kind === "wrong_sign_in") {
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
    case "wrong_sign_in":
      return renewed;
    case "signed_out":
      return { kind: "signed_out", renewalFailed: true };
  }
};
