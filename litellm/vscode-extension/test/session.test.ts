import { describe, expect, it, vi } from "vitest";
import {
  RENEW_BEFORE_EXPIRY_MS,
  ROTATION_GRACE_MS,
  SessionManager,
  callWithSession,
  parseStoredSession,
  NO_COPILOT_SEAT_KEY_PREFIX,
  sessionKey,
  type CredentialLookup,
  type SecretStore,
  type SessionAccess,
  type SessionChange,
  type SessionDeps,
  type TokenClient,
} from "../src/session";
import type { RefreshResult, SettledRefresh, SsoSession } from "../src/sso";

const ROOT = "https://litellm.example.com";
const NOW = 10_000_000;

class MemorySecrets implements SecretStore {
  readonly values = new Map<string, string>();

  async get(key: string): Promise<string | undefined> {
    return this.values.get(key);
  }

  async store(key: string, value: string): Promise<void> {
    this.values.set(key, value);
  }

  async delete(key: string): Promise<void> {
    this.values.delete(key);
  }
}

const ssoSession = (overrides: Partial<SsoSession> = {}): SsoSession => ({
  kind: "sso",
  accessToken: "access-1",
  refreshToken: "refresh-1",
  expiresAt: NOW + 60 * 60 * 1000,
  clientId: "client",
  tokenEndpoint: `${ROOT}/token`,
  revocationEndpoint: `${ROOT}/revoke`,
  resource: ROOT,
  userId: "u-1",
  teamId: "team-1",
  userEmail: "dev@example.com",
  userAlias: undefined,
  ...overrides,
});

interface Harness {
  readonly manager: SessionManager;
  readonly secrets: MemorySecrets;
  readonly refreshed: SsoSession[];
  readonly revoked: SsoSession[];
  readonly warnings: string[];
  readonly infos: string[];
  readonly changes: { count: number };
  readonly changeKinds: SessionChange[];
}

const ALLOW_ANY_SIGN_IN: SessionDeps["signInRefusal"] = () => undefined;

const harness = (
  refresh: (session: SsoSession) => Promise<RefreshResult>,
  secrets = new MemorySecrets(),
  signInRefusal = ALLOW_ANY_SIGN_IN,
): Harness => {
  const clock = { now: NOW };
  const refreshed: SsoSession[] = [];
  const revoked: SsoSession[] = [];
  const warnings: string[] = [];
  const infos: string[] = [];
  const changes = { count: 0 };
  const changeKinds: SessionChange[] = [];
  const tokens: TokenClient = {
    refresh: (session) => {
      refreshed.push(session);
      return refresh(session);
    },
    revoke: async (session) => {
      revoked.push(session);
    },
  };
  const manager = new SessionManager({
    secrets,
    tokens,
    now: () => clock.now,
    sleep: async (milliseconds) => {
      clock.now += milliseconds;
    },
    log: { info: (message) => infos.push(message), warn: (message) => warnings.push(message), error: () => undefined },
    onDidChange: (change) => {
      changes.count += 1;
      changeKinds.push(change);
    },
    signInRefusal,
  });
  return { manager, secrets, refreshed, revoked, warnings, infos, changes, changeKinds };
};

const stored = (secrets: MemorySecrets): unknown => JSON.parse(secrets.values.get(sessionKey(ROOT)) ?? "null");

const rotated = (session: SsoSession): SettledRefresh => ({
  kind: "ok",
  session: { ...session, accessToken: "access-2", refreshToken: "refresh-2", expiresAt: NOW + 3_600_000 },
});

const expiringSoon = ssoSession({ expiresAt: NOW + RENEW_BEFORE_EXPIRY_MS - 1 });

describe("SessionManager.credential", () => {
  it("returns a fresh access token without refreshing", async () => {
    const { manager, refreshed } = harness(async (session) => rotated(session));
    await manager.save(ROOT, ssoSession({ expiresAt: NOW + RENEW_BEFORE_EXPIRY_MS + 1 }));
    expect(await manager.credential(ROOT)).toEqual({ kind: "ok", apiKey: "access-1", mode: "sso" });
    expect(refreshed).toEqual([]);
  });

  it("refreshes a token that expires within five minutes and stores the rotated pair", async () => {
    const { manager, secrets, refreshed } = harness(async (session) => rotated(session));
    await manager.save(ROOT, expiringSoon);
    expect(await manager.credential(ROOT)).toEqual({ kind: "ok", apiKey: "access-2", mode: "sso" });
    expect(refreshed.map((session) => session.refreshToken)).toEqual(["refresh-1"]);
    expect(stored(secrets)).toMatchObject({ accessToken: "access-2", refreshToken: "refresh-2" });
  });

  it("shares one refresh between concurrent callers, since the refresh token is single use", async () => {
    const release: { resolve: () => void } = { resolve: () => undefined };
    const gate = new Promise<void>((resolve) => {
      release.resolve = resolve;
    });
    const { manager, refreshed } = harness(async (session) => {
      await gate;
      return rotated(session);
    });
    await manager.save(ROOT, expiringSoon);
    const both = Promise.all([manager.credential(ROOT), manager.credential(ROOT), manager.renewAfterRejection(ROOT, "access-1")]);
    await new Promise((resolve) => setTimeout(resolve, 0));
    release.resolve();
    expect(await both).toEqual([
      { kind: "ok", apiKey: "access-2", mode: "sso" },
      { kind: "ok", apiKey: "access-2", mode: "sso" },
      { kind: "ok", apiKey: "access-2", mode: "sso" },
    ]);
    expect(refreshed).toHaveLength(1);
  });

  it("clears the stored session and signs out when the gateway answers invalid_grant", async () => {
    const { manager, secrets, changes, warnings } = harness(async () => ({ kind: "invalid_grant" }));
    await manager.save(ROOT, expiringSoon);
    const changesBefore = changes.count;
    expect(await manager.credential(ROOT)).toEqual({ kind: "signed_out" });
    expect(secrets.values.has(sessionKey(ROOT))).toBe(false);
    expect(changes.count).toBe(changesBefore + 1);
    expect(warnings).toEqual([expect.stringContaining("Sign in again")]);
    expect(await manager.credential(ROOT)).toEqual({ kind: "signed_out" });
  });

  it("keeps a session another window already rotated instead of signing out on its invalid_grant", async () => {
    const secrets = new MemorySecrets();
    const { manager } = harness(async () => {
      await secrets.store(sessionKey(ROOT), JSON.stringify(ssoSession({ accessToken: "sibling-access", refreshToken: "sibling-refresh" })));
      return { kind: "invalid_grant" };
    }, secrets);
    await manager.save(ROOT, expiringSoon);
    expect(await manager.credential(ROOT)).toEqual({ kind: "ok", apiKey: "sibling-access", mode: "sso" });
    expect(stored(secrets)).toMatchObject({ refreshToken: "sibling-refresh" });
  });

  it("keeps the current token when the refresh fails for another reason", async () => {
    const { manager, secrets, warnings } = harness(async () => ({ kind: "failed", reason: "token refresh could not reach the gateway: ECONNREFUSED" }));
    await manager.save(ROOT, expiringSoon);
    expect(await manager.credential(ROOT)).toEqual({ kind: "ok", apiKey: "access-1", mode: "sso" });
    expect(stored(secrets)).toMatchObject({ refreshToken: "refresh-1" });
    expect(warnings).toEqual([expect.stringContaining("ECONNREFUSED")]);
  });

  it("keeps an expired session through a token endpoint outage and says renewal is unavailable", async () => {
    const { manager, secrets, changes } = harness(async () => ({ kind: "failed", reason: "token refresh failed with 503: upstream down" }));
    await manager.save(ROOT, ssoSession({ expiresAt: NOW - 1 }));
    const before = changes.count;
    expect(await manager.credential(ROOT)).toEqual({ kind: "renewal_unavailable", reason: "token refresh failed with 503: upstream down" });
    expect(await manager.renewAfterRejection(ROOT, "access-1")).toEqual({ kind: "renewal_unavailable", reason: "token refresh failed with 503: upstream down" });
    expect(stored(secrets)).toMatchObject({ refreshToken: "refresh-1" });
    expect(changes.count).toBe(before);
  });

  it("never refreshes a virtual key and reports signed out with nothing stored", async () => {
    const { manager, refreshed } = harness(async (session) => rotated(session));
    expect(await manager.credential(ROOT)).toEqual({ kind: "signed_out" });
    await manager.save(ROOT, { kind: "key", apiKey: "test-key-virtual" });
    expect(await manager.credential(ROOT)).toEqual({ kind: "ok", apiKey: "test-key-virtual", mode: "key" });
    expect(await manager.renewAfterRejection(ROOT, "test-key-virtual")).toEqual({ kind: "signed_out" });
    expect(refreshed).toEqual([]);
  });
});

const SSO_REQUIRED = "Platform Engineering requires SSO sign-in for LiteLLM, so the saved virtual key is not used. Sign in with SSO";
const KEY_REQUIRED = "Platform Engineering requires a LiteLLM virtual key, so the saved SSO sign-in is not used. Sign in with a virtual key";

describe("two VS Code windows renewing one SSO session", () => {
  interface Window {
    readonly manager: SessionManager;
    readonly changes: SessionChange[];
  }

  const windowOver = (secrets: SecretStore, tokens: TokenClient, clock: { now: number }, signInRefusal = ALLOW_ANY_SIGN_IN): Window => {
    const changes: SessionChange[] = [];
    const manager = new SessionManager({
      secrets,
      tokens,
      now: () => clock.now,
      sleep: async (milliseconds) => {
        clock.now += milliseconds;
        await new Promise((resolve) => setTimeout(resolve, 5));
      },
      log: { info: () => undefined, warn: () => undefined, error: () => undefined },
      onDidChange: (change) => changes.push(change),
      signInRefusal,
    });
    return { manager, changes };
  };

  interface ScriptedGateway {
    readonly tokens: TokenClient;
    readonly answer: (call: number, result: RefreshResult) => void;
    readonly revoked: string[];
  }

  const scriptedGateway = (): ScriptedGateway => {
    const answers: ((result: RefreshResult) => void)[] = [];
    const revoked: string[] = [];
    return {
      revoked,
      answer: (call, result) => {
        const resolve = answers[call];
        expect(resolve, `refresh call ${call} was never made`).toBeDefined();
        resolve?.(result);
      },
      tokens: {
        refresh: () => new Promise((resolve) => answers.push(resolve)),
        revoke: async (session) => {
          revoked.push(session.refreshToken);
        },
      },
    };
  };

  const settle = (): Promise<void> => new Promise((resolve) => setTimeout(resolve, 0));

  const sharedStore = async (): Promise<MemorySecrets> => {
    const secrets = new MemorySecrets();
    await secrets.store(sessionKey(ROOT), JSON.stringify(expiringSoon));
    return secrets;
  };

  const renewedAs = (accessToken: string, refreshToken: string): RefreshResult => ({
    kind: "ok",
    session: { ...expiringSoon, accessToken, refreshToken, expiresAt: NOW + 3_600_000 },
  });

  it("saves the winner's tokens when they arrive after the losing window gave up and cleared the store", async () => {
    const secrets = await sharedStore();
    const gateway = scriptedGateway();
    const clock = { now: NOW };
    const winner = windowOver(secrets, gateway.tokens, clock);
    const loser = windowOver(secrets, gateway.tokens, clock);
    const winning = winner.manager.credential(ROOT);
    await settle();
    const losing = loser.manager.credential(ROOT);
    await settle();
    gateway.answer(1, { kind: "invalid_grant" });
    expect(await losing).toEqual({ kind: "signed_out" });
    expect(secrets.values.has(sessionKey(ROOT))).toBe(false);
    gateway.answer(0, renewedAs("access-2", "refresh-2"));
    expect(await winning).toEqual({ kind: "ok", apiKey: "access-2", mode: "sso" });
    expect(stored(secrets)).toMatchObject({ accessToken: "access-2", refreshToken: "refresh-2" });
    expect(await loser.manager.credential(ROOT)).toEqual({ kind: "ok", apiKey: "access-2", mode: "sso" });
    expect(gateway.revoked).toEqual([]);
  });

  it("keeps the session saved first and revokes nothing when the gateway renews both windows", async () => {
    const secrets = await sharedStore();
    const gateway = scriptedGateway();
    const clock = { now: NOW };
    const first = windowOver(secrets, gateway.tokens, clock);
    const second = windowOver(secrets, gateway.tokens, clock);
    const firstRenewal = first.manager.credential(ROOT);
    await settle();
    const secondRenewal = second.manager.credential(ROOT);
    await settle();
    gateway.answer(0, renewedAs("access-2", "refresh-2"));
    expect(await firstRenewal).toEqual({ kind: "ok", apiKey: "access-2", mode: "sso" });
    gateway.answer(1, renewedAs("access-3", "refresh-3"));
    expect(await secondRenewal).toEqual({ kind: "ok", apiKey: "access-2", mode: "sso" });
    expect(stored(secrets)).toMatchObject({ refreshToken: "refresh-2" });
    expect(gateway.revoked).toEqual([]);
  });

  it("stays signed out and revokes the renewed tokens when another window signed out during the refresh", async () => {
    const secrets = await sharedStore();
    const gateway = scriptedGateway();
    const clock = { now: NOW };
    const renewing = windowOver(secrets, gateway.tokens, clock);
    const other = windowOver(secrets, gateway.tokens, clock);
    const pending = renewing.manager.credential(ROOT);
    await settle();
    await other.manager.signOut(ROOT);
    gateway.answer(0, renewedAs("access-2", "refresh-2"));
    expect(await pending).toEqual({ kind: "signed_out" });
    expect(await renewing.manager.session(ROOT)).toBeUndefined();
    expect(await other.manager.credential(ROOT)).toEqual({ kind: "signed_out" });
    expect(gateway.revoked).toEqual(["refresh-1", "refresh-2"]);
  });

  it("sends nothing with the old token when another window signed out while this window's renewal failed", async () => {
    const secrets = await sharedStore();
    const gateway = scriptedGateway();
    const clock = { now: NOW };
    const renewing = windowOver(secrets, gateway.tokens, clock);
    const other = windowOver(secrets, gateway.tokens, clock);
    const pending = renewing.manager.credential(ROOT);
    await settle();
    await other.manager.signOut(ROOT);
    gateway.answer(0, { kind: "failed", reason: "the token endpoint answered 503" });
    expect(await pending).toEqual({ kind: "signed_out" });
  });

  it("stays signed out and revokes the renewed tokens when the gateway rejected the sign-in during the refresh", async () => {
    const secrets = await sharedStore();
    const gateway = scriptedGateway();
    const clock = { now: NOW };
    const renewing = windowOver(secrets, gateway.tokens, clock);
    const pending = renewing.manager.credential(ROOT);
    await settle();
    expect(await renewing.manager.endSession(ROOT, expiringSoon.accessToken)).toBe("ended");
    gateway.answer(0, renewedAs("access-2", "refresh-2"));
    expect(await pending).toEqual({ kind: "signed_out" });
    expect(await renewing.manager.credential(ROOT)).toEqual({ kind: "signed_out" });
    expect(gateway.revoked).toEqual(["refresh-2"]);
    expect(renewing.changes).toEqual(["session_ended"]);
  });

  it("keeps a new sign-in another window made during the refresh and drops the renewed tokens without revoking them", async () => {
    const secrets = await sharedStore();
    const gateway = scriptedGateway();
    const clock = { now: NOW };
    const renewing = windowOver(secrets, gateway.tokens, clock);
    const other = windowOver(secrets, gateway.tokens, clock);
    const pending = renewing.manager.credential(ROOT);
    await settle();
    await other.manager.save(ROOT, { kind: "key", apiKey: "test-key-new" });
    gateway.answer(0, renewedAs("access-2", "refresh-2"));
    expect(await pending).toEqual({ kind: "ok", apiKey: "test-key-new", mode: "key" });
    expect(stored(secrets)).toEqual({ kind: "key", apiKey: "test-key-new" });
    expect(gateway.revoked).toEqual(["refresh-1"]);
  });

  it("refuses a sign-in another window saved during the refresh when this window's policy does not allow it", async () => {
    const secrets = await sharedStore();
    const gateway = scriptedGateway();
    const clock = { now: NOW };
    const ssoOnly = windowOver(secrets, gateway.tokens, clock, (mode) => (mode === "key" ? SSO_REQUIRED : undefined));
    const other = windowOver(secrets, gateway.tokens, clock);
    const pending = ssoOnly.manager.credential(ROOT);
    await settle();
    await other.manager.save(ROOT, { kind: "key", apiKey: "test-key-new" });
    gateway.answer(0, renewedAs("access-2", "refresh-2"));
    expect(await pending).toEqual({ kind: "wrong_sign_in", message: SSO_REQUIRED, apiKey: "test-key-new" });
  });

  const singleUseGateway = (winnerSavesAfterMs: number): TokenClient => {
    const state = { valid: "refresh-1", releaseWinner: (): void => undefined };
    return {
      refresh: (session) => {
        if (session.refreshToken !== state.valid) {
          setTimeout(() => state.releaseWinner(), winnerSavesAfterMs);
          return Promise.resolve({ kind: "invalid_grant" });
        }
        state.valid = "refresh-2";
        return new Promise((resolve) => {
          state.releaseWinner = () => resolve(rotated(session));
        });
      },
      revoke: async () => undefined,
    };
  };

  it.each([1, 25, 49])("keeps both windows signed in when the winner saves %i ms after the loser was refused", async (delay) => {
    const secrets = new MemorySecrets();
    await secrets.store(sessionKey(ROOT), JSON.stringify(expiringSoon));
    const tokens = singleUseGateway(delay);
    const first = windowOver(secrets, tokens, { now: NOW });
    const second = windowOver(secrets, tokens, { now: NOW });
    const results = await Promise.all([first.manager.credential(ROOT), second.manager.credential(ROOT)]);
    expect(results).toEqual([
      { kind: "ok", apiKey: "access-2", mode: "sso" },
      { kind: "ok", apiKey: "access-2", mode: "sso" },
    ]);
    expect(stored(secrets)).toMatchObject({ refreshToken: "refresh-2" });
    expect([...first.changes, ...second.changes]).toEqual([]);
  });

  it("signs out only after the grace when the spent refresh token is still the stored one", async () => {
    const clock = { now: NOW };
    const secrets = new MemorySecrets();
    await secrets.store(sessionKey(ROOT), JSON.stringify(expiringSoon));
    const lonely = windowOver(secrets, { refresh: async () => ({ kind: "invalid_grant" }), revoke: async () => undefined }, clock);
    expect(await lonely.manager.credential(ROOT)).toEqual({ kind: "signed_out" });
    expect(clock.now - NOW).toBeGreaterThanOrEqual(ROTATION_GRACE_MS);
    expect(secrets.values.has(sessionKey(ROOT))).toBe(false);
    expect(lonely.changes).toEqual(["session_ended"]);
  });
});

describe("a renewal the gateway answers after the extension stopped waiting", () => {
  const expired = ssoSession({ expiresAt: NOW - 1 });
  const lateRenewal = (): { readonly refresh: () => Promise<RefreshResult>; readonly settle: (answer: SettledRefresh) => void } => {
    const gate = { settle: (_answer: SettledRefresh): void => undefined };
    const answer = new Promise<SettledRefresh>((resolve) => {
      gate.settle = resolve;
    });
    return { refresh: async () => ({ kind: "still_waiting", reason: "no answer within 15 seconds", answer }), settle: (late) => gate.settle(late) };
  };

  it.each<readonly [string, SettledRefresh, string, readonly SessionChange[]]>([
    [
      "saves a renewed sign-in and says the sign-in changed",
      rotated(expired),
      `The gateway at ${ROOT} answered the LiteLLM sign-in renewal late, and the renewed sign-in was saved`,
      ["renewed_late"],
    ],
    [
      "logs a gateway that never answered",
      { kind: "failed", reason: "token refresh could not reach the gateway: no answer within 120 seconds" },
      `The late LiteLLM sign-in renewal for ${ROOT} did not succeed: token refresh could not reach the gateway: no answer within 120 seconds`,
      [],
    ],
  ])("%s", async (_, answer, settledLine, changes) => {
    const late = lateRenewal();
    const { manager, warnings, infos, changeKinds } = harness(late.refresh);
    await manager.save(ROOT, expired);
    expect(await manager.credential(ROOT)).toEqual({ kind: "renewal_unavailable", reason: "no answer within 15 seconds" });
    expect(warnings).toEqual([
      `The gateway at ${ROOT} has not answered the LiteLLM sign-in renewal yet (no answer within 15 seconds). The current sign-in is kept, and the renewed one is saved if the gateway still answers`,
    ]);
    late.settle(answer);
    await vi.waitFor(() => expect([...warnings, ...infos]).toContain(settledLine));
    expect(changeKinds.slice(1)).toEqual(changes);
  });
});

describe("a late invalid_grant answer to a renewal", () => {
  const expired = ssoSession({ expiresAt: NOW - 1 });
  const lateRejection = (): { readonly refresh: () => Promise<RefreshResult>; readonly reject: () => void } => {
    const gate = { reject: (): void => undefined };
    const answer = new Promise<SettledRefresh>((resolve) => {
      gate.reject = () => resolve({ kind: "invalid_grant" });
    });
    return { refresh: async () => ({ kind: "still_waiting", reason: "no answer within 15 seconds", answer }), reject: () => gate.reject() };
  };

  it("ends the session like an on-time invalid_grant when no newer sign-in was saved", async () => {
    const late = lateRejection();
    const { manager, secrets, changeKinds, warnings } = harness(late.refresh);
    await manager.save(ROOT, expired);
    expect(await manager.credential(ROOT)).toEqual({ kind: "renewal_unavailable", reason: "no answer within 15 seconds" });
    late.reject();
    await vi.waitFor(() => expect(changeKinds).toEqual(["signed_in", "session_ended"]));
    expect(secrets.values.has(sessionKey(ROOT))).toBe(false);
    expect(warnings).toContain(`The gateway at ${ROOT} rejected the late LiteLLM sign-in renewal (invalid_grant)`);
    expect(await manager.credential(ROOT)).toEqual({ kind: "signed_out" });
  });

  it("keeps a newer session another window saved while the answer was late", async () => {
    const late = lateRejection();
    const { manager, secrets, changeKinds, warnings } = harness(late.refresh);
    await manager.save(ROOT, expired);
    await manager.credential(ROOT);
    const newer = ssoSession({ accessToken: "access-from-other-window", refreshToken: "refresh-from-other-window" });
    await secrets.store(sessionKey(ROOT), JSON.stringify(newer));
    late.reject();
    await vi.waitFor(() => expect(warnings).toContain(`The gateway at ${ROOT} rejected the late LiteLLM sign-in renewal (invalid_grant)`));
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(stored(secrets)).toMatchObject({ refreshToken: "refresh-from-other-window" });
    expect(changeKinds).toEqual(["signed_in"]);
    expect(await manager.credential(ROOT)).toEqual({ kind: "ok", apiKey: "access-from-other-window", mode: "sso" });
  });
});

describe("SessionManager.renewAfterRejection", () => {
  it("does not spend the refresh token when the rejected token was already replaced", async () => {
    const { manager, refreshed } = harness(async (session) => rotated(session));
    await manager.save(ROOT, ssoSession({ accessToken: "access-current" }));
    expect(await manager.renewAfterRejection(ROOT, "access-stale")).toEqual({ kind: "ok", apiKey: "access-current", mode: "sso" });
    expect(refreshed).toEqual([]);
  });

  it("refreshes even a token that looked fresh once the gateway rejected it", async () => {
    const { manager, refreshed } = harness(async (session) => rotated(session));
    await manager.save(ROOT, ssoSession());
    expect(await manager.renewAfterRejection(ROOT, "access-1")).toEqual({ kind: "ok", apiKey: "access-2", mode: "sso" });
    expect(refreshed).toHaveLength(1);
  });
});

describe("SessionManager.save and signOut", () => {
  it("revokes the session a new sign-in replaces, and revokes and forgets it on sign-out", async () => {
    const { manager, revoked } = harness(async (session) => rotated(session));
    await manager.save(ROOT, ssoSession());
    await manager.save(ROOT, ssoSession({ refreshToken: "refresh-new" }));
    expect(revoked.map((session) => session.refreshToken)).toEqual(["refresh-1"]);
    await manager.signOut(ROOT);
    expect(revoked.map((session) => session.refreshToken)).toEqual(["refresh-1", "refresh-new"]);
    expect(await manager.session(ROOT)).toBeUndefined();
    expect(await manager.credential(ROOT)).toEqual({ kind: "signed_out" });
    await manager.save(ROOT, { kind: "key", apiKey: "test-key-again" });
    expect(await manager.credential(ROOT)).toEqual({ kind: "ok", apiKey: "test-key-again", mode: "key" });
  });
});

describe("a saved sign-in the policy does not allow", () => {
  const ssoOnly: SessionDeps["signInRefusal"] = (mode) => (mode === "key" ? SSO_REQUIRED : undefined);
  const keyOnly: SessionDeps["signInRefusal"] = (mode) => (mode === "sso" ? KEY_REQUIRED : undefined);

  it("is refused before any renewal, so an SSO session near expiry spends no refresh token", async () => {
    const { manager, refreshed, secrets } = harness(async (session) => rotated(session), new MemorySecrets(), keyOnly);
    await manager.save(ROOT, expiringSoon);
    const refused: CredentialLookup = { kind: "wrong_sign_in", message: KEY_REQUIRED, apiKey: "access-1" };
    expect(await manager.credential(ROOT)).toEqual(refused);
    expect(await manager.renewAfterRejection(ROOT, "access-1")).toEqual(refused);
    expect(refreshed).toEqual([]);
    expect(stored(secrets)).toMatchObject({ refreshToken: "refresh-1" });
  });

  it("refuses a virtual key when SSO is required and still serves the allowed kind", async () => {
    const { manager } = harness(async (session) => rotated(session), new MemorySecrets(), ssoOnly);
    await manager.save(ROOT, { kind: "key", apiKey: "test-key-old" });
    expect(await manager.credential(ROOT)).toEqual({ kind: "wrong_sign_in", message: SSO_REQUIRED, apiKey: "test-key-old" });
    await manager.save(ROOT, ssoSession());
    expect(await manager.credential(ROOT)).toEqual({ kind: "ok", apiKey: "access-1", mode: "sso" });
  });
});

describe("a remembered answer that the GitHub account has no Copilot seat", () => {
  it("belongs to the user signed in to that gateway, carries over to a new window, and is forgotten on request", async () => {
    const secrets = new MemorySecrets();
    const { manager } = harness(async (session) => rotated(session), secrets);
    await manager.save(ROOT, ssoSession({ userId: "u-1" }));
    expect(await manager.noCopilotSeat(ROOT)).toBe(false);
    const firstUser = await manager.copilotSeatOwner(ROOT);
    expect(firstUser).toBeDefined();
    expect(await manager.rememberNoCopilotSeat(ROOT, firstUser ?? "")).toBe(true);
    expect(await harness(async (session) => rotated(session), secrets).manager.noCopilotSeat(ROOT)).toBe(true);
    await manager.save(ROOT, ssoSession({ userId: "u-2", refreshToken: "refresh-u2" }));
    expect(await manager.noCopilotSeat(ROOT)).toBe(false);
    await manager.save(ROOT, ssoSession({ userId: "u-1", refreshToken: "refresh-again" }));
    expect(await manager.noCopilotSeat(ROOT)).toBe(true);
    expect(await manager.forgetNoCopilotSeat(ROOT, firstUser ?? "")).toBe(true);
    expect(await manager.noCopilotSeat(ROOT)).toBe(false);
  });

  it("drops an answer for an account another window switched away from while the device flow waited", async () => {
    const secrets = new MemorySecrets();
    const { manager } = harness(async (session) => rotated(session), secrets);
    await manager.save(ROOT, ssoSession({ userId: "u-1" }));
    const startedBy = (await manager.copilotSeatOwner(ROOT)) ?? "";
    const otherWindow = harness(async (session) => rotated(session), secrets).manager;
    await otherWindow.save(ROOT, ssoSession({ userId: "u-2", refreshToken: "refresh-u2" }));
    expect(await manager.rememberNoCopilotSeat(ROOT, startedBy)).toBe(false);
    expect(await manager.noCopilotSeat(ROOT)).toBe(false);
    await otherWindow.save(ROOT, ssoSession({ userId: "u-1", refreshToken: "refresh-u1-again" }));
    expect(await manager.noCopilotSeat(ROOT)).toBe(false);
  });

  it("tells virtual keys apart without storing the key itself", async () => {
    const secrets = new MemorySecrets();
    const { manager } = harness(async (session) => rotated(session), secrets);
    await manager.save(ROOT, { kind: "key", apiKey: "first-virtual-key" });
    await manager.rememberNoCopilotSeat(ROOT, (await manager.copilotSeatOwner(ROOT)) ?? "");
    expect(await manager.noCopilotSeat(ROOT)).toBe(true);
    expect(secrets.values.get(`${NO_COPILOT_SEAT_KEY_PREFIX}${ROOT}`)).not.toContain("first-virtual-key");
    await manager.save(ROOT, { kind: "key", apiKey: "second-virtual-key" });
    expect(await manager.noCopilotSeat(ROOT)).toBe(false);
  });
});

describe("SessionManager change kinds", () => {
  it("tells a sign-in and a sign-out apart from a session the gateway ended", async () => {
    const { manager, changeKinds } = harness(async () => ({ kind: "invalid_grant" }));
    await manager.save(ROOT, { kind: "key", apiKey: "test-key-1" });
    await manager.endSession(ROOT, "test-key-1");
    await manager.save(ROOT, expiringSoon);
    await manager.credential(ROOT);
    await manager.save(ROOT, { kind: "key", apiKey: "test-key-2" });
    await manager.signOut(ROOT);
    expect(changeKinds).toEqual(["signed_in", "session_ended", "signed_in", "session_ended", "signed_in", "signed_out"]);
  });
});

describe("SessionManager.endSession", () => {
  it("clears a virtual key or SSO session the gateway rejected and says the sign-in changed", async () => {
    const { manager, secrets, changes } = harness(async (session) => rotated(session));
    await manager.save(ROOT, { kind: "key", apiKey: "test-key-revoked" });
    const before = changes.count;
    expect(await manager.endSession(ROOT, "test-key-revoked")).toBe("ended");
    expect(await manager.credential(ROOT)).toEqual({ kind: "signed_out" });
    expect(changes.count).toBe(before + 1);
    await manager.save(ROOT, ssoSession({ accessToken: "access-deleted-user" }));
    expect(await manager.endSession(ROOT, "access-deleted-user")).toBe("ended");
    expect(await manager.credential(ROOT)).toEqual({ kind: "signed_out" });
  });

  it("keeps a newer sign-in when the rejected credential is no longer the stored one", async () => {
    const { manager, changes } = harness(async (session) => rotated(session));
    await manager.save(ROOT, ssoSession({ accessToken: "access-new" }));
    const before = changes.count;
    expect(await manager.endSession(ROOT, "access-old")).toBe("newer_kept");
    expect(await manager.credential(ROOT)).toEqual({ kind: "ok", apiKey: "access-new", mode: "sso" });
    expect(changes.count).toBe(before);
  });
});

describe("parseStoredSession", () => {
  it("rejects anything that is not a complete session", () => {
    expect(parseStoredSession(undefined)).toBeUndefined();
    expect(parseStoredSession("not json")).toBeUndefined();
    expect(parseStoredSession(JSON.stringify({ kind: "key" }))).toBeUndefined();
    const { refreshToken: _dropped, ...withoutRefresh } = ssoSession();
    expect(parseStoredSession(JSON.stringify(withoutRefresh))).toBeUndefined();
    expect(parseStoredSession(JSON.stringify(ssoSession()))).toEqual(ssoSession());
  });
});

describe("callWithSession", () => {
  const sessions = (mode: "sso" | "key", renewed: string | undefined): SessionAccess & { readonly renewals: string[] } => {
    const renewals: string[] = [];
    return {
      renewals,
      credential: async () => ({ kind: "ok", apiKey: "first", mode }),
      renewAfterRejection: async (_root, rejected) => {
        renewals.push(rejected);
        return renewed === undefined ? { kind: "signed_out" } : { kind: "ok", apiKey: renewed, mode };
      },
      endSession: async () => "ended",
    };
  };

  it("retries an SSO call once with the renewed token when the first answer was an expired session", async () => {
    const access = sessions("sso", "second");
    const calls: string[] = [];
    const result = await callWithSession(access, ROOT, async (apiKey) => {
      calls.push(apiKey);
      return apiKey === "first" ? "expired" : "ok";
    }, (value) => value === "expired");
    expect(result).toEqual({ kind: "done", value: "ok", apiKey: "second", mode: "sso" });
    expect(calls).toEqual(["first", "second"]);
  });

  it("never retries more than once", async () => {
    const calls: string[] = [];
    const result = await callWithSession(sessions("sso", "second"), ROOT, async (apiKey) => {
      calls.push(apiKey);
      return "expired";
    }, () => true);
    expect(result).toEqual({ kind: "done", value: "expired", apiKey: "second", mode: "sso" });
    expect(calls).toEqual(["first", "second"]);
  });

  it("does not retry a virtual key and reports signed out when renewal ends the session", async () => {
    const keyAccess = sessions("key", "second");
    expect(await callWithSession(keyAccess, ROOT, async () => "expired", () => true)).toEqual({ kind: "done", value: "expired", apiKey: "first", mode: "key" });
    expect(keyAccess.renewals).toEqual([]);
    expect(await callWithSession(sessions("sso", undefined), ROOT, async () => "expired", () => true)).toEqual({ kind: "signed_out", renewalFailed: true });
  });

  it("sends nothing with a sign-in the policy refuses, whether it is refused at once or at renewal", async () => {
    const refused: CredentialLookup = { kind: "wrong_sign_in", message: SSO_REQUIRED, apiKey: "first" };
    const calls: string[] = [];
    const call = async (apiKey: string): Promise<string> => {
      calls.push(apiKey);
      return "expired";
    };
    const refusedAtOnce: SessionAccess = { ...sessions("key", undefined), credential: async () => refused };
    expect(await callWithSession(refusedAtOnce, ROOT, call, () => true)).toEqual(refused);
    expect(calls).toEqual([]);
    const refusedAtRenewal: SessionAccess = { ...sessions("sso", undefined), renewAfterRejection: async () => refused };
    expect(await callWithSession(refusedAtRenewal, ROOT, call, () => true)).toEqual(refused);
    expect(calls).toEqual(["first"]);
  });
});
