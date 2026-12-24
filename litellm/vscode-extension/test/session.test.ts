import { describe, expect, it } from "vitest";
import {
  RENEW_BEFORE_EXPIRY_MS,
  ROTATION_GRACE_MS,
  SessionManager,
  callWithSession,
  parseStoredSession,
  sessionKey,
  type SecretStore,
  type SessionAccess,
  type SessionChange,
  type TokenClient,
} from "../src/session";
import type { RefreshResult, SsoSession } from "../src/sso";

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
  readonly changes: { count: number };
  readonly changeKinds: SessionChange[];
}

const harness = (refresh: (session: SsoSession) => Promise<RefreshResult>, secrets = new MemorySecrets()): Harness => {
  const clock = { now: NOW };
  const refreshed: SsoSession[] = [];
  const revoked: SsoSession[] = [];
  const warnings: string[] = [];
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
    log: { info: () => undefined, warn: (message) => warnings.push(message), error: () => undefined },
    onDidChange: (change) => {
      changes.count += 1;
      changeKinds.push(change);
    },
  });
  return { manager, secrets, refreshed, revoked, warnings, changes, changeKinds };
};

const stored = (secrets: MemorySecrets): unknown => JSON.parse(secrets.values.get(sessionKey(ROOT)) ?? "null");

const rotated = (session: SsoSession): RefreshResult => ({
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
    await manager.save(ROOT, { kind: "key", apiKey: "sk-virtual" });
    expect(await manager.credential(ROOT)).toEqual({ kind: "ok", apiKey: "sk-virtual", mode: "key" });
    expect(await manager.renewAfterRejection(ROOT, "sk-virtual")).toEqual({ kind: "signed_out" });
    expect(refreshed).toEqual([]);
  });
});

describe("two VS Code windows renewing one SSO session", () => {
  interface Window {
    readonly manager: SessionManager;
    readonly changes: SessionChange[];
  }

  const windowOver = (secrets: SecretStore, tokens: TokenClient, clock: { now: number }): Window => {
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
    });
    return { manager, changes };
  };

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
  it("revokes the session a new sign-in replaces, and revokes and deletes on sign-out", async () => {
    const { manager, secrets, revoked } = harness(async (session) => rotated(session));
    await manager.save(ROOT, ssoSession());
    await manager.save(ROOT, ssoSession({ refreshToken: "refresh-new" }));
    expect(revoked.map((session) => session.refreshToken)).toEqual(["refresh-1"]);
    await manager.signOut(ROOT);
    expect(revoked.map((session) => session.refreshToken)).toEqual(["refresh-1", "refresh-new"]);
    expect(secrets.values.size).toBe(0);
  });
});

describe("SessionManager change kinds", () => {
  it("tells a sign-in and a sign-out apart from a session the gateway ended", async () => {
    const { manager, changeKinds } = harness(async () => ({ kind: "invalid_grant" }));
    await manager.save(ROOT, { kind: "key", apiKey: "sk-1" });
    await manager.endSession(ROOT, "sk-1");
    await manager.save(ROOT, expiringSoon);
    await manager.credential(ROOT);
    await manager.save(ROOT, { kind: "key", apiKey: "sk-2" });
    await manager.signOut(ROOT);
    expect(changeKinds).toEqual(["signed_in", "session_ended", "signed_in", "session_ended", "signed_in", "signed_out"]);
  });
});

describe("SessionManager.endSession", () => {
  it("clears a virtual key or SSO session the gateway rejected and says the sign-in changed", async () => {
    const { manager, secrets, changes } = harness(async (session) => rotated(session));
    await manager.save(ROOT, { kind: "key", apiKey: "sk-revoked" });
    const before = changes.count;
    await manager.endSession(ROOT, "sk-revoked");
    expect(secrets.values.has(sessionKey(ROOT))).toBe(false);
    expect(changes.count).toBe(before + 1);
    await manager.save(ROOT, ssoSession({ accessToken: "access-deleted-user" }));
    await manager.endSession(ROOT, "access-deleted-user");
    expect(await manager.credential(ROOT)).toEqual({ kind: "signed_out" });
  });

  it("keeps a newer sign-in when the rejected credential is no longer the stored one", async () => {
    const { manager, changes } = harness(async (session) => rotated(session));
    await manager.save(ROOT, ssoSession({ accessToken: "access-new" }));
    const before = changes.count;
    await manager.endSession(ROOT, "access-old");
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
      endSession: async () => undefined,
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
});

describe("a refresh that finishes after the sign-in changed", () => {
  const heldRefresh = (): { readonly tokens: TokenClient; readonly release: () => void; readonly revoked: SsoSession[] } => {
    const gate = { open: (): void => undefined };
    const opened = new Promise<void>((resolve) => {
      gate.open = resolve;
    });
    const revoked: SsoSession[] = [];
    return {
      revoked,
      release: () => gate.open(),
      tokens: {
        refresh: async (session) => {
          await opened;
          return rotated(session);
        },
        revoke: async (session) => {
          revoked.push(session);
        },
      },
    };
  };

  const managerWith = (tokens: TokenClient, secrets: MemorySecrets): SessionManager =>
    new SessionManager({
      secrets,
      tokens,
      now: () => NOW,
      sleep: async () => undefined,
      log: { info: () => undefined, warn: () => undefined, error: () => undefined },
      onDidChange: () => undefined,
    });

  it("does not bring back a session the developer signed out of, and revokes the tokens it got", async () => {
    const secrets = new MemorySecrets();
    const held = heldRefresh();
    const manager = managerWith(held.tokens, secrets);
    await manager.save(ROOT, expiringSoon);
    const pending = manager.credential(ROOT);
    await new Promise((resolve) => setTimeout(resolve, 0));
    await manager.signOut(ROOT);
    held.release();
    expect(await pending).toEqual({ kind: "signed_out" });
    expect(secrets.values.has(sessionKey(ROOT))).toBe(false);
    expect(held.revoked.map((session) => session.refreshToken)).toContain("refresh-2");
  });

  it("keeps a new sign-in made while the old session was refreshing", async () => {
    const secrets = new MemorySecrets();
    const held = heldRefresh();
    const manager = managerWith(held.tokens, secrets);
    await manager.save(ROOT, expiringSoon);
    const pending = manager.credential(ROOT);
    await new Promise((resolve) => setTimeout(resolve, 0));
    await manager.save(ROOT, { kind: "key", apiKey: "sk-new" });
    held.release();
    expect(await pending).toEqual({ kind: "ok", apiKey: "sk-new", mode: "key" });
    expect(stored(secrets)).toEqual({ kind: "key", apiKey: "sk-new" });
  });
});
