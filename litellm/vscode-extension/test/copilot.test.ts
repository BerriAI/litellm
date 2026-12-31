import { describe, expect, it } from "vitest";
import type { ApiResult } from "../src/api";
import {
  OneAtATime,
  SLOW_DOWN_STEP_SECONDS,
  connectCopilotSeats,
  createCopilotApi,
  hasUnconnectedCopilotSeat,
  pollUntilSettled,
  reconnectCopilotSeat,
  seatReady,
  type CopilotApi,
  type CopilotConnection,
  type PollClock,
  type PollResponse,
  type StartedFlow,
} from "../src/copilot";
import { describeFailure } from "../src/failures";
import { Commands } from "../src/ids";
import { signInModeRefusal } from "../src/policy";
import { SessionManager, type CredentialLookup, type SessionAccess, type StoredSession } from "../src/session";

const flow: StartedFlow = { userCode: "8F2K-QX7P", verificationUri: "https://github.com/login/device", expiresIn: 900, interval: 5, flowHandle: "handle-1" };

interface FakeClock extends PollClock {
  readonly sleeps: readonly number[];
}

const fakeClock = (start = 0): FakeClock => {
  const sleeps: number[] = [];
  const state = { now: start };
  return {
    sleeps,
    now: () => state.now,
    sleep: async (milliseconds) => {
      sleeps.push(milliseconds);
      state.now += milliseconds;
    },
  };
};

const ok = <T>(value: T): ApiResult<T> => ({ kind: "ok", value });

const poll = (status: PollResponse["status"], extra: Partial<PollResponse> = {}): ApiResult<PollResponse> =>
  ok({ status, interval: undefined, githubLogin: undefined, ...extra });

const scriptedApi = (
  polls: readonly ApiResult<PollResponse>[],
  connections: readonly CopilotConnection[] = [],
): CopilotApi & { readonly polled: readonly string[]; readonly started: readonly string[] } => {
  const polled: string[] = [];
  const started: string[] = [];
  return {
    polled,
    started,
    listConnections: async () => ok(connections),
    start: async (credentialName) => {
      started.push(credentialName);
      return ok({ ...flow, flowHandle: `handle-${credentialName}` });
    },
    poll: async (credentialName, flowHandle) => {
      polled.push(`${credentialName}:${flowHandle}`);
      return polls[polled.length - 1] ?? poll("pending");
    },
    disconnect: async (credentialName) => {
      started.push(`disconnect:${credentialName}`);
      return ok(undefined);
    },
  };
};

const signal = (): AbortSignal => new AbortController().signal;

describe("pollUntilSettled", () => {
  it("polls at the gateway's interval until GitHub reports the connection", async () => {
    const clock = fakeClock();
    const api = scriptedApi([poll("pending"), poll("pending"), poll("connected", { githubLogin: "priya-raman-nw" })]);
    expect(await pollUntilSettled(api, "copilot", flow, 0, clock, signal())).toEqual({ kind: "connected", githubLogin: "priya-raman-nw" });
    expect(clock.sleeps).toEqual([5000, 5000, 5000]);
    expect(api.polled).toEqual(["copilot:handle-1", "copilot:handle-1", "copilot:handle-1"]);
  });

  it("adds five seconds on slow_down and keeps the longer wait afterwards", async () => {
    const clock = fakeClock();
    const api = scriptedApi([poll("slow_down"), poll("pending"), poll("connected")]);
    await pollUntilSettled(api, "copilot", flow, 0, clock, signal());
    expect(SLOW_DOWN_STEP_SECONDS).toBe(5);
    expect(clock.sleeps).toEqual([5000, 10000, 10000]);
  });

  it("honors a longer interval GitHub asks for on slow_down", async () => {
    const clock = fakeClock();
    await pollUntilSettled(scriptedApi([poll("slow_down", { interval: 20 }), poll("connected")]), "copilot", flow, 0, clock, signal());
    expect(clock.sleeps).toEqual([5000, 20000]);
  });

  it("stops on each terminal status", async () => {
    const outcomes = await Promise.all(
      (["denied", "expired", "no_copilot_seat"] as const).map((status) => pollUntilSettled(scriptedApi([poll(status)]), "copilot", flow, 0, fakeClock(), signal())),
    );
    expect(outcomes).toEqual([{ kind: "denied" }, { kind: "expired" }, { kind: "no_copilot_seat" }]);
  });

  it("gives up as expired before a poll would land after the code expires", async () => {
    const clock = fakeClock();
    const api = scriptedApi([]);
    expect(await pollUntilSettled(api, "copilot", { ...flow, expiresIn: 12 }, 0, clock, signal())).toEqual({ kind: "expired" });
    expect(api.polled).toHaveLength(2);
    expect(clock.sleeps).toEqual([5000, 5000]);
  });

  it("returns the gateway failure and stops when cancelled", async () => {
    const failure: ApiResult<PollResponse> = { kind: "failed", failure: { kind: "unreachable", reason: "ECONNREFUSED" }, status: undefined };
    expect(await pollUntilSettled(scriptedApi([failure]), "copilot", flow, 0, fakeClock(), signal())).toEqual({
      kind: "failed",
      failure: { kind: "unreachable", reason: "ECONNREFUSED" },
    });
    const controller = new AbortController();
    const cancelling: PollClock = { now: () => 0, sleep: async () => controller.abort() };
    const api = scriptedApi([]);
    expect(await pollUntilSettled(api, "copilot", flow, 0, cancelling, controller.signal)).toEqual({ kind: "cancelled" });
    expect(api.polled).toEqual([]);
  });
});

const connection = (credentialName: string, connected: boolean, provider = "github_copilot", githubLogin?: string): CopilotConnection => ({
  credentialName,
  provider,
  connected,
  githubLogin,
});

describe("connectCopilotSeats", () => {
  it("treats a gateway with no Copilot seat models as done", async () => {
    const api = scriptedApi([], [connection("other", false, "some_future_provider")]);
    const prompted: StartedFlow[] = [];
    expect(await connectCopilotSeats(api, async (started) => void prompted.push(started), fakeClock(), signal())).toEqual({
      kind: "none_needed",
      connectedAs: [],
    });
    expect(api.started).toEqual([]);
    expect(prompted).toEqual([]);
  });

  it("reports who is already connected when nothing is left to connect", async () => {
    const api = scriptedApi([], [connection("copilot", true, "github_copilot", "priya-raman-nw")]);
    expect(await connectCopilotSeats(api, async () => undefined, fakeClock(), signal())).toEqual({ kind: "none_needed", connectedAs: ["priya-raman-nw"] });
  });

  it("shows the device code for each unconnected seat and connects them in turn", async () => {
    const api = scriptedApi(
      [poll("connected", { githubLogin: "priya" }), poll("connected", { githubLogin: "priya" })],
      [connection("copilot-a", false), connection("copilot-done", true), connection("copilot-b", false)],
    );
    const prompted: string[] = [];
    const result = await connectCopilotSeats(api, async (started) => void prompted.push(started.flowHandle), fakeClock(), signal());
    expect(api.started).toEqual(["copilot-a", "copilot-b"]);
    expect(prompted).toEqual(["handle-copilot-a", "handle-copilot-b"]);
    expect(result).toEqual({ kind: "finished", credentialName: "copilot-b", outcome: { kind: "connected", githubLogin: "priya" } });
  });

  it("stops at the first seat that does not connect", async () => {
    const api = scriptedApi([poll("no_copilot_seat")], [connection("copilot-a", false), connection("copilot-b", false)]);
    expect(await connectCopilotSeats(api, async () => undefined, fakeClock(), signal())).toEqual({
      kind: "finished",
      credentialName: "copilot-a",
      outcome: { kind: "no_copilot_seat" },
    });
    expect(api.started).toEqual(["copilot-a"]);
  });
});

describe("OneAtATime around the Copilot seat flow", () => {
  it("starts one device flow and turns a second request away while the first one runs", async () => {
    const release = { resolve: (): void => undefined };
    const approved = new Promise<void>((resolve) => {
      release.resolve = resolve;
    });
    const api = scriptedApi([poll("connected", { githubLogin: "priya" })], [connection("copilot", false)]);
    const waitingClock: PollClock = { now: () => 0, sleep: () => approved };
    const guard = new OneAtATime();
    const connect = () => guard.run(() => connectCopilotSeats(api, async () => undefined, waitingClock, signal()));
    const first = connect();
    const second = await connect();
    release.resolve();
    expect(second).toEqual({ kind: "busy" });
    expect(await first).toEqual({ kind: "ran", value: { kind: "finished", credentialName: "copilot", outcome: { kind: "connected", githubLogin: "priya" } } });
    expect(api.started).toEqual(["copilot"]);
  });

  it("lets a new flow start once the previous one finished or failed", async () => {
    const guard = new OneAtATime();
    await expect(guard.run(async () => Promise.reject(new Error("boom")))).rejects.toThrow("boom");
    expect(await guard.run(async () => "again")).toEqual({ kind: "ran", value: "again" });
  });
});

describe("hasUnconnectedCopilotSeat", () => {
  it("is true only when the gateway lists a GitHub Copilot connection that is not connected", async () => {
    expect(await hasUnconnectedCopilotSeat(scriptedApi([], [connection("a", true), connection("b", false)]))).toBe(true);
    expect(await hasUnconnectedCopilotSeat(scriptedApi([], [connection("a", true), connection("x", false, "other")]))).toBe(false);
    const failing: CopilotApi = {
      ...scriptedApi([]),
      listConnections: async () => ({ kind: "failed", failure: { kind: "unreachable", reason: "ECONNREFUSED" }, status: undefined }),
    };
    expect(await hasUnconnectedCopilotSeat(failing)).toBe(false);
  });
});

describe("seatReady", () => {
  it("is ready only when every Copilot connection is connected, or there are none", () => {
    expect(seatReady([])).toBe(true);
    expect(seatReady([connection("a", true), connection("x", false, "other")])).toBe(true);
    expect(seatReady([connection("a", true), connection("b", false)])).toBe(false);
  });
});

interface Call {
  readonly url: string;
  readonly method: string | undefined;
  readonly authorization: string | null;
  readonly body: unknown;
}

const recordingFetch = (answer: (call: Call) => Response): { readonly fetch: typeof fetch; readonly calls: readonly Call[] } => {
  const calls: Call[] = [];
  const fetchImpl: typeof fetch = async (input, init) => {
    const call: Call = {
      url: String(input),
      method: init?.method,
      authorization: new Headers(init?.headers).get("authorization"),
      body: typeof init?.body === "string" ? JSON.parse(init.body) : undefined,
    };
    calls.push(call);
    return answer(call);
  };
  return { fetch: fetchImpl, calls };
};

const json = (status: number, body: unknown): Response => new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });

const signedIn = (token: string, renewed?: string): SessionAccess => ({
  credential: async (): Promise<CredentialLookup> => ({ kind: "ok", apiKey: token, mode: "sso" }),
  renewAfterRejection: async (): Promise<CredentialLookup> => (renewed === undefined ? { kind: "signed_out" } : { kind: "ok", apiKey: renewed, mode: "sso" }),
  endSession: async () => "ended",
});

describe("createCopilotApi", () => {
  const root = "https://litellm.example.com";

  it("calls the gateway's per-user connection endpoints with the session credential", async () => {
    const { fetch: fetchImpl, calls } = recordingFetch((call) => {
      if (call.url.endsWith("/user_connections")) {
        return json(200, { connections: [{ credential_name: "team/copilot", provider: "github_copilot", connected: false, github_login: null, connected_at: null }] });
      }
      if (call.url.endsWith("/start")) {
        return json(200, { user_code: "8F2K-QX7P", verification_uri: "https://github.com/login/device", expires_in: 900, interval: 5, flow_handle: "h" });
      }
      return json(200, { status: "slow_down", interval: 10 });
    });
    const api = createCopilotApi(fetchImpl, signedIn("sso-token"), root);
    expect(await api.listConnections()).toEqual(ok([connection("team/copilot", false)]));
    expect(await api.start("team/copilot")).toEqual(ok({ ...flow, flowHandle: "h" }));
    expect(await api.poll("team/copilot", "h")).toEqual(poll("slow_down", { interval: 10 }));
    expect(calls).toEqual([
      { url: `${root}/credentials/user_connections`, method: "GET", authorization: "Bearer sso-token", body: undefined },
      { url: `${root}/credentials/team%2Fcopilot/user_connection/start`, method: "POST", authorization: "Bearer sso-token", body: {} },
      { url: `${root}/credentials/team%2Fcopilot/user_connection/poll`, method: "POST", authorization: "Bearer sso-token", body: { flow_handle: "h" } },
    ]);
  });

  it("renews an expired session once and keeps the 404 status of an older gateway", async () => {
    const expired = json(401, { error: { message: "expired", type: "expired_key", param: null, code: "401" } });
    const { fetch: fetchImpl, calls } = recordingFetch((call) => (call.authorization === "Bearer old" ? expired : json(404, { detail: "Not Found" })));
    const result = await createCopilotApi(fetchImpl, signedIn("old", "new"), root).listConnections();
    expect(calls.map((call) => call.authorization)).toEqual(["Bearer old", "Bearer new"]);
    expect(result).toEqual({ kind: "failed", failure: { kind: "other", message: "Not Found" }, status: 404 });
  });

  it("sends nothing with a saved sign-in the policy refuses, for the seat flow and Reconnect, and says how to sign in", async () => {
    const refusal = "Platform Engineering requires SSO sign-in for LiteLLM, so the saved virtual key is not used. Sign in with SSO";
    const secrets = new Map<string, string>();
    const sessions = new SessionManager({
      secrets: {
        get: async (key) => secrets.get(key),
        store: async (key, value) => void secrets.set(key, value),
        delete: async (key) => void secrets.delete(key),
      },
      tokens: { refresh: async () => ({ kind: "invalid_grant" }), revoke: async () => undefined },
      now: () => 0,
      sleep: async () => undefined,
      log: { info: () => undefined, warn: () => undefined, error: () => undefined },
      onDidChange: () => undefined,
      signInRefusal: (mode: StoredSession["kind"]) => signInModeRefusal({ requiredSignIn: "sso", organization: "Platform Engineering" }, mode),
    });
    await sessions.save(root, { kind: "key", apiKey: "test-key-personal" });
    const { fetch: fetchImpl, calls } = recordingFetch(() => json(200, { connections: [] }));
    const api = createCopilotApi(fetchImpl, sessions, root);
    const results = [await api.listConnections(), await api.start("copilot"), await api.poll("copilot", "h"), await api.disconnect("copilot")];
    expect(calls).toEqual([]);
    const failure = { kind: "wrong_sign_in", message: refusal };
    expect(results).toEqual(results.map(() => ({ kind: "failed", failure, status: undefined })));
    const notice = describeFailure({ kind: "wrong_sign_in", message: refusal }, { model: "This model", gateway: root, teamName: undefined, budgetResets: {}, noCopilotSeat: false });
    expect(notice).toEqual({ message: refusal, action: { label: "Sign in", command: Commands.signIn } });
  });
});

describe("reconnectCopilotSeat", () => {
  it("drops the connection GitHub stopped accepting and runs the device flow for that credential", async () => {
    const api = scriptedApi([poll("connected", { githubLogin: "priya" })], [connection("copilot-seat", true, "github_copilot", "priya")]);
    const prompted: string[] = [];
    const result = await reconnectCopilotSeat(api, "copilot-seat", async (started) => void prompted.push(started.userCode), fakeClock(), signal());
    expect(api.started).toEqual(["disconnect:copilot-seat", "copilot-seat"]);
    expect(prompted).toEqual(["8F2K-QX7P"]);
    expect(result).toEqual({ kind: "finished", credentialName: "copilot-seat", outcome: { kind: "connected", githubLogin: "priya" } });
  });

  it("starts no device flow when the old connection cannot be dropped", async () => {
    const api: CopilotApi = {
      ...scriptedApi([]),
      disconnect: async () => ({ kind: "failed", failure: { kind: "unreachable", reason: "ECONNREFUSED" }, status: undefined }),
    };
    const started: string[] = [];
    const tracked: CopilotApi = {
      ...api,
      start: async (name) => {
        started.push(name);
        return api.start(name);
      },
    };
    expect(await reconnectCopilotSeat(tracked, "copilot-seat", async () => undefined, fakeClock(), signal())).toEqual({
      kind: "failed",
      failure: { kind: "unreachable", reason: "ECONNREFUSED" },
    });
    expect(started).toEqual([]);
  });

  it("shares the one-flow-at-a-time guard with Connect", async () => {
    const release = { resolve: (): void => undefined };
    const approved = new Promise<void>((resolve) => {
      release.resolve = resolve;
    });
    const api = scriptedApi([poll("connected")], [connection("copilot-seat", false)]);
    const waitingClock: PollClock = { now: () => 0, sleep: () => approved };
    const guard = new OneAtATime();
    const connecting = guard.run(() => connectCopilotSeats(api, async () => undefined, waitingClock, signal()));
    expect(await guard.run(() => reconnectCopilotSeat(api, "copilot-seat", async () => undefined, waitingClock, signal()))).toEqual({ kind: "busy" });
    release.resolve();
    await connecting;
    expect(api.started).toEqual(["copilot-seat"]);
  });
});

describe("createCopilotApi.disconnect", () => {
  it("deletes the caller's connection for that credential", async () => {
    const { fetch: fetchImpl, calls } = recordingFetch(() => json(200, { status: "disconnected" }));
    expect(await createCopilotApi(fetchImpl, signedIn("sso-token"), "https://litellm.example.com").disconnect("team/copilot")).toEqual({
      kind: "ok",
      value: undefined,
    });
    expect(calls).toEqual([
      { url: "https://litellm.example.com/credentials/team%2Fcopilot/user_connection", method: "DELETE", authorization: "Bearer sso-token", body: undefined },
    ]);
  });
});
