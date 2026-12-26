import { gatewayCall, mapApi, type ApiResult } from "./api";
import type { GatewayFailure } from "./failures";
import { isRecord, optionalNumber, optionalString } from "./http";
import type { SessionAccess } from "./session";

export const GITHUB_COPILOT_PROVIDER = "github_copilot";
export const SLOW_DOWN_STEP_SECONDS = 5;

export interface CopilotConnection {
  readonly credentialName: string;
  readonly provider: string;
  readonly connected: boolean;
  readonly githubLogin: string | undefined;
}

export interface StartedFlow {
  readonly userCode: string;
  readonly verificationUri: string;
  readonly expiresIn: number;
  readonly interval: number;
  readonly flowHandle: string;
}

const POLL_STATUSES = ["pending", "slow_down", "expired", "denied", "no_copilot_seat", "connected"] as const;

export type PollStatus = (typeof POLL_STATUSES)[number];

export interface PollResponse {
  readonly status: PollStatus;
  readonly interval: number | undefined;
  readonly githubLogin: string | undefined;
}

export interface CopilotApi {
  listConnections(): Promise<ApiResult<readonly CopilotConnection[]>>;
  start(credentialName: string): Promise<ApiResult<StartedFlow>>;
  poll(credentialName: string, flowHandle: string): Promise<ApiResult<PollResponse>>;
  disconnect(credentialName: string): Promise<ApiResult<undefined>>;
}

export interface PollClock {
  now(): number;
  sleep(milliseconds: number, signal: AbortSignal): Promise<void>;
}

export type ConnectOutcome =
  | { readonly kind: "connected"; readonly githubLogin: string | undefined }
  | { readonly kind: "denied" }
  | { readonly kind: "expired" }
  | { readonly kind: "no_copilot_seat" }
  | { readonly kind: "failed"; readonly failure: GatewayFailure }
  | { readonly kind: "cancelled" };

export type SeatResult =
  | { readonly kind: "none_needed"; readonly connectedAs: readonly string[] }
  | { readonly kind: "finished"; readonly credentialName: string; readonly outcome: ConnectOutcome }
  | { readonly kind: "failed"; readonly failure: GatewayFailure };

export type SeatPrompt = (flow: StartedFlow) => Promise<void>;

export type SeatAnswer = "no_seat" | "has_seat" | undefined;

export const seatAnswer = (result: SeatResult): SeatAnswer => {
  switch (result.kind) {
    case "none_needed":
      return result.connectedAs.length > 0 ? "has_seat" : undefined;
    case "failed":
      return undefined;
    case "finished":
      return result.outcome.kind === "no_copilot_seat" ? "no_seat" : result.outcome.kind === "connected" ? "has_seat" : undefined;
  }
};

export const SYSTEM_CLOCK: PollClock = {
  now: () => Date.now(),
  sleep: (milliseconds, signal) =>
    new Promise((resolve) => {
      const timer = setTimeout(resolve, milliseconds);
      signal.addEventListener(
        "abort",
        () => {
          clearTimeout(timer);
          resolve();
        },
        { once: true },
      );
    }),
};

const isPollStatus = (value: unknown): value is PollStatus => POLL_STATUSES.some((status) => status === value);

const parseConnection = (value: unknown): CopilotConnection | undefined => {
  if (!isRecord(value) || typeof value.credential_name !== "string" || typeof value.provider !== "string") {
    return undefined;
  }
  return {
    credentialName: value.credential_name,
    provider: value.provider,
    connected: value.connected === true,
    githubLogin: optionalString(value.github_login),
  };
};

export const parseConnections = (body: unknown): readonly CopilotConnection[] | undefined =>
  isRecord(body) && Array.isArray(body.connections)
    ? body.connections.map(parseConnection).filter((connection): connection is CopilotConnection => connection !== undefined)
    : undefined;

export const parseStartedFlow = (body: unknown): StartedFlow | undefined => {
  if (!isRecord(body)) {
    return undefined;
  }
  const userCode = optionalString(body.user_code);
  const verificationUri = optionalString(body.verification_uri);
  const expiresIn = optionalNumber(body.expires_in);
  const interval = optionalNumber(body.interval);
  const flowHandle = optionalString(body.flow_handle);
  return userCode === undefined || verificationUri === undefined || expiresIn === undefined || interval === undefined || flowHandle === undefined
    ? undefined
    : { userCode, verificationUri, expiresIn, interval, flowHandle };
};

export const parsePollResponse = (body: unknown): PollResponse | undefined =>
  isRecord(body) && isPollStatus(body.status)
    ? { status: body.status, interval: optionalNumber(body.interval), githubLogin: optionalString(body.github_login) }
    : undefined;

export const copilotConnections = (connections: readonly CopilotConnection[]): readonly CopilotConnection[] =>
  connections.filter((connection) => connection.provider === GITHUB_COPILOT_PROVIDER);

export const seatReady = (connections: readonly CopilotConnection[]): boolean =>
  copilotConnections(connections).every((connection) => connection.connected);

const connectionPath = (root: string, credentialName: string, action: "start" | "poll"): string =>
  `${root}/credentials/${encodeURIComponent(credentialName)}/user_connection/${action}`;

const DISCONNECTED: undefined = undefined;

export const createCopilotApi = (fetchImpl: typeof fetch, sessions: SessionAccess, root: string): CopilotApi => ({
  async listConnections() {
    const result = await gatewayCall(fetchImpl, sessions, root, (apiKey) => ({
      method: "GET",
      url: `${root}/credentials/user_connections`,
      bearer: apiKey,
    }));
    return mapApi(result, parseConnections, "/credentials/user_connections");
  },
  async start(credentialName) {
    const result = await gatewayCall(fetchImpl, sessions, root, (apiKey) => ({
      method: "POST",
      url: connectionPath(root, credentialName, "start"),
      bearer: apiKey,
      body: { json: {} },
    }));
    return mapApi(result, parseStartedFlow, "user_connection/start");
  },
  async poll(credentialName, flowHandle) {
    const result = await gatewayCall(fetchImpl, sessions, root, (apiKey) => ({
      method: "POST",
      url: connectionPath(root, credentialName, "poll"),
      bearer: apiKey,
      body: { json: { flow_handle: flowHandle } },
    }));
    return mapApi(result, parsePollResponse, "user_connection/poll");
  },
  async disconnect(credentialName) {
    const result = await gatewayCall(fetchImpl, sessions, root, (apiKey) => ({
      method: "DELETE",
      url: `${root}/credentials/${encodeURIComponent(credentialName)}/user_connection`,
      bearer: apiKey,
    }));
    return result.kind === "failed" ? result : { kind: "ok", value: DISCONNECTED };
  },
});

export const pollUntilSettled = (
  api: CopilotApi,
  credentialName: string,
  flow: StartedFlow,
  requestedAt: number,
  clock: PollClock,
  signal: AbortSignal,
): Promise<ConnectOutcome> => {
  const expiresAt = requestedAt + flow.expiresIn * 1000;
  const pollAfter = async (intervalSeconds: number): Promise<ConnectOutcome> => {
    if (clock.now() + intervalSeconds * 1000 >= expiresAt) {
      return { kind: "expired" };
    }
    await clock.sleep(intervalSeconds * 1000, signal);
    if (signal.aborted) {
      return { kind: "cancelled" };
    }
    const polled = await api.poll(credentialName, flow.flowHandle);
    if (polled.kind === "failed") {
      return { kind: "failed", failure: polled.failure };
    }
    const { status, interval, githubLogin } = polled.value;
    switch (status) {
      case "pending":
        return pollAfter(interval ?? intervalSeconds);
      case "slow_down":
        return pollAfter(Math.max(intervalSeconds + SLOW_DOWN_STEP_SECONDS, interval ?? 0));
      case "connected":
        return { kind: "connected", githubLogin };
      case "denied":
      case "expired":
      case "no_copilot_seat":
        return { kind: status };
    }
  };
  return pollAfter(flow.interval);
};

const connectOne = async (
  api: CopilotApi,
  connection: CopilotConnection,
  prompt: SeatPrompt,
  clock: PollClock,
  signal: AbortSignal,
): Promise<ConnectOutcome> => {
  const requestedAt = clock.now();
  const started = await api.start(connection.credentialName);
  if (started.kind === "failed") {
    return { kind: "failed", failure: started.failure };
  }
  await prompt(started.value);
  return pollUntilSettled(api, connection.credentialName, started.value, requestedAt, clock, signal);
};

const connectEach = async (
  api: CopilotApi,
  [first, ...rest]: readonly [CopilotConnection, ...CopilotConnection[]],
  prompt: SeatPrompt,
  clock: PollClock,
  signal: AbortSignal,
): Promise<SeatResult> => {
  const outcome = await connectOne(api, first, prompt, clock, signal);
  const [next, ...remaining] = rest;
  return outcome.kind === "connected" && next !== undefined
    ? connectEach(api, [next, ...remaining], prompt, clock, signal)
    : { kind: "finished", credentialName: first.credentialName, outcome };
};

export const reconnectCopilotSeat = async (
  api: CopilotApi,
  credentialName: string,
  prompt: SeatPrompt,
  clock: PollClock,
  signal: AbortSignal,
): Promise<SeatResult> => {
  const disconnected = await api.disconnect(credentialName);
  if (disconnected.kind === "failed") {
    return { kind: "failed", failure: disconnected.failure };
  }
  const outcome = await connectOne(api, { credentialName, provider: GITHUB_COPILOT_PROVIDER, connected: false, githubLogin: undefined }, prompt, clock, signal);
  return { kind: "finished", credentialName, outcome };
};

export const connectCopilotSeats = async (api: CopilotApi, prompt: SeatPrompt, clock: PollClock, signal: AbortSignal): Promise<SeatResult> => {
  const listed = await api.listConnections();
  if (listed.kind === "failed") {
    return { kind: "failed", failure: listed.failure };
  }
  const copilot = copilotConnections(listed.value);
  const [first, ...rest] = copilot.filter((connection) => !connection.connected);
  if (first === undefined) {
    return {
      kind: "none_needed",
      connectedAs: copilot.map((connection) => connection.githubLogin).filter((login): login is string => login !== undefined),
    };
  }
  return connectEach(api, [first, ...rest], prompt, clock, signal);
};

export const hasUnconnectedCopilotSeat = async (api: CopilotApi): Promise<boolean> => {
  const listed = await api.listConnections();
  return listed.kind === "ok" && !seatReady(listed.value);
};

export type GuardedRun<T> = { readonly kind: "ran"; readonly value: T } | { readonly kind: "busy" };

export class OneAtATime {
  private running = false;

  async run<T>(task: () => PromiseLike<T>): Promise<GuardedRun<T>> {
    if (this.running) {
      return { kind: "busy" };
    }
    this.running = true;
    try {
      return { kind: "ran", value: await task() };
    } finally {
      this.running = false;
    }
  }
}
