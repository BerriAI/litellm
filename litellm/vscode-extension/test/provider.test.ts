import { readFileSync } from "node:fs";
import { join } from "node:path";
import { APIConnectionError, APIError } from "openai";
import type { ChatCompletionChunk, ChatCompletionCreateParamsStreaming } from "openai/resources/chat/completions";
import { describe, expect, it, vi } from "vitest";
import type * as vscode from "vscode";
import type { ApiResult } from "../src/api";
import type { CopilotApi, CopilotConnection } from "../src/copilot";
import { SIGNED_OUT_NOTICE, type FailureNotice } from "../src/failures";
import type { ChatStream, GatewayClient, GatewayConfig, ModelGroupsResult } from "../src/gateway";
import { Commands, SESSION_VENDOR, VENDOR } from "../src/ids";
import { ESTIMATED_TOKENS_PER_IMAGE } from "../src/messages";
import {
  LiteLLMChatProvider,
  TRUNCATED_MESSAGE,
  type ConnectionSettings,
  type InputChange,
  type LiteLLMModel,
  type ModelRoute,
  type ProviderDeps,
  type RequestSummary,
} from "../src/provider";
import { effectiveSettings, loadPolicy, parsePowerShellPolicy, signInModeRefusal } from "../src/policy";
import { SessionManager, type CredentialLookup, type SecretStore, type SessionAccess, type SessionEnd, type StoredSession } from "../src/session";
import type { SettledRefresh } from "../src/sso";
import { StatusController } from "../src/status";
import { CancellationTokenSource, LanguageModelTextPart, LanguageModelToolCallPart } from "./vscode-mock";

interface StreamRequest {
  readonly config: GatewayConfig;
  readonly params: ChatCompletionCreateParamsStreaming;
}

interface FakeGateway extends GatewayClient {
  readonly listCalls: readonly GatewayConfig[];
  readonly streamRequests: readonly StreamRequest[];
}

type StreamBehavior = (config: GatewayConfig, signal: AbortSignal) => ChatStream | Error;

const chunk = (delta: ChatCompletionChunk.Choice.Delta, finishReason: ChatCompletionChunk.Choice["finish_reason"] = null): ChatCompletionChunk => ({
  id: "chatcmpl-1",
  object: "chat.completion.chunk",
  created: 0,
  model: "gpt-5.6",
  choices: [{ index: 0, delta, finish_reason: finishReason }],
});

const usageChunk = (promptTokens: number, completionTokens: number): ChatCompletionChunk => ({
  id: "chatcmpl-1",
  object: "chat.completion.chunk",
  created: 0,
  model: "gpt-5.6",
  choices: [],
  usage: { prompt_tokens: promptTokens, completion_tokens: completionTokens, total_tokens: promptTokens + completionTokens },
});

const streamOf = (chunks: AsyncIterable<ChatCompletionChunk>, fallbackErrors?: string, attemptedFallbacks = 0): ChatStream => ({
  chunks,
  fallbackErrors,
  attemptedFallbacks,
});

const emptyStream = (): ChatStream => streamOf((async function* () {})());

const gatewayError = (status: number, type: string, message: string): APIError =>
  APIError.generate(status, { error: { message, type, param: null, code: String(status) } }, undefined, new Headers());

const modelGroups: ModelGroupsResult = {
  kind: "ok",
  groups: [
    {
      modelGroup: "gpt-5.6",
      providers: ["openai"],
      mode: "chat",
      maxInputTokens: 922000,
      maxOutputTokens: 128000,
      inputCostPerToken: 4e-6,
      outputCostPerToken: 2e-5,
      supportsVision: true,
      supportsFunctionCalling: true,
      supportedReasoningEfforts: ["low", "high"],
    },
  ],
};

const fakeGateway = (listResult: ModelGroupsResult = modelGroups, stream: StreamBehavior = () => emptyStream()): FakeGateway => {
  const listCalls: GatewayConfig[] = [];
  const streamRequests: StreamRequest[] = [];
  return {
    listCalls,
    streamRequests,
    async listModelGroups(config) {
      listCalls.push(config);
      return listResult;
    },
    async listModelGroupsAsBefore(config) {
      listCalls.push(config);
      return listResult;
    },
    async streamChatCompletion(config, params, signal) {
      streamRequests.push({ config, params });
      const outcome = stream(config, signal);
      if (outcome instanceof Error) {
        throw outcome;
      }
      return outcome;
    },
  };
};

class FakeSessions implements SessionAccess {
  credentialCalls = 0;
  renewals: string[] = [];
  ended: string[] = [];

  constructor(
    private token: string | undefined,
    private readonly renewedToken: string | undefined = undefined,
    private readonly mode: "sso" | "key" = "sso",
  ) {}

  rotate(token: string): void {
    this.token = token;
  }

  async credential(): Promise<CredentialLookup> {
    this.credentialCalls += 1;
    return this.token === undefined ? { kind: "signed_out" } : { kind: "ok", apiKey: this.token, mode: this.mode };
  }

  async renewAfterRejection(_root: string, rejected: string): Promise<CredentialLookup> {
    this.renewals.push(rejected);
    this.token = this.renewedToken;
    return this.token === undefined ? { kind: "signed_out" } : { kind: "ok", apiKey: this.token, mode: "sso" };
  }

  async endSession(_root: string, rejected: string): Promise<SessionEnd> {
    this.ended.push(rejected);
    if (this.token !== undefined && this.token !== rejected) {
      return "newer_kept";
    }
    this.token = undefined;
    return "ended";
  }
}

interface FakeCopilot {
  readonly api: (gatewayRoot: string) => CopilotApi;
  readonly listedFor: string[];
}

const fakeCopilot = (connections: readonly CopilotConnection[]): FakeCopilot => {
  const listedFor: string[] = [];
  const unused = async (): Promise<ApiResult<never>> => ({ kind: "failed", failure: { kind: "other", message: "unused" }, status: undefined });
  return {
    listedFor,
    api: (gatewayRoot) => ({
      listConnections: async () => {
        listedFor.push(gatewayRoot);
        return { kind: "ok", value: connections };
      },
      start: unused,
      poll: unused,
      disconnect: unused,
    }),
  };
};

const seat = (connected: boolean): CopilotConnection => ({ credentialName: "copilot-seat", provider: "github_copilot", connected, githubLogin: undefined });

class FakeInputs {
  private listeners: ((change: InputChange) => void)[] = [];

  readonly subscribe = (listener: (change: InputChange) => void): { dispose(): void } => {
    this.listeners = [...this.listeners, listener];
    return {
      dispose: () => {
        this.listeners = this.listeners.filter((candidate) => candidate !== listener);
      },
    };
  };

  fire(change: InputChange): void {
    this.listeners.forEach((listener) => listener(change));
  }
}

interface Harness {
  readonly provider: LiteLLMChatProvider;
  readonly errors: readonly FailureNotice[];
  readonly warnings: readonly FailureNotice[];
  readonly finished: readonly RequestSummary[];
  readonly inputs: FakeInputs;
}

const SESSION_ROOT = "https://litellm.example.com";

const BLOCKED_LISTING: ModelGroupsResult = {
  kind: "http_error",
  status: 401,
  body: JSON.stringify({ error: { message: "Authentication Error, Key is blocked.", type: "auth_error", param: null, code: "401" } }),
};

const harness = (overrides: Partial<ProviderDeps> & { readonly connection?: () => ConnectionSettings } = {}): Harness => {
  const errors: FailureNotice[] = [];
  const warnings: FailureNotice[] = [];
  const finished: RequestSummary[] = [];
  const inputs = new FakeInputs();
  const provider = new LiteLLMChatProvider({
    gateway: fakeGateway(),
    sessions: new FakeSessions(undefined),
    connection: () => ({ blocked: undefined, gatewayRoot: SESSION_ROOT, lockedGateway: undefined, organization: undefined }),
    notifier: { error: (notice) => errors.push(notice), warning: (notice) => warnings.push(notice) },
    account: () => ({ teamName: "Payments Platform", budgetResets: { user: "2027-01-01T00:00:00Z", team: "2027-02-01T00:00:00Z" }, noCopilotSeat: false }),
    onRequestFinished: (summary) => finished.push(summary),
    copilotApi: fakeCopilot([]).api,
    onDidChangeInputs: inputs.subscribe,
    ready: async () => undefined,
    ...overrides,
  });
  return { provider, errors, warnings, finished, inputs };
};

const token = (): vscode.CancellationToken => new CancellationTokenSource().token as unknown as vscode.CancellationToken;

const prepare = (configuration: Record<string, unknown> | undefined): vscode.PrepareLanguageModelChatModelOptions =>
  ({ silent: true, configuration }) as vscode.PrepareLanguageModelChatModelOptions;

const gateway: GatewayConfig = { baseUrl: "http://127.0.0.1:4000", apiKey: "test-key-test" };

const manualRoute: ModelRoute = { kind: "manual", gateway };
const sessionRoute: ModelRoute = { kind: "session", gatewayRoot: SESSION_ROOT };

const model = (overrides: Partial<LiteLLMModel> = {}): LiteLLMModel => ({
  id: "gpt-5.6",
  name: "gpt-5.6",
  family: "gpt-5.6",
  version: "1.0",
  maxInputTokens: 922000,
  maxOutputTokens: 128000,
  capabilities: { imageInput: true, toolCalling: true },
  route: manualRoute,
  prices: { inputCostPerToken: 4e-6, outputCostPerToken: 2e-5 },
  providers: ["openai"],
  groupPrices: {},
  ...overrides,
});

const userMessage = (parts: readonly unknown[]): vscode.LanguageModelChatRequestMessage =>
  ({ role: 1, content: parts, name: undefined }) as vscode.LanguageModelChatRequestMessage;

const responseOptions = (overrides: Partial<vscode.ProvideLanguageModelChatResponseOptions> = {}): vscode.ProvideLanguageModelChatResponseOptions =>
  ({ toolMode: 1, ...overrides }) as vscode.ProvideLanguageModelChatResponseOptions;

const collect = (
  provider: LiteLLMChatProvider,
  target: LiteLLMModel = model(),
  cancellation: CancellationTokenSource = new CancellationTokenSource(),
): { readonly parts: readonly vscode.LanguageModelResponsePart[]; readonly run: Promise<void> } => {
  const parts: vscode.LanguageModelResponsePart[] = [];
  const run = provider.provideLanguageModelChatResponse(
    target,
    [userMessage([{ value: "hi" }])],
    responseOptions(),
    { report: (part) => parts.push(part) },
    cancellation.token as unknown as vscode.CancellationToken,
  );
  return { parts, run };
};

describe("provideLanguageModelChatInformation for a manually configured provider group", () => {
  it("names the API key when the stored secret is gone instead of listing nothing", async () => {
    const client = fakeGateway();
    await expect(harness({ gateway: client }).provider.provideLanguageModelChatInformation(prepare({ baseUrl: "http://127.0.0.1:4000" }), token())).rejects.toThrow(
      /missing its API key/,
    );
    expect(client.listCalls).toEqual([]);
  });

  it("rejects a gateway URL that is not http or https", async () => {
    await expect(
      harness().provider.provideLanguageModelChatInformation(prepare({ baseUrl: "litellm.example.com", apiKey: "sk" }), token()),
    ).rejects.toThrow(/"litellm.example.com" is not an http or https URL/);
  });

  it("lists the gateway's chat models with pricing, effort choices, and its own key, signed in or not", async () => {
    const client = fakeGateway();
    const models = await harness({ gateway: client, sessions: new FakeSessions(undefined) }).provider.provideLanguageModelChatInformation(
      prepare({ baseUrl: "http://127.0.0.1:4000/v1/", apiKey: "test-key-test" }),
      token(),
    );
    expect(client.listCalls).toEqual([gateway]);
    expect(models).toEqual([
      expect.objectContaining({
        id: "gpt-5.6",
        detail: "$4.00 in / $20.00 out per 1M tokens",
        pricing: "$4/$20",
        maxInputTokens: 922000,
        capabilities: { imageInput: true, toolCalling: true },
        configurationSchema: expect.objectContaining({ properties: expect.objectContaining({ reasoningEffort: expect.anything() }) }),
        route: manualRoute,
        providers: ["openai"],
        prices: { inputCostPerToken: 4e-6, outputCostPerToken: 2e-5 },
      }),
    ]);
  });

  it("shows the gateway's error message, not its whole JSON body, when discovery fails", async () => {
    const body = JSON.stringify({
      error: { message: "Authentication Error, Invalid proxy server token passed", type: "auth_error", param: "sk-...abcd", code: "401" },
    });
    await expect(
      harness({ gateway: fakeGateway({ kind: "http_error", status: 401, body }) }).provider.provideLanguageModelChatInformation(
        prepare({ baseUrl: "http://127.0.0.1:4000", apiKey: "test-key-bad" }),
        token(),
      ),
    ).rejects.toThrow("LiteLLM gateway at http://127.0.0.1:4000 answered 401 for /model_group/info: Authentication Error, Invalid proxy server token passed");
  });

  it("refuses every hand-added group while the managed policy locks the connection, the approved gateway's included", async () => {
    const client = fakeGateway();
    const locked = harness({
      gateway: client,
      connection: () => ({ blocked: undefined, gatewayRoot: SESSION_ROOT, lockedGateway: SESSION_ROOT, organization: "Platform Engineering" }),
    });
    const refusal = `Platform Engineering manages the LiteLLM connection and only allows the gateway at ${SESSION_ROOT}`;
    await expect(
      locked.provider.provideLanguageModelChatInformation(prepare({ baseUrl: "https://other.example.com", apiKey: "sk" }), token()),
    ).rejects.toThrow(refusal);
    await expect(
      locked.provider.provideLanguageModelChatInformation(prepare({ baseUrl: `${SESSION_ROOT}/v1/`, apiKey: "test-key-any" }), token()),
    ).rejects.toThrow(refusal);
    expect(client.listCalls).toEqual([]);
  });
});

describe("modelsOf, which gives signed-in models a vendor of their own", () => {
  const signedIn = () => harness({ gateway: fakeGateway(), sessions: new FakeSessions("sso-token") });

  it("lists signed-in models only for the session vendor's groupless call, so VS Code applies their Reasoning Effort", async () => {
    const { provider } = signedIn();
    expect(await provider.modelsOf("session").provideLanguageModelChatInformation(prepare(undefined), token())).toEqual([
      expect.objectContaining({ id: "gpt-5.6", route: sessionRoute }),
    ]);
    expect(await provider.modelsOf("manual").provideLanguageModelChatInformation(prepare(undefined), token())).toEqual([]);
  });

  it("lists a hand-added gateway only for the vendor that takes a gateway address", async () => {
    const { provider } = signedIn();
    const added = prepare({ baseUrl: "https://mine.example.com", apiKey: "sk" });
    expect(await provider.modelsOf("manual").provideLanguageModelChatInformation(added, token())).toEqual([
      expect.objectContaining({ route: { kind: "manual", gateway: { baseUrl: "https://mine.example.com", apiKey: "sk" } } }),
    ]);
    expect(await provider.modelsOf("session").provideLanguageModelChatInformation(added, token())).toEqual([]);
  });

  it("registers the signed-in vendor without a gateway form, since VS Code drops the per-model settings of a groupless model whose vendor has one", () => {
    const vendors: { vendor: string; configuration?: unknown }[] = JSON.parse(readFileSync(join(__dirname, "..", "package.json"), "utf8")).contributes
      .languageModelChatProviders;
    expect(vendors.map((entry) => [entry.vendor, entry.configuration !== undefined])).toEqual([
      [VENDOR, true],
      [SESSION_VENDOR, false],
    ]);
  });

  it("lists nothing for a group that only holds per-model settings", async () => {
    const { provider } = signedIn();
    expect(await provider.modelsOf("manual").provideLanguageModelChatInformation(prepare({}), token())).toEqual([]);
    expect(await provider.modelsOf("session").provideLanguageModelChatInformation(prepare({}), token())).toEqual([]);
  });
});

describe("provideLanguageModelChatInformation for the default group", () => {
  it("lists nothing and calls nothing while signed out", async () => {
    const client = fakeGateway();
    expect(await harness({ gateway: client, sessions: new FakeSessions(undefined) }).provider.provideLanguageModelChatInformation(prepare(undefined), token())).toEqual([]);
    expect(client.listCalls).toEqual([]);
  });

  it("lists nothing when no gateway is set", async () => {
    const client = fakeGateway();
    const { provider } = harness({
      gateway: client,
      sessions: new FakeSessions("sso-token"),
      connection: () => ({ blocked: undefined, gatewayRoot: undefined, lockedGateway: undefined, organization: undefined }),
    });
    expect(await provider.provideLanguageModelChatInformation(prepare(undefined), token())).toEqual([]);
    expect(client.listCalls).toEqual([]);
  });

  it("lists the signed-in gateway's models with the session credential and keeps no token on the model", async () => {
    const client = fakeGateway();
    const models = await harness({ gateway: client, sessions: new FakeSessions("sso-token") }).provider.provideLanguageModelChatInformation(
      prepare(undefined),
      token(),
    );
    expect(client.listCalls).toEqual([{ baseUrl: SESSION_ROOT, apiKey: "sso-token" }]);
    expect(models).toEqual([expect.objectContaining({ id: "gpt-5.6", route: sessionRoute })]);
    expect(JSON.stringify(models)).not.toContain("sso-token");
  });

  it("renews an expired session once and lists again", async () => {
    const expired = JSON.stringify({ error: { message: "Session expired", type: "expired_key", param: null, code: "401" } });
    const listCalls: GatewayConfig[] = [];
    const client: GatewayClient = {
      async listModelGroups(config) {
        listCalls.push(config);
        return config.apiKey === "old" ? { kind: "http_error", status: 401, body: expired } : modelGroups;
      },
      listModelGroupsAsBefore: async () => modelGroups,
      streamChatCompletion: async () => emptyStream(),
    };
    const sessions = new FakeSessions("old", "new");
    const models = await harness({ gateway: client, sessions }).provider.provideLanguageModelChatInformation(prepare(undefined), token());
    expect(listCalls.map((config) => config.apiKey)).toEqual(["old", "new"]);
    expect(sessions.renewals).toEqual(["old"]);
    expect(models.map((listed) => listed.id)).toEqual(["gpt-5.6"]);
  });
});

describe("provideLanguageModelChatResponse", () => {
  it("streams text and tool calls with the picked reasoning effort and a required tool choice", async () => {
    const client = fakeGateway(modelGroups, () =>
      streamOf(
        (async function* () {
          yield chunk({ content: "Reading" });
          yield chunk({ tool_calls: [{ index: 0, id: "call_1", type: "function", function: { name: "read_file", arguments: '{"path":"a"}' } }] });
          yield chunk({}, "tool_calls");
        })(),
      ),
    );
    const parts: vscode.LanguageModelResponsePart[] = [];
    await harness({ gateway: client }).provider.provideLanguageModelChatResponse(
      model(),
      [userMessage([{ value: "read a" }])],
      responseOptions({ toolMode: 2, tools: [{ name: "read_file", description: "Read" }], modelConfiguration: { reasoningEffort: "high" } }),
      { report: (part) => parts.push(part) },
      token(),
    );
    expect(parts).toEqual([new LanguageModelTextPart("Reading"), new LanguageModelToolCallPart("call_1", "read_file", { path: "a" })]);
    expect(client.streamRequests).toEqual([
      {
        config: gateway,
        params: expect.objectContaining({ model: "gpt-5.6", reasoning_effort: "high", tool_choice: "required", tools: [expect.anything()] }),
      },
    ]);
  });

  it("resolves the session credential when the request is sent, not when the model was listed", async () => {
    const client = fakeGateway();
    const sessions = new FakeSessions("listed-token");
    const { provider } = harness({ gateway: client, sessions });
    const [listed] = await provider.provideLanguageModelChatInformation(prepare(undefined), token());
    sessions.rotate("refreshed-token");
    await collect(provider, listed).run;
    expect(client.streamRequests.map((request) => request.config)).toEqual([{ baseUrl: SESSION_ROOT, apiKey: "refreshed-token" }]);
  });

  it("renews an expired session and retries once before anything streamed", async () => {
    const client = fakeGateway(modelGroups, (config) =>
      config.apiKey === "old"
        ? gatewayError(401, "expired_key", "Authentication Error - Expired Key")
        : streamOf(
            (async function* () {
              yield chunk({ content: "ok" });
            })(),
          ),
    );
    const sessions = new FakeSessions("old", "new");
    const { provider, errors } = harness({ gateway: client, sessions });
    const { parts, run } = collect(provider, model({ route: sessionRoute }));
    await run;
    expect(client.streamRequests.map((request) => request.config.apiKey)).toEqual(["old", "new"]);
    expect(sessions.renewals).toEqual(["old"]);
    expect(parts).toEqual([new LanguageModelTextPart("ok")]);
    expect(errors).toEqual([]);
  });

  it("retries an expired session only once and then says the user was signed out", async () => {
    const client = fakeGateway(modelGroups, () => gatewayError(401, "expired_key", "Authentication Error - Expired Key"));
    const sessions = new FakeSessions("old", "still-rejected");
    const { provider, errors } = harness({ gateway: client, sessions });
    await expect(collect(provider, model({ route: sessionRoute })).run).rejects.toThrow(
      "You were signed out of LiteLLM: Authentication Error - Expired Key. Your chat is kept",
    );
    expect(client.streamRequests).toHaveLength(2);
    expect(errors).toEqual([expect.objectContaining({ action: { label: "Sign in again", command: Commands.signIn } })]);
  });

  it("does not retry an expired key on a manually configured group", async () => {
    const client = fakeGateway(modelGroups, () => gatewayError(401, "expired_key", "Authentication Error - Expired Key"));
    const sessions = new FakeSessions("sso", "renewed");
    await expect(collect(harness({ gateway: client, sessions }).provider).run).rejects.toThrow(/Expired Key/);
    expect(client.streamRequests).toHaveLength(1);
    expect(sessions.renewals).toEqual([]);
  });

  it("says the user is signed out when the session is gone at request time", async () => {
    const client = fakeGateway();
    const { provider, errors } = harness({ gateway: client, sessions: new FakeSessions(undefined) });
    await expect(collect(provider, model({ route: sessionRoute })).run).rejects.toThrow("You were signed out of LiteLLM. Your chat is kept");
    expect(client.streamRequests).toEqual([]);
    expect(errors.map((notice) => notice.action?.command)).toEqual([Commands.signIn]);
  });

  it("puts the plain-language budget message in the chat and offers the usage view", async () => {
    const client = fakeGateway(modelGroups, () =>
      gatewayError(422, "budget_exceeded", "Budget has been exceeded! Team=team-payments Current cost: 200.0, Max budget: 200.0"),
    );
    const { provider, errors, finished } = harness({ gateway: client, sessions: new FakeSessions("sso") });
    await expect(collect(provider, model({ route: sessionRoute })).run).rejects.toThrow(
      "You have used $200.00 of $200.00 on the Payments Platform team budget. Resets on February 1",
    );
    expect(errors).toEqual([expect.objectContaining({ action: { label: "View my usage", command: Commands.showBudget } })]);
    expect(finished).toEqual([{ model: "gpt-5.6", answered: false, cost: undefined, blockedBy: "team" }]);
  });

  it("names the personal budget an admin applied to team keys, without the team's reset date", async () => {
    const client = fakeGateway(modelGroups, () =>
      gatewayError(422, "budget_exceeded", "ExceededBudget: User=priya over budget. Spend=0.0866, Budget=0.001"),
    );
    const { provider, finished } = harness({
      gateway: client,
      sessions: new FakeSessions("sso"),
      account: () => ({ teamName: "Payments Platform", budgetResets: { team: "2027-01-01T00:00:00Z" }, noCopilotSeat: false }),
    });
    await expect(collect(provider, model({ route: sessionRoute })).run).rejects.toThrow(/^You have used \$0\.09 of \$0\.0010 on your personal budget$/);
    expect(finished.map((summary) => summary.blockedBy)).toEqual(["user"]);
  });

  it("names the gateway and stays on it when the gateway cannot be reached", async () => {
    const client = fakeGateway(modelGroups, () => new APIConnectionError({ cause: new Error("getaddrinfo ENOTFOUND litellm.example.com") }));
    const { provider, errors } = harness({ gateway: client, sessions: new FakeSessions("sso") });
    await expect(collect(provider, model({ route: sessionRoute })).run).rejects.toThrow(
      `Could not reach ${SESSION_ROOT}. Check your VPN. The request was not sent anywhere else`,
    );
    expect(client.streamRequests).toHaveLength(1);
    expect(errors.map((notice) => notice.action?.command)).toEqual([Commands.retryGateway]);
  });

  it("keeps the gateway's own message for failures it has no fix for", async () => {
    const client = fakeGateway(modelGroups, () => gatewayError(500, "internal_server_error", "upstream exploded"));
    const { provider, errors } = harness({ gateway: client, sessions: new FakeSessions("sso") });
    await expect(collect(provider, model({ route: sessionRoute })).run).rejects.toThrow(/upstream exploded/);
    expect(errors).toEqual([]);
  });

  it("warns when a fallback answered because the Copilot seat is not connected, and still streams the answer", async () => {
    const fallbackErrors = JSON.stringify([
      {
        message: "User 'u1' (the owner of this key) has not connected GitHub Copilot for 'copilot-seat'.",
        type: "authentication_error",
        code: "401",
      },
    ]);
    const client = fakeGateway(modelGroups, () =>
      streamOf(
        (async function* () {
          yield chunk({ content: "from bedrock" });
        })(),
        fallbackErrors,
      ),
    );
    const { provider, warnings } = harness({ gateway: client, sessions: new FakeSessions("sso") });
    const { parts, run } = collect(provider, model({ route: sessionRoute }));
    await run;
    expect(parts).toEqual([new LanguageModelTextPart("from bedrock")]);
    expect(warnings).toEqual([
      expect.objectContaining({ message: expect.stringContaining("fallback"), action: { label: "Connect Copilot seat", command: Commands.connectCopilotSeat } }),
    ]);
  });

  it("does not warn about fallbacks that hid an unrelated error", async () => {
    const fallbackErrors = JSON.stringify([{ message: "Rate limit reached", type: "rate_limit_error", code: "429" }]);
    const client = fakeGateway(modelGroups, () => streamOf((async function* () {})(), fallbackErrors));
    const { provider, warnings } = harness({ gateway: client, sessions: new FakeSessions("sso") });
    await collect(provider, model({ route: sessionRoute })).run;
    expect(warnings).toEqual([]);
  });

  it("reports the request's cost from the final usage chunk and the model's prices, without adding it to the answer", async () => {
    const client = fakeGateway(modelGroups, () =>
      streamOf(
        (async function* () {
          yield chunk({ content: "done" });
          yield chunk({}, "stop");
          yield usageChunk(48120, 2380);
        })(),
      ),
    );
    const { provider, finished } = harness({ gateway: client, sessions: new FakeSessions("sso") });
    const { parts, run } = collect(provider, model({ route: sessionRoute, prices: { inputCostPerToken: 3e-6, outputCostPerToken: 1.5e-5 } }));
    await run;
    expect(parts).toEqual([new LanguageModelTextPart("done")]);
    expect(finished).toHaveLength(1);
    expect(finished[0]).toMatchObject({ model: "gpt-5.6", answered: true });
    expect(finished[0]?.cost).toBeCloseTo(0.18006, 10);
  });

  it("refuses to send a manually configured group's request to a gateway the policy does not allow", async () => {
    const client = fakeGateway();
    const { provider } = harness({
      gateway: client,
      connection: () => ({ blocked: undefined, gatewayRoot: SESSION_ROOT, lockedGateway: SESSION_ROOT, organization: undefined }),
    });
    await expect(collect(provider, model({ route: { kind: "manual", gateway: { baseUrl: SESSION_ROOT, apiKey: "test-key-any" } } })).run).rejects.toThrow(
      `Your organization manages the LiteLLM connection and only allows the gateway at ${SESSION_ROOT}`,
    );
    expect(client.streamRequests).toEqual([]);
  });

  it("finishes quietly when the user cancels mid-stream and drops its cancellation listener", async () => {
    const cancellation = new CancellationTokenSource();
    const client = fakeGateway(modelGroups, (_config, signal) =>
      streamOf(
        (async function* () {
          yield chunk({ content: "partial" });
          await new Promise<void>((resolve) => signal.addEventListener("abort", () => resolve(), { once: true }));
          throw new Error("Request was aborted.");
        })(),
      ),
    );
    const { provider, errors } = harness({ gateway: client });
    const { parts, run } = collect(provider, model(), cancellation);
    await new Promise((resolve) => setTimeout(resolve, 0));
    cancellation.cancel();
    await expect(run).resolves.toBeUndefined();
    expect(parts).toEqual([new LanguageModelTextPart("partial")]);
    expect(cancellation.disposedListeners).toBe(1);
    expect(errors).toEqual([]);
  });

  it("surfaces a gateway failure as an error and still drops its cancellation listener", async () => {
    const cancellation = new CancellationTokenSource();
    const client = fakeGateway(modelGroups, () =>
      streamOf(
        (async function* () {
          throw new Error("502 Bad Gateway");
        })(),
      ),
    );
    const { run } = collect(harness({ gateway: client }).provider, model(), cancellation);
    await expect(run).rejects.toThrow("502 Bad Gateway");
    expect(cancellation.disposedListeners).toBe(1);
  });

  it("reports the text it got and then fails when the model hits its output limit", async () => {
    const client = fakeGateway(modelGroups, () =>
      streamOf(
        (async function* () {
          yield chunk({ content: "half an ans" });
          yield chunk({}, "length");
        })(),
      ),
    );
    const { parts, run } = collect(harness({ gateway: client }).provider);
    await expect(run).rejects.toThrow(TRUNCATED_MESSAGE);
    expect(parts).toEqual([new LanguageModelTextPart("half an ans")]);
  });

  it("fails on tool arguments that are not JSON", async () => {
    const client = fakeGateway(modelGroups, () =>
      streamOf(
        (async function* () {
          yield chunk({ tool_calls: [{ index: 0, id: "call_1", type: "function", function: { name: "grep", arguments: "{oops" } }] });
        })(),
      ),
    );
    const { run } = collect(harness({ gateway: client }).provider);
    await expect(run).rejects.toThrow("invalid JSON arguments for tool grep");
  });
});

describe("provideTokenCount", () => {
  const { provider } = harness();

  it("estimates plain text at four characters per token", async () => {
    expect(await provider.provideTokenCount(model(), "abcdefgh")).toBe(2);
  });

  it("counts tool results and tool calls, not only text parts", async () => {
    const textOnly = await provider.provideTokenCount(model(), userMessage([{ value: "ok" }]));
    const withToolResult = await provider.provideTokenCount(
      model(),
      userMessage([{ callId: "call_1", content: [{ value: "x".repeat(400) }] }, { value: "ok" }]),
    );
    expect(withToolResult).toBeGreaterThan(textOnly + 100);
  });

  it("charges a flat estimate per image instead of counting its bytes", async () => {
    const withImage = await provider.provideTokenCount(model(), userMessage([{ value: "see" }, { mimeType: "image/png", data: new Uint8Array(50000) }]));
    const withoutImage = await provider.provideTokenCount(model(), userMessage([{ value: "see" }]));
    expect(withImage - withoutImage).toBeGreaterThanOrEqual(ESTIMATED_TOKENS_PER_IMAGE);
    expect(withImage - withoutImage).toBeLessThan(ESTIMATED_TOKENS_PER_IMAGE + 20);
  });
});

const copilotModel = (overrides: Partial<LiteLLMModel> = {}): LiteLLMModel =>
  model({ id: "copilot-gpt-5", route: sessionRoute, providers: ["github_copilot"], prices: { inputCostPerToken: 0, outputCostPerToken: 0 }, ...overrides });

const answering = (servedBy: string, attemptedFallbacks: number, fallbackErrors?: string): StreamBehavior => () =>
  streamOf(
    (async function* () {
      yield { ...chunk({ content: "answer" }), model: servedBy };
      yield { ...chunk({}, "stop"), model: servedBy };
      yield usageChunk(48120, 2380);
    })(),
    fallbackErrors,
    attemptedFallbacks,
  );

describe("fallback errors on the extension's own session", () => {
  it("asks the gateway for fallback errors on the signed-in session only, leaving manual groups' requests as they were", async () => {
    const client = fakeGateway();
    const { provider } = harness({ gateway: client, sessions: new FakeSessions("sso") });
    await collect(provider, model({ route: sessionRoute })).run;
    await collect(provider, model()).run;
    const [sessionRequest, manualRequest] = client.streamRequests;
    expect(sessionRequest?.params).toMatchObject({ include_fallback_errors: true });
    expect(manualRequest?.params).not.toHaveProperty("include_fallback_errors");
    expect(Object.keys(manualRequest?.params ?? {}).sort()).toEqual(["messages", "model", "stream", "stream_options"]);
  });

  it("leaves the flag off a signed-in virtual key, whose gateway may predate it and pass it to the provider", async () => {
    const client = fakeGateway();
    const { provider } = harness({ gateway: client, sessions: new FakeSessions("test-key-virtual", undefined, "key") });
    await collect(provider, model({ route: sessionRoute })).run;
    expect(client.streamRequests[0]?.params).not.toHaveProperty("include_fallback_errors");
  });

  it("warns from the gateway's fallback metadata chunk when it names a Copilot error", async () => {
    const metadata = {
      id: "litellm-fallback-metadata",
      object: "chat.completion.chunk",
      created: 0,
      model: "claude-sonnet-4-5",
      choices: [],
      litellm_fallback: { fallback_model: "claude-sonnet-4-5", errors: [{ message: "User 'u' has not connected GitHub Copilot for 'copilot-seat'." }] },
    } as ChatCompletionChunk;
    const client = fakeGateway(modelGroups, () =>
      streamOf(
        (async function* () {
          yield chunk({ content: "answer" });
          yield metadata;
        })(),
        undefined,
        1,
      ),
    );
    const copilot = fakeCopilot([seat(true)]);
    const { provider, warnings } = harness({ gateway: client, sessions: new FakeSessions("sso"), copilotApi: copilot.api });
    await collect(provider, copilotModel()).run;
    expect(warnings.map((notice) => notice.action?.command)).toEqual([Commands.connectCopilotSeat]);
  });

  it("checks the user's Copilot connection when a fallback answered a Copilot seat model without saying why", async () => {
    const copilot = fakeCopilot([seat(false)]);
    const { provider, warnings } = harness({
      gateway: fakeGateway(modelGroups, answering("claude-sonnet-4-5", 1)),
      sessions: new FakeSessions("sso"),
      copilotApi: copilot.api,
    });
    await collect(provider, copilotModel()).run;
    expect(copilot.listedFor).toEqual([SESSION_ROOT]);
    expect(warnings).toEqual([
      expect.objectContaining({ message: expect.stringContaining("fallback"), action: { label: "Connect Copilot seat", command: Commands.connectCopilotSeat } }),
    ]);
  });

  it("stays quiet when the seat is connected, nothing fell back, or the model does not run on a Copilot seat", async () => {
    const connected = fakeCopilot([seat(true)]);
    const quiet = harness({ gateway: fakeGateway(modelGroups, answering("claude-sonnet-4-5", 1)), sessions: new FakeSessions("sso"), copilotApi: connected.api });
    await collect(quiet.provider, copilotModel()).run;
    expect(quiet.warnings).toEqual([]);

    const unconnected = fakeCopilot([seat(false)]);
    const noFallback = harness({ gateway: fakeGateway(modelGroups, answering("copilot-gpt-5", 0)), sessions: new FakeSessions("sso"), copilotApi: unconnected.api });
    await collect(noFallback.provider, copilotModel()).run;
    const notCopilot = harness({ gateway: fakeGateway(modelGroups, answering("claude-sonnet-4-5", 1)), sessions: new FakeSessions("sso"), copilotApi: unconnected.api });
    await collect(notCopilot.provider, copilotModel({ providers: ["openai"] })).run;
    expect(unconnected.listedFor).toEqual([]);
    expect([...noFallback.warnings, ...notCopilot.warnings]).toEqual([]);
  });

  it("trusts a fallback header that names a rate limit over the connection check, so a connected seat is not blamed", async () => {
    const header = JSON.stringify([
      { message: "litellm.RateLimitError: Github_copilotException - 429 Too Many Requests", type: "rate_limit_error", code: "429" },
    ]);
    const copilot = fakeCopilot([seat(true), { ...seat(false), credentialName: "second-copilot-seat" }]);
    const { provider, warnings } = harness({
      gateway: fakeGateway(modelGroups, answering("claude-sonnet-4-5", 1, header)),
      sessions: new FakeSessions("sso"),
      copilotApi: copilot.api,
    });
    await collect(provider, copilotModel()).run;
    expect(warnings).toEqual([
      { message: "This answer came from a fallback model, not copilot-gpt-5: litellm.RateLimitError: Github_copilotException - 429 Too Many Requests", action: undefined },
    ]);
    expect(copilot.listedFor).toEqual([]);
  });

  it("trusts fallback errors in the stream the same way when the header carried none", async () => {
    const metadata = {
      id: "litellm-fallback-metadata",
      object: "chat.completion.chunk",
      created: 0,
      model: "claude-sonnet-4-5",
      choices: [],
      litellm_fallback: { fallback_model: "claude-sonnet-4-5", errors: [{ message: "litellm.RateLimitError: 429 Too Many Requests" }] },
    } as ChatCompletionChunk;
    const client = fakeGateway(modelGroups, () =>
      streamOf(
        (async function* () {
          yield chunk({ content: "answer" });
          yield metadata;
        })(),
        undefined,
        1,
      ),
    );
    const copilot = fakeCopilot([seat(true), { ...seat(false), credentialName: "second-copilot-seat" }]);
    const { provider, warnings } = harness({ gateway: client, sessions: new FakeSessions("sso"), copilotApi: copilot.api });
    await collect(provider, copilotModel()).run;
    expect(warnings).toEqual([{ message: "This answer came from a fallback model, not copilot-gpt-5: litellm.RateLimitError: 429 Too Many Requests", action: undefined }]);
  });

  it("warns once when the header already named the Copilot error", async () => {
    const header = JSON.stringify([{ message: "User 'u' has not connected GitHub Copilot for 'copilot-seat'.", type: "authentication_error", code: "401" }]);
    const copilot = fakeCopilot([seat(false)]);
    const { provider, warnings } = harness({
      gateway: fakeGateway(modelGroups, answering("claude-sonnet-4-5", 1, header)),
      sessions: new FakeSessions("sso"),
      copilotApi: copilot.api,
    });
    await collect(provider, copilotModel()).run;
    expect(warnings).toHaveLength(1);
    expect(copilot.listedFor).toEqual([]);
  });
});

describe("a session the gateway no longer accepts", () => {
  it("clears a revoked virtual key on the first 401 and says why the gateway rejected it", async () => {
    const client = fakeGateway(BLOCKED_LISTING, () => gatewayError(401, "auth_error", "Authentication Error, Key is blocked."));
    const sessions = new FakeSessions("test-key-revoked", "never-used", "key");
    const { provider, errors } = harness({ gateway: client, sessions });
    await expect(collect(provider, model({ route: sessionRoute })).run).rejects.toThrow(
      "Your LiteLLM key was rejected: Authentication Error, Key is blocked.",
    );
    expect(sessions.renewals).toEqual([]);
    expect(sessions.ended).toEqual(["test-key-revoked"]);
    expect(errors).toEqual([
      { message: "Your LiteLLM key was rejected: Authentication Error, Key is blocked.", action: { label: "Sign in again", command: Commands.signIn } },
    ]);
    expect(client.streamRequests).toHaveLength(1);
  });

  it("signs a deleted SSO user out with the gateway's reason once the credential check is rejected too, without renewing", async () => {
    const deleted = "Authentication Error, user 'u-1' no longer exists.";
    const client = fakeGateway(
      { kind: "http_error", status: 401, body: JSON.stringify({ error: { message: deleted, type: "auth_error", param: null, code: "401" } }) },
      () => gatewayError(401, "auth_error", deleted),
    );
    const sessions = new FakeSessions("access-deleted");
    const { provider, errors } = harness({ gateway: client, sessions });
    const shown = "You were signed out of LiteLLM: Authentication Error, user 'u-1' no longer exists. Your chat is kept";
    await expect(collect(provider, model({ route: sessionRoute })).run).rejects.toThrow(shown);
    expect(sessions.renewals).toEqual([]);
    expect(sessions.ended).toEqual(["access-deleted"]);
    expect(errors).toEqual([{ message: shown, action: { label: "Sign in again", command: Commands.signIn } }]);
    expect(client.streamRequests).toHaveLength(1);
  });

  it("renews an expired SSO session and keeps it when the retried call goes through", async () => {
    const client = fakeGateway(modelGroups, (config) =>
      config.apiKey === "old"
        ? gatewayError(401, "expired_key", "Authentication Error - Expired Key")
        : streamOf(
            (async function* () {
              yield chunk({ content: "still signed in" });
            })(),
          ),
    );
    const sessions = new FakeSessions("old", "renewed");
    const { provider, errors } = harness({ gateway: client, sessions });
    const { parts, run } = collect(provider, model({ route: sessionRoute }));
    await run;
    expect(parts).toEqual([new LanguageModelTextPart("still signed in")]);
    expect(client.streamRequests.map((request) => request.config.apiKey)).toEqual(["old", "renewed"]);
    expect(sessions.ended).toEqual([]);
    expect(errors).toEqual([]);
  });

  it("renews an expired SSO session on model listing and lists with the renewed token", async () => {
    const body = JSON.stringify({ error: { message: "Authentication Error - Expired Key", type: "expired_key", param: null, code: "401" } });
    const listCalls: string[] = [];
    const client: GatewayClient = {
      async listModelGroups(config) {
        listCalls.push(config.apiKey);
        return config.apiKey === "old" ? { kind: "http_error", status: 401, body } : modelGroups;
      },
      listModelGroupsAsBefore: async () => modelGroups,
      streamChatCompletion: async () => emptyStream(),
    };
    const sessions = new FakeSessions("old", "renewed");
    const models = await harness({ gateway: client, sessions }).provider.provideLanguageModelChatInformation(prepare(undefined), token());
    expect(listCalls).toEqual(["old", "renewed"]);
    expect(models.map((listed) => listed.id)).toEqual(["gpt-5.6"]);
    expect(sessions.ended).toEqual([]);
  });

  it("clears the session only after the one renewal of an expired SSO token also fails", async () => {
    const client = fakeGateway(modelGroups, () => gatewayError(401, "expired_key", "Authentication Error - Expired Key"));
    const sessions = new FakeSessions("old", "renewed-but-rejected");
    await expect(collect(harness({ gateway: client, sessions }).provider, model({ route: sessionRoute })).run).rejects.toThrow(/signed out/);
    expect(sessions.renewals).toEqual(["old"]);
    expect(sessions.ended).toEqual(["renewed-but-rejected"]);
  });

  it("does not clear the session for a Copilot seat error", async () => {
    const client = fakeGateway(modelGroups, () =>
      gatewayError(401, "authentication_error", "User 'u' (the owner of this key) has not connected GitHub Copilot for 'copilot-seat'."),
    );
    const sessions = new FakeSessions("sso");
    await expect(collect(harness({ gateway: client, sessions }).provider, copilotModel()).run).rejects.toThrow(/GitHub Copilot seat that is not connected/);
    expect(sessions.ended).toEqual([]);
  });

  it("keeps a manually configured group's raw 401 and its stored key", async () => {
    const client = fakeGateway(modelGroups, () => gatewayError(401, "auth_error", "Authentication Error, Key is blocked."));
    const sessions = new FakeSessions("sso");
    const { provider, errors } = harness({ gateway: client, sessions });
    await expect(collect(provider).run).rejects.toThrow(/Key is blocked/);
    expect(sessions.ended).toEqual([]);
    expect(errors).toEqual([]);
  });

  it("lists the newer sign-in's models without a sign-out notice when the gateway rejected the token it replaced", async () => {
    const sessions = new FakeSessions("access-old");
    const client: FakeGateway = {
      ...fakeGateway(),
      async listModelGroups(config) {
        if (config.apiKey !== "access-old") {
          return modelGroups;
        }
        sessions.rotate("access-new");
        return BLOCKED_LISTING;
      },
    };
    const { provider, errors } = harness({ gateway: client, sessions });
    expect((await provider.provideLanguageModelChatInformation(prepare(undefined), token())).map((listed) => listed.id)).toEqual(["gpt-5.6"]);
    expect(sessions.ended).toEqual(["access-old"]);
    expect(errors).toEqual([]);
  });

  it("hands the gateway's error to VS Code's retry without a sign-out notice when a newer sign-in replaced the rejected token", async () => {
    const sessions = new FakeSessions("access-old");
    const base = fakeGateway(BLOCKED_LISTING, (config) => {
      if (config.apiKey !== "access-old") {
        return emptyStream();
      }
      sessions.rotate("access-new");
      return gatewayError(401, "auth_error", "Authentication Error, Key is blocked.");
    });
    const { provider, errors } = harness({ gateway: base, sessions });
    await expect(collect(provider, model({ route: sessionRoute })).run).rejects.toThrow(/Key is blocked/);
    expect(sessions.ended).toEqual(["access-old"]);
    expect(errors).toEqual([]);
    await collect(provider, model({ route: sessionRoute })).run;
    expect(base.streamRequests.map((request) => request.config.apiKey)).toEqual(["access-old", "access-new"]);
  });

  it("clears the session and lists nothing when model listing is rejected, instead of leaving an error behind", async () => {
    const body = JSON.stringify({ error: { message: "Authentication Error, Key is blocked.", type: "auth_error", param: null, code: "401" } });
    const sessions = new FakeSessions("test-key-blocked", undefined, "key");
    const { provider, errors } = harness({ gateway: fakeGateway({ kind: "http_error", status: 401, body }), sessions });
    expect(await provider.provideLanguageModelChatInformation(prepare(undefined), token())).toEqual([]);
    expect(sessions.ended).toEqual(["test-key-blocked"]);
    expect(errors.map((notice) => notice.message)).toEqual(["Your LiteLLM key was rejected: Authentication Error, Key is blocked."]);
  });
});

describe("model list refresh on sign-in changes", () => {
  it("tells VS Code to list the models again whenever the sign-in or settings change, until disposed", () => {
    const { provider, inputs } = harness();
    const fired: number[] = [];
    provider.onDidChangeLanguageModelChatInformation(() => fired.push(1));
    inputs.fire("signed_in");
    inputs.fire("signed_out");
    inputs.fire("settings");
    expect(fired).toHaveLength(3);
    provider.dispose();
    inputs.fire("signed_in");
    expect(fired).toHaveLength(3);
  });

  it("keeps the model list when the gateway ended the session, so the chat keeps its model", () => {
    const { provider, inputs } = harness();
    const fired: number[] = [];
    provider.onDidChangeLanguageModelChatInformation(() => fired.push(1));
    inputs.fire("session_ended");
    expect(fired).toEqual([]);
  });

  it("lists the new session's models right after a sign-in that follows a failed listing", async () => {
    const expired = JSON.stringify({ error: { message: "Session expired", type: "expired_key", param: null, code: "401" } });
    const client: GatewayClient = {
      async listModelGroups(config) {
        return config.apiKey === "fresh" ? modelGroups : { kind: "http_error", status: 500, body: expired };
      },
      listModelGroupsAsBefore: async () => modelGroups,
      streamChatCompletion: async () => emptyStream(),
    };
    const sessions = new FakeSessions("stale");
    const { provider } = harness({ gateway: client, sessions });
    await expect(provider.provideLanguageModelChatInformation(prepare(undefined), token())).rejects.toThrow(/answered 500/);
    sessions.rotate("fresh");
    expect((await provider.provideLanguageModelChatInformation(prepare(undefined), token())).map((listed) => listed.id)).toEqual(["gpt-5.6"]);
  });
});

describe("the last request's cost after a fallback", () => {
  it("uses the prices of the model group that answered and names it", async () => {
    const groupPrices = {
      "copilot-gpt-5": { inputCostPerToken: 0, outputCostPerToken: 0 },
      "claude-sonnet-4-5": { inputCostPerToken: 3e-6, outputCostPerToken: 1.5e-5 },
    };
    const { provider, finished } = harness({ gateway: fakeGateway(modelGroups, answering("claude-sonnet-4-5", 1)), sessions: new FakeSessions("sso") });
    await collect(provider, copilotModel({ groupPrices })).run;
    expect(finished).toHaveLength(1);
    expect(finished[0]).toMatchObject({ model: "copilot-gpt-5", answeredBy: "claude-sonnet-4-5", answered: true });
    expect(finished[0]?.cost).toBeCloseTo(0.18006, 10);
  });

  it("says the cost is unknown when the model that answered has no known prices", async () => {
    const { provider, finished } = harness({ gateway: fakeGateway(modelGroups, answering("bedrock/claude", 1)), sessions: new FakeSessions("sso") });
    await collect(provider, copilotModel()).run;
    expect(finished).toEqual([{ model: "copilot-gpt-5", answeredBy: "bedrock/claude", answered: true, cost: undefined }]);
  });
});

class MemorySecrets implements SecretStore {
  private values: ReadonlyMap<string, string> = new Map();

  async get(key: string): Promise<string | undefined> {
    return this.values.get(key);
  }

  async store(key: string, value: string): Promise<void> {
    this.values = new Map([...this.values, [key, value]]);
  }

  async delete(key: string): Promise<void> {
    this.values = new Map([...this.values].filter(([stored]) => stored !== key));
  }
}

describe("a mid-chat rejection with the real session store", () => {
  it("signs out without emptying the model list, fails later requests plainly, and lists again on the next sign-in", async () => {
    const inputs = new FakeInputs();
    const sessions = new SessionManager({
      secrets: new MemorySecrets(),
      tokens: { refresh: async () => ({ kind: "invalid_grant" }), revoke: async () => undefined },
      now: () => 0,
      sleep: async () => undefined,
      log: { info: () => undefined, warn: () => undefined, error: () => undefined },
      onDidChange: (change) => inputs.fire(change),
      signInRefusal: () => undefined,
    });
    await sessions.save(SESSION_ROOT, { kind: "key", apiKey: "test-key-blocked" });
    const listing = fakeGateway(modelGroups, (config) =>
      config.apiKey === "test-key-blocked" ? gatewayError(401, "auth_error", "Authentication Error, Key is blocked.") : emptyStream(),
    );
    const client: FakeGateway = {
      ...listing,
      listModelGroups: async (config, signal) => (config.apiKey === "test-key-blocked" ? BLOCKED_LISTING : listing.listModelGroups(config, signal)),
    };
    const errors: FailureNotice[] = [];
    const provider = new LiteLLMChatProvider({
      gateway: client,
      sessions,
      connection: () => ({ blocked: undefined, gatewayRoot: SESSION_ROOT, lockedGateway: undefined, organization: undefined }),
      notifier: { error: (notice) => errors.push(notice), warning: () => undefined },
      account: () => ({ teamName: undefined, budgetResets: {}, noCopilotSeat: false }),
      onRequestFinished: () => undefined,
      copilotApi: fakeCopilot([]).api,
      onDidChangeInputs: inputs.subscribe,
      ready: async () => undefined,
    });
    const fired: number[] = [];
    provider.onDidChangeLanguageModelChatInformation(() => fired.push(1));
    const target = model({ route: sessionRoute });

    await expect(collect(provider, target).run).rejects.toThrow("Your LiteLLM key was rejected: Authentication Error, Key is blocked.");
    expect(await sessions.session(SESSION_ROOT)).toBeUndefined();
    expect(fired).toEqual([]);

    await expect(collect(provider, target).run).rejects.toThrow("Your LiteLLM key was rejected: Authentication Error, Key is blocked.");
    expect(client.streamRequests).toHaveLength(1);
    expect(errors.map((notice) => notice.message)).toEqual(["Your LiteLLM key was rejected: Authentication Error, Key is blocked."]);

    await sessions.save(SESSION_ROOT, { kind: "key", apiKey: "test-key-new" });
    expect(fired).toHaveLength(1);
    await collect(provider, target).run;
    expect(client.streamRequests.map((request) => request.config.apiKey)).toEqual(["test-key-blocked", "test-key-new"]);
  });
});

describe("a session model after the gateway setting or policy changed", () => {
  it("refuses to send to the gateway the model was listed from once LiteLLM points elsewhere", async () => {
    const client = fakeGateway();
    const sessions = new FakeSessions("sso");
    const { provider } = harness({
      gateway: client,
      sessions,
      connection: () => ({ blocked: undefined, gatewayRoot: "https://new.example.com", lockedGateway: undefined, organization: undefined }),
    });
    await expect(collect(provider, model({ route: sessionRoute })).run).rejects.toThrow(
      `This model comes from ${SESSION_ROOT}, but LiteLLM is now set to https://new.example.com. Pick a model again`,
    );
    expect(client.streamRequests).toEqual([]);
    expect(sessions.credentialCalls).toBe(0);
  });

  it("gives the lock's refusal when a new policy locks LiteLLM to another gateway", async () => {
    const client = fakeGateway();
    const { provider } = harness({
      gateway: client,
      sessions: new FakeSessions("sso"),
      connection: () => ({ blocked: undefined, gatewayRoot: "https://locked.example.com", lockedGateway: "https://locked.example.com", organization: "Platform Engineering" }),
    });
    await expect(collect(provider, model({ route: sessionRoute })).run).rejects.toThrow(
      "Platform Engineering only allows the LiteLLM gateway at https://locked.example.com",
    );
    expect(client.streamRequests).toEqual([]);
  });

  it("still sends when the current gateway is the same one spelled differently", async () => {
    const client = fakeGateway();
    const { provider } = harness({
      gateway: client,
      sessions: new FakeSessions("sso"),
      connection: () => ({ blocked: undefined, gatewayRoot: `${SESSION_ROOT}/v1/`, lockedGateway: `${SESSION_ROOT}/`, organization: undefined }),
    });
    await collect(provider, model({ route: sessionRoute })).run;
    expect(client.streamRequests).toHaveLength(1);
  });
});

describe("a manually added provider group behaves as it did in 0.1.0", () => {
  const manualCases: readonly (readonly [string, Error])[] = [
    ["a Copilot seat error", gatewayError(401, "authentication_error", "User 'u' (the owner of this key) has not connected GitHub Copilot for 'copilot-seat'.")],
    ["a budget error", gatewayError(429, "budget_exceeded", "Budget has been exceeded! Current cost: 200.0, Max budget: 200.0")],
    ["a model access error", gatewayError(403, "team_model_access_denied", "team not allowed to access model")],
    ["an unreachable gateway", new APIConnectionError({ cause: new Error("getaddrinfo ENOTFOUND litellm.example.com") })],
  ];

  it.each(manualCases)("passes %s through as the gateway's own error with no notice", async (_name, error) => {
    const { provider, errors, warnings, finished } = harness({ gateway: fakeGateway(modelGroups, () => error), sessions: new FakeSessions("sso") });
    await expect(collect(provider).run).rejects.toBe(error);
    expect([...errors, ...warnings]).toEqual([]);
    expect(finished).toEqual([]);
  });

  it("shows no fallback warning and sends no Copilot connection check after a fallback", async () => {
    const header = JSON.stringify([{ message: "User 'u' has not connected GitHub Copilot for 'copilot-seat'.", type: "authentication_error", code: "401" }]);
    const copilot = fakeCopilot([seat(false)]);
    const { provider, warnings, finished } = harness({
      gateway: fakeGateway(modelGroups, answering("claude-sonnet-4-5", 1, header)),
      sessions: new FakeSessions("sso"),
      copilotApi: copilot.api,
    });
    const { parts, run } = collect(provider, model({ providers: ["github_copilot"] }));
    await run;
    expect(parts).toEqual([new LanguageModelTextPart("answer")]);
    expect(warnings).toEqual([]);
    expect(copilot.listedFor).toEqual([]);
    expect(finished).toEqual([]);
  });
});

describe("a provider key failing on the gateway", () => {
  const anthropicError = (): APIError =>
    gatewayError(
      401,
      "authentication_error",
      'litellm.AuthenticationError: AnthropicException - {"type":"error","error":{"type":"authentication_error","message":"invalid x-api-key"}}',
    );

  it.each(["sso", "key"] as const)("keeps the %s session, does not renew, and shows the gateway's message", async (mode) => {
    const client = fakeGateway(modelGroups, () => anthropicError());
    const sessions = new FakeSessions("token", "renewed", mode);
    const { provider, errors } = harness({ gateway: client, sessions });
    await expect(collect(provider, model({ route: sessionRoute })).run).rejects.toThrow(/invalid x-api-key/);
    expect(client.streamRequests).toHaveLength(1);
    expect(sessions.renewals).toEqual([]);
    expect(sessions.ended).toEqual([]);
    expect(errors).toEqual([]);
  });
});

class OutageSessions extends FakeSessions {
  override async renewAfterRejection(root: string, rejected: string): Promise<CredentialLookup> {
    await super.renewAfterRejection(root, rejected);
    return { kind: "renewal_unavailable", reason: "token refresh failed with 503: upstream down" };
  }
}

describe("a token endpoint outage", () => {
  it("keeps the session, does not retry, and offers Try again for the renewal", async () => {
    const client = fakeGateway(modelGroups, () => gatewayError(401, "expired_key", "Authentication Error - Expired Key"));
    const sessions = new OutageSessions("old", "unused");
    const { provider, errors } = harness({ gateway: client, sessions });
    await expect(collect(provider, model({ route: sessionRoute })).run).rejects.toThrow(
      `Could not renew your LiteLLM sign-in with ${SESSION_ROOT} right now. You are still signed in, so check your VPN and try again`,
    );
    expect(client.streamRequests).toHaveLength(1);
    expect(sessions.ended).toEqual([]);
    expect(errors.map((notice) => notice.action)).toEqual([{ label: "Try again", command: Commands.retryGateway, args: [SESSION_ROOT] }]);
  });
});

describe("a managed policy that cannot be read", () => {
  const blocked = "Your organization's LiteLLM policy at /etc/litellm/vscode-policy.json could not be read (EACCES: permission denied). Ask your admin to fix it";
  const blockedConnection = (): ConnectionSettings => ({
    blocked,
    gatewayRoot: "https://mine.example.com",
    lockedGateway: undefined,
    organization: undefined,
  });

  it("lists nothing from any group and sends no request, saying why", async () => {
    const client = fakeGateway();
    const { provider } = harness({ gateway: client, sessions: new FakeSessions("sso"), connection: blockedConnection });
    await expect(provider.provideLanguageModelChatInformation(prepare(undefined), token())).rejects.toThrow(blocked);
    await expect(provider.provideLanguageModelChatInformation(prepare({ baseUrl: "https://mine.example.com", apiKey: "sk" }), token())).rejects.toThrow(blocked);
    await expect(collect(provider, model({ route: sessionRoute })).run).rejects.toThrow(blocked);
    await expect(collect(provider).run).rejects.toThrow(blocked);
    expect(client.listCalls).toEqual([]);
    expect(client.streamRequests).toEqual([]);
  });

  it("still lists and chats on a hand-added group when antivirus stopped the Windows policy read before it answered", async () => {
    const stopped = loadPolicy(parsePowerShellPolicy({ kind: "exited", exitCode: 1, stdout: "", stderr: "Operation did not complete successfully because the file contains a virus" }));
    const settings = effectiveSettings(stopped, { gatewayUrl: undefined, signIn: undefined, connectCopilotSeat: undefined }, "HKLM");
    const client = fakeGateway();
    const { provider } = harness({ gateway: client, connection: () => settings });
    const listed = await provider.provideLanguageModelChatInformation(prepare({ baseUrl: gateway.baseUrl, apiKey: gateway.apiKey }), token());
    expect(listed.map((entry) => entry.id)).toEqual(["gpt-5.6"]);
    await collect(provider).run;
    expect(client.streamRequests).toHaveLength(1);
  });
});

describe("listing a hand-added group as 0.1.0 did", () => {
  it("uses the untimed listing and passes its network error through unchanged", async () => {
    const networkError = new TypeError("fetch failed");
    const sessionLists: GatewayConfig[] = [];
    const client: GatewayClient = {
      async listModelGroups(config) {
        sessionLists.push(config);
        return modelGroups;
      },
      listModelGroupsAsBefore: () => Promise.reject(networkError),
      streamChatCompletion: async () => emptyStream(),
    };
    await expect(
      harness({ gateway: client }).provider.provideLanguageModelChatInformation(prepare({ baseUrl: "http://127.0.0.1:4000", apiKey: "sk" }), token()),
    ).rejects.toBe(networkError);
    expect(sessionLists).toEqual([]);
  });
});

describe("a 401 envelope without a gateway auth type from an older gateway", () => {
  it.each(["sso", "key"] as const)("keeps the %s session and shows the upstream message raw", async (mode) => {
    const client = fakeGateway(modelGroups, () =>
      APIError.generate(
        401,
        { error: { message: "litellm.AuthenticationError: OpenAIException - Incorrect API key provided", type: null, param: "None", code: "401" } },
        undefined,
        new Headers(),
      ),
    );
    const sessions = new FakeSessions("token", "renewed", mode);
    const { provider, errors } = harness({ gateway: client, sessions });
    await expect(collect(provider, model({ route: sessionRoute })).run).rejects.toThrow(/Incorrect API key provided/);
    expect(sessions.renewals).toEqual([]);
    expect(sessions.ended).toEqual([]);
    expect(errors).toEqual([]);
  });
});

describe("waiting for the first policy read", () => {
  it("lists and sends nothing until the policy is read, then applies it", async () => {
    const release = { resolve: (): void => undefined };
    const firstRead = new Promise<void>((resolve) => {
      release.resolve = resolve;
    });
    const policy = { lockedGateway: undefined as string | undefined };
    const client = fakeGateway();
    const { provider } = harness({
      gateway: client,
      sessions: new FakeSessions("sso"),
      ready: () => firstRead,
      connection: () => ({ blocked: undefined, gatewayRoot: SESSION_ROOT, lockedGateway: policy.lockedGateway, organization: undefined }),
    });
    const listing = provider.provideLanguageModelChatInformation(prepare({ baseUrl: "https://mine.example.com", apiKey: "sk" }), token());
    const request = collect(provider, model({ route: { kind: "manual", gateway: { baseUrl: "https://mine.example.com", apiKey: "sk" } } })).run;
    await new Promise((resolve) => setTimeout(resolve, 10));
    expect(client.listCalls).toEqual([]);
    expect(client.streamRequests).toEqual([]);
    policy.lockedGateway = SESSION_ROOT;
    release.resolve();
    await expect(listing).rejects.toThrow("manages the LiteLLM connection");
    await expect(request).rejects.toThrow("manages the LiteLLM connection");
    expect(client.listCalls).toEqual([]);
    expect(client.streamRequests).toEqual([]);
  });
});

describe("one notice per rejected key", () => {
  const blockedBody = JSON.stringify({ error: { message: "Authentication Error, Key is blocked.", type: "auth_error", param: null, code: "401" } });
  const keyRejected = "Your LiteLLM key was rejected: Authentication Error, Key is blocked.";

  it("toasts once when VS Code lists the models first and the chat request follows, and the chat line names the key", async () => {
    const client: GatewayClient = {
      listModelGroups: async () => ({ kind: "http_error", status: 401, body: blockedBody }),
      listModelGroupsAsBefore: async () => modelGroups,
      streamChatCompletion: async () => {
        throw gatewayError(401, "auth_error", "Authentication Error, Key is blocked.");
      },
    };
    const sessions = new FakeSessions("test-key-blocked", undefined, "key");
    const { provider, errors } = harness({ gateway: client, sessions });
    expect(await provider.provideLanguageModelChatInformation(prepare(undefined), token())).toEqual([]);
    await expect(collect(provider, model({ route: sessionRoute })).run).rejects.toThrow(keyRejected);
    expect(errors.map((notice) => notice.message)).toEqual([keyRejected]);
  });

  it("toasts once when the chat request is rejected first and VS Code lists the models after", async () => {
    const client: GatewayClient = {
      listModelGroups: async () => ({ kind: "http_error", status: 401, body: blockedBody }),
      listModelGroupsAsBefore: async () => modelGroups,
      streamChatCompletion: async () => {
        throw gatewayError(401, "auth_error", "Authentication Error, Key is blocked.");
      },
    };
    const sessions = new FakeSessions("test-key-blocked", undefined, "key");
    const { provider, errors } = harness({ gateway: client, sessions });
    await expect(collect(provider, model({ route: sessionRoute })).run).rejects.toThrow(keyRejected);
    expect(await provider.provideLanguageModelChatInformation(prepare(undefined), token())).toEqual([]);
    expect(errors.map((notice) => notice.message)).toEqual([keyRejected]);
  });

  it("toasts again for a key pasted after a new sign-in", async () => {
    const client: GatewayClient = {
      listModelGroups: async () => ({ kind: "http_error", status: 401, body: blockedBody }),
      listModelGroupsAsBefore: async () => modelGroups,
      streamChatCompletion: async () => {
        throw gatewayError(401, "auth_error", "Authentication Error, Key is blocked.");
      },
    };
    const sessions = new FakeSessions("test-key-blocked", undefined, "key");
    const { provider, errors, inputs } = harness({ gateway: client, sessions });
    await expect(collect(provider, model({ route: sessionRoute })).run).rejects.toThrow(keyRejected);
    sessions.rotate("test-key-also-blocked");
    inputs.fire("signed_in");
    await expect(collect(provider, model({ route: sessionRoute })).run).rejects.toThrow(keyRejected);
    expect(errors).toHaveLength(2);
  });
});

describe("a policy that breaks after this window listed models", () => {
  const blocked = "Your organization's LiteLLM policy at /etc/litellm/vscode-policy.json could not be read (litellm.lockConnection must be true or false, not \"true\"). Ask your admin to fix it";

  it("keeps the session's last models so a chat request fails with the policy reason and sends nothing", async () => {
    const client = fakeGateway();
    const policy = { blocked: undefined as string | undefined };
    const { provider } = harness({
      gateway: client,
      sessions: new FakeSessions("sso"),
      connection: () => ({ blocked: policy.blocked, gatewayRoot: SESSION_ROOT, lockedGateway: undefined, organization: undefined }),
    });
    const [listed] = await provider.provideLanguageModelChatInformation(prepare(undefined), token());
    policy.blocked = blocked;
    const kept = await provider.provideLanguageModelChatInformation(prepare(undefined), token());
    expect(kept.map((entry) => entry.id)).toEqual(["gpt-5.6"]);
    expect(client.listCalls).toHaveLength(1);
    await expect(collect(provider, listed).run).rejects.toThrow(blocked);
    expect(client.streamRequests).toEqual([]);
    await expect(provider.provideLanguageModelChatInformation(prepare({ baseUrl: SESSION_ROOT, apiKey: "sk" }), token())).rejects.toThrow(blocked);
  });

  it("throws the reason from listing when this window never listed any session models", async () => {
    const { provider } = harness({
      sessions: new FakeSessions("sso"),
      connection: () => ({ blocked, gatewayRoot: SESSION_ROOT, lockedGateway: undefined, organization: undefined }),
    });
    await expect(provider.provideLanguageModelChatInformation(prepare(undefined), token())).rejects.toThrow(blocked);
  });
});

describe("a 401 auth_error that is not about the credential", () => {
  const ENFORCE_USER = "Authentication Error, 'user' param not passed in. 'enforce_user_param'=True";

  const gatewayWithProbe = (probe: ModelGroupsResult): FakeGateway => {
    const base = fakeGateway(probe, () => gatewayError(401, "auth_error", ENFORCE_USER));
    return { ...base, listModelGroups: async (config) => (await base.listModelGroups(config, new AbortController().signal), probe) };
  };

  it.each(["sso", "key"] as const)("keeps the %s session and shows the gateway's message when the credential still lists models", async (mode) => {
    const client = gatewayWithProbe(modelGroups);
    const sessions = new FakeSessions("token", "renewed", mode);
    const { provider, errors } = harness({ gateway: client, sessions });
    await expect(collect(provider, model({ route: sessionRoute })).run).rejects.toThrow(ENFORCE_USER);
    expect(sessions.ended).toEqual([]);
    expect(errors).toEqual([]);
    expect(client.listCalls).toEqual([{ baseUrl: SESSION_ROOT, apiKey: "token" }]);
    expect(sessions.renewals).toEqual([]);
    expect(client.streamRequests).toHaveLength(1);
  });

  it.each(["sso", "key"] as const)("clears the %s session when the probe is rejected by the gateway's own auth check too", async (mode) => {
    const probeRejected: ModelGroupsResult = {
      kind: "http_error",
      status: 401,
      body: JSON.stringify({ error: { message: "Authentication Error, Key is blocked.", type: "auth_error", param: null, code: "401" } }),
    };
    const sessions = new FakeSessions("token", "renewed", mode);
    const { provider, errors } = harness({ gateway: gatewayWithProbe(probeRejected), sessions });
    await expect(collect(provider, model({ route: sessionRoute })).run).rejects.toThrow(
      mode === "key" ? /Your LiteLLM key was rejected/ : /You were signed out of LiteLLM: Authentication Error, Key is blocked\. Your chat is kept/,
    );
    expect(sessions.ended).toEqual(["token"]);
    expect(sessions.renewals).toEqual([]);
    expect(errors).toHaveLength(1);
  });

  it("keeps the session and shows the unreachable notice when the probe cannot reach the gateway", async () => {
    const sessions = new FakeSessions("sk", undefined, "key");
    const { provider, errors } = harness({ gateway: gatewayWithProbe({ kind: "unreachable", reason: "ECONNREFUSED" }), sessions });
    await expect(collect(provider, model({ route: sessionRoute })).run).rejects.toThrow(`Could not reach ${SESSION_ROOT}`);
    expect(sessions.ended).toEqual([]);
    expect(errors.map((notice) => notice.action?.command)).toEqual([Commands.retryGateway]);
  });

  it("still clears an expired or unknown key without a probe", async () => {
    const client = fakeGateway(modelGroups, () => gatewayError(401, "token_not_found_in_db", "Invalid proxy server token passed."));
    const sessions = new FakeSessions("sk", undefined, "key");
    await expect(collect(harness({ gateway: client, sessions }).provider, model({ route: sessionRoute })).run).rejects.toThrow(/key was rejected/);
    expect(client.listCalls).toEqual([]);
    expect(sessions.ended).toEqual(["sk"]);
  });
});

describe("a chat on a Copilot seat GitHub stopped accepting", () => {
  it("offers to reconnect that credential", async () => {
    const client = fakeGateway(modelGroups, () =>
      gatewayError(
        401,
        "authentication_error",
        "GitHub rejected the GitHub Copilot connection for credential 'copilot-seat'. Reconnect GitHub Copilot for credential 'copilot-seat' in the LiteLLM UI (LLM Credentials)",
      ),
    );
    const { provider, errors } = harness({ gateway: client, sessions: new FakeSessions("sso") });
    await expect(collect(provider, copilotModel()).run).rejects.toThrow("copilot-gpt-5 runs on a GitHub Copilot seat that GitHub no longer accepts");
    expect(errors.map((notice) => notice.action)).toEqual([{ label: "Reconnect Copilot seat", command: Commands.reconnectCopilotSeat, args: ["copilot-seat"] }]);
  });
});

describe("a blocked team", () => {
  const blockedTeam = "Authentication Error, Team=team-payments is blocked. Update via `/team/unblock` if you're an admin.";
  const blockedBody = JSON.stringify({ error: { message: blockedTeam, type: "auth_error", param: null, code: "401" } });

  it("signs an SSO session out with the gateway's reason, so signing in again can pick another team", async () => {
    const client = fakeGateway({ kind: "http_error", status: 401, body: blockedBody }, () => gatewayError(401, "auth_error", blockedTeam));
    const sessions = new FakeSessions("sso-token");
    const { provider, errors } = harness({ gateway: client, sessions });
    const shown =
      "You were signed out of LiteLLM: Authentication Error, Team=team-payments is blocked. Update via /team/unblock if you're an admin. Your chat is kept";
    await expect(collect(provider, model({ route: sessionRoute })).run).rejects.toThrow(shown);
    expect(sessions.ended).toEqual(["sso-token"]);
    expect(errors.map((notice) => notice.message)).toEqual([shown]);
  });

  it("gives the same reason when model listing is the call that finds the blocked team", async () => {
    const sessions = new FakeSessions("sso-token");
    const { provider, errors } = harness({ gateway: fakeGateway({ kind: "http_error", status: 401, body: blockedBody }), sessions });
    expect(await provider.provideLanguageModelChatInformation(prepare(undefined), token())).toEqual([]);
    expect(errors.map((notice) => notice.message)).toEqual([
      "You were signed out of LiteLLM: Authentication Error, Team=team-payments is blocked. Update via /team/unblock if you're an admin. Your chat is kept",
    ]);
  });
});

describe("a stored session of a sign-in mode the policy does not allow", () => {
  const lockedConnection = (): ConnectionSettings => ({
    blocked: undefined,
    gatewayRoot: SESSION_ROOT,
    lockedGateway: SESSION_ROOT,
    organization: "Platform Engineering",
  });
  const refusal = "Platform Engineering requires SSO sign-in for LiteLLM, so the saved virtual key is not used. Sign in with SSO";
  const ssoSignIn: StoredSession = {
    kind: "sso",
    accessToken: "sso-token",
    refreshToken: "refresh-1",
    expiresAt: 60 * 60 * 1000,
    clientId: "client",
    tokenEndpoint: `${SESSION_ROOT}/token`,
    revocationEndpoint: `${SESSION_ROOT}/revoke`,
    resource: SESSION_ROOT,
    userId: "u-1",
    teamId: undefined,
    userEmail: undefined,
    userAlias: undefined,
  };

  const sessionsRequiring = async (requiredSignIn: "sso" | "key", saved: StoredSession): Promise<SessionManager> => {
    const sessions = new SessionManager({
      secrets: new MemorySecrets(),
      tokens: { refresh: async () => ({ kind: "invalid_grant" }), revoke: async () => undefined },
      now: () => 0,
      sleep: async () => undefined,
      log: { info: () => undefined, warn: () => undefined, error: () => undefined },
      onDidChange: () => undefined,
      signInRefusal: (mode) => signInModeRefusal({ requiredSignIn, organization: "Platform Engineering" }, mode),
    });
    await sessions.save(SESSION_ROOT, saved);
    return sessions;
  };

  it("lists nothing and sends nothing with a virtual key saved before the policy required SSO", async () => {
    const client = fakeGateway();
    const sessions = await sessionsRequiring("sso", { kind: "key", apiKey: "test-key-old" });
    const { provider, errors } = harness({ gateway: client, sessions, connection: lockedConnection });
    expect(await provider.provideLanguageModelChatInformation(prepare(undefined), token())).toEqual([]);
    await expect(collect(provider, model({ route: sessionRoute })).run).rejects.toThrow(refusal);
    expect(client.listCalls).toEqual([]);
    expect(client.streamRequests).toEqual([]);
    expect(errors).toEqual([{ message: refusal, action: { label: "Sign in", command: Commands.signIn } }]);
  });

  it("refuses a saved SSO sign-in when the policy requires a virtual key", async () => {
    const client = fakeGateway();
    const sessions = await sessionsRequiring("key", ssoSignIn);
    const { provider } = harness({ gateway: client, sessions, connection: () => ({ ...lockedConnection(), lockedGateway: undefined }) });
    await expect(collect(provider, model({ route: sessionRoute })).run).rejects.toThrow(
      "Platform Engineering requires a LiteLLM virtual key, so the saved SSO sign-in is not used. Sign in with a virtual key",
    );
    expect(client.streamRequests).toEqual([]);
  });

  it("still sends with a session of the required mode", async () => {
    const client = fakeGateway();
    const sessions = await sessionsRequiring("sso", ssoSignIn);
    const { provider } = harness({ gateway: client, sessions, connection: lockedConnection });
    await collect(provider, model({ route: sessionRoute })).run;
    expect(client.streamRequests).toHaveLength(1);
  });
});

describe("responses-mode model groups", () => {
  const withResponsesGroup: ModelGroupsResult = {
    kind: "ok",
    groups: [
      ...(modelGroups.kind === "ok" ? modelGroups.groups : []),
      {
        modelGroup: "copilot-gpt-6.3-astra",
        providers: ["github_copilot"],
        mode: "responses",
        maxInputTokens: 400000,
        maxOutputTokens: 128000,
        inputCostPerToken: undefined,
        outputCostPerToken: undefined,
        supportsVision: true,
        supportsFunctionCalling: true,
        supportedReasoningEfforts: [],
      },
    ],
  };

  it("lists a responses-mode group for the signed-in session and not for a hand-added group, as 0.1.0 did", async () => {
    const { provider } = harness({ gateway: fakeGateway(withResponsesGroup), sessions: new FakeSessions("sso-token") });
    const session = await provider.provideLanguageModelChatInformation(prepare(undefined), token());
    const handAdded = await provider.provideLanguageModelChatInformation(prepare({ baseUrl: gateway.baseUrl, apiKey: gateway.apiKey }), token());
    expect(session.map((listed) => listed.id)).toEqual(["gpt-5.6", "copilot-gpt-6.3-astra"]);
    expect(handAdded.map((listed) => listed.id)).toEqual(["gpt-5.6"]);
  });
});

describe("a GitHub account with no Copilot seat", () => {
  const notConnected = (): APIError =>
    gatewayError(401, "authentication_error", "User 'u' (the owner of this key) has not connected GitHub Copilot for 'copilot-seat'.");

  const sessionsOver = (secrets: MemorySecrets): SessionManager =>
    new SessionManager({
      secrets,
      tokens: { refresh: async () => ({ kind: "invalid_grant" }), revoke: async () => undefined },
      now: () => 0,
      sleep: async () => undefined,
      log: { info: () => undefined, warn: () => undefined, error: () => undefined },
      onDidChange: () => undefined,
      signInRefusal: () => undefined,
    });

  const statusOver = (sessions: SessionManager): StatusController =>
    new StatusController({
      fetch: async () => new Response('{"detail":"Not Found"}', { status: 404 }),
      settings: { current: () => effectiveSettings({ kind: "absent" }, { gatewayUrl: SESSION_ROOT, signIn: "key", connectCopilotSeat: true }, "/p") },
      sessions,
      log: { info: () => undefined, warn: () => undefined, error: () => undefined },
      onSignedIn: () => undefined,
      now: () => 0,
      schedule: () => ({ cancel: () => undefined }),
    });

  it("stops offering Connect after a no-seat answer, still knows after a reload, and offers Connect again once a seat connects", async () => {
    const secrets = new MemorySecrets();
    const sessions = sessionsOver(secrets);
    await sessions.save(SESSION_ROOT, { kind: "key", apiKey: "seatless-virtual-key" });
    const status = statusOver(sessions);
    await status.refresh();
    const { provider, errors } = harness({ gateway: fakeGateway(modelGroups, notConnected), sessions, account: () => status.accountContext() });
    await expect(collect(provider, copilotModel()).run).rejects.toThrow("copilot-gpt-5 runs on a GitHub Copilot seat that is not connected");
    const owner = await sessions.copilotSeatOwner(SESSION_ROOT);
    await status.recordSeatResult(SESSION_ROOT, owner, { kind: "finished", credentialName: "copilot-seat", outcome: { kind: "no_copilot_seat" } });
    await expect(collect(provider, copilotModel()).run).rejects.toThrow("your GitHub account has no Copilot seat");
    expect(errors.map((notice) => notice.action)).toEqual([
      { label: "Connect Copilot seat", command: Commands.connectCopilotSeat },
      { label: "Pick another model", command: Commands.pickModel },
    ]);
    const reloaded = statusOver(sessionsOver(secrets));
    await reloaded.refresh();
    expect(reloaded.accountContext().noCopilotSeat).toBe(true);
    await status.recordSeatResult(SESSION_ROOT, owner, { kind: "finished", credentialName: "copilot-seat", outcome: { kind: "connected", githubLogin: "priya" } });
    await expect(collect(provider, copilotModel()).run).rejects.toThrow("copilot-gpt-5 runs on a GitHub Copilot seat that is not connected");
    await reloaded.refresh();
    expect(reloaded.accountContext().noCopilotSeat).toBe(false);
    status.dispose();
    reloaded.dispose();
  });

  it("saves no answer for the account another window switched to while the device flow waited", async () => {
    const secrets = new MemorySecrets();
    const sessions = sessionsOver(secrets);
    await sessions.save(SESSION_ROOT, { kind: "key", apiKey: "seatless-virtual-key" });
    const status = statusOver(sessions);
    await status.refresh();
    const startedBy = await sessions.copilotSeatOwner(SESSION_ROOT);
    await sessionsOver(secrets).save(SESSION_ROOT, { kind: "key", apiKey: "other-account-virtual-key" });
    await status.recordSeatResult(SESSION_ROOT, startedBy, { kind: "finished", credentialName: "copilot-seat", outcome: { kind: "no_copilot_seat" } });
    expect(status.accountContext().noCopilotSeat).toBe(false);
    await status.refresh();
    expect(status.accountContext().noCopilotSeat).toBe(false);
    const { provider, errors } = harness({ gateway: fakeGateway(modelGroups, notConnected), sessions, account: () => status.accountContext() });
    await expect(collect(provider, copilotModel()).run).rejects.toThrow("copilot-gpt-5 runs on a GitHub Copilot seat that is not connected");
    expect(errors.map((notice) => notice.action)).toEqual([{ label: "Connect Copilot seat", command: Commands.connectCopilotSeat }]);
    status.dispose();
  });
});

describe("a sign-in renewal the gateway answers late", () => {
  it("lists the models again on its own once the late answer for an expired sign-in is saved", async () => {
    const expired: StoredSession = {
      kind: "sso",
      accessToken: "expired-access",
      refreshToken: "refresh-1",
      expiresAt: 1_000,
      clientId: "client",
      tokenEndpoint: `${SESSION_ROOT}/token`,
      revocationEndpoint: `${SESSION_ROOT}/revoke`,
      resource: SESSION_ROOT,
      userId: "u-1",
      teamId: undefined,
      userEmail: undefined,
      userAlias: undefined,
    };
    const gate = { settle: (_answer: SettledRefresh): void => undefined };
    const answer = new Promise<SettledRefresh>((resolve) => {
      gate.settle = resolve;
    });
    const inputs = new FakeInputs();
    const sessions = new SessionManager({
      secrets: new MemorySecrets(),
      tokens: { refresh: async () => ({ kind: "still_waiting", reason: "no answer within 15 seconds", answer }), revoke: async () => undefined },
      now: () => 5_000,
      sleep: async () => undefined,
      log: { info: () => undefined, warn: () => undefined, error: () => undefined },
      onDidChange: (change) => inputs.fire(change),
      signInRefusal: () => undefined,
    });
    await sessions.save(SESSION_ROOT, expired);
    const client = fakeGateway();
    const { provider } = harness({ gateway: client, sessions, onDidChangeInputs: inputs.subscribe });
    const modelListChanges: number[] = [];
    provider.onDidChangeLanguageModelChatInformation(() => modelListChanges.push(1));
    await expect(provider.provideLanguageModelChatInformation(prepare(undefined), token())).rejects.toThrow(/Could not renew your LiteLLM sign-in/);
    expect(client.listCalls).toEqual([]);
    gate.settle({ kind: "ok", session: { ...expired, accessToken: "renewed-access", refreshToken: "refresh-2", expiresAt: 3_600_000 } });
    await vi.waitFor(() => expect(modelListChanges).toHaveLength(1));
    const listed = await provider.provideLanguageModelChatInformation(prepare(undefined), token());
    expect(listed.map((entry) => entry.id)).toEqual(["gpt-5.6"]);
    expect(client.listCalls.map((call) => call.apiKey)).toEqual(["renewed-access"]);
  });
});
