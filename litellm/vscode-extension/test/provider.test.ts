import { APIConnectionError, APIError } from "openai";
import type { ChatCompletionChunk, ChatCompletionCreateParamsStreaming } from "openai/resources/chat/completions";
import { describe, expect, it } from "vitest";
import type * as vscode from "vscode";
import type { FailureNotice } from "../src/failures";
import type { ChatStream, GatewayClient, GatewayConfig, ModelGroupsResult } from "../src/gateway";
import { Commands } from "../src/ids";
import { ESTIMATED_TOKENS_PER_IMAGE } from "../src/messages";
import {
  LiteLLMChatProvider,
  TRUNCATED_MESSAGE,
  type ConnectionSettings,
  type LiteLLMModel,
  type ModelRoute,
  type ProviderDeps,
  type RequestSummary,
} from "../src/provider";
import type { CredentialLookup, SessionAccess } from "../src/session";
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

const streamOf = (chunks: AsyncIterable<ChatCompletionChunk>, fallbackErrors?: string): ChatStream => ({ chunks, fallbackErrors });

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

  constructor(
    private token: string | undefined,
    private readonly renewedToken: string | undefined = undefined,
  ) {}

  rotate(token: string): void {
    this.token = token;
  }

  async credential(): Promise<CredentialLookup> {
    this.credentialCalls += 1;
    return this.token === undefined ? { kind: "signed_out" } : { kind: "ok", apiKey: this.token, mode: "sso" };
  }

  async renewAfterRejection(_root: string, rejected: string): Promise<CredentialLookup> {
    this.renewals.push(rejected);
    this.token = this.renewedToken;
    return this.token === undefined ? { kind: "signed_out" } : { kind: "ok", apiKey: this.token, mode: "sso" };
  }
}

interface Harness {
  readonly provider: LiteLLMChatProvider;
  readonly errors: readonly FailureNotice[];
  readonly warnings: readonly FailureNotice[];
  readonly finished: readonly RequestSummary[];
}

const SESSION_ROOT = "https://litellm.example.com";

const harness = (overrides: Partial<ProviderDeps> & { readonly connection?: () => ConnectionSettings } = {}): Harness => {
  const errors: FailureNotice[] = [];
  const warnings: FailureNotice[] = [];
  const finished: RequestSummary[] = [];
  const provider = new LiteLLMChatProvider({
    gateway: fakeGateway(),
    sessions: new FakeSessions(undefined),
    connection: () => ({ gatewayRoot: SESSION_ROOT, lockedGateway: undefined, organization: undefined }),
    notifier: { error: (notice) => errors.push(notice), warning: (notice) => warnings.push(notice) },
    account: () => ({ teamName: "Payments Platform", budgetResetsAt: "2027-01-01T00:00:00Z" }),
    onRequestFinished: (summary) => finished.push(summary),
    ...overrides,
  });
  return { provider, errors, warnings, finished };
};

const token = (): vscode.CancellationToken => new CancellationTokenSource().token as unknown as vscode.CancellationToken;

const prepare = (configuration: Record<string, unknown> | undefined): vscode.PrepareLanguageModelChatModelOptions =>
  ({ silent: true, configuration }) as vscode.PrepareLanguageModelChatModelOptions;

const gateway: GatewayConfig = { baseUrl: "http://127.0.0.1:4000", apiKey: "sk-test" };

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
      prepare({ baseUrl: "http://127.0.0.1:4000/v1/", apiKey: "sk-test" }),
      token(),
    );
    expect(client.listCalls).toEqual([gateway]);
    expect(models).toEqual([
      expect.objectContaining({
        id: "gpt-5.6",
        detail: "$4.00 in / $20.00 out per 1M tokens",
        maxInputTokens: 922000,
        capabilities: { imageInput: true, toolCalling: true },
        configurationSchema: expect.objectContaining({ properties: expect.objectContaining({ reasoningEffort: expect.anything() }) }),
        route: manualRoute,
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
        prepare({ baseUrl: "http://127.0.0.1:4000", apiKey: "sk-bad" }),
        token(),
      ),
    ).rejects.toThrow("LiteLLM gateway at http://127.0.0.1:4000 answered 401 for /model_group/info: Authentication Error, Invalid proxy server token passed");
  });

  it("refuses a group on another gateway when the managed policy locks the connection, and allows the locked one", async () => {
    const client = fakeGateway();
    const locked = harness({
      gateway: client,
      connection: () => ({ gatewayRoot: SESSION_ROOT, lockedGateway: SESSION_ROOT, organization: "Platform Engineering" }),
    });
    await expect(
      locked.provider.provideLanguageModelChatInformation(prepare({ baseUrl: "https://other.example.com", apiKey: "sk" }), token()),
    ).rejects.toThrow(`Platform Engineering only allows the LiteLLM gateway at ${SESSION_ROOT}`);
    expect(client.listCalls).toEqual([]);
    const allowed = await locked.provider.provideLanguageModelChatInformation(prepare({ baseUrl: `${SESSION_ROOT}/v1/`, apiKey: "sk" }), token());
    expect(allowed.map((listed) => listed.id)).toEqual(["gpt-5.6"]);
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
      connection: () => ({ gatewayRoot: undefined, lockedGateway: undefined, organization: undefined }),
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
    await expect(collect(provider, model({ route: sessionRoute })).run).rejects.toThrow("You were signed out of LiteLLM. Your chat is kept");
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
      gatewayError(422, "budget_exceeded", "Budget has been exceeded! Current cost: 200.0, Max budget: 200.0"),
    );
    const { provider, errors, finished } = harness({ gateway: client, sessions: new FakeSessions("sso") });
    await expect(collect(provider, model({ route: sessionRoute })).run).rejects.toThrow("You have used $200.00 of $200.00. Resets on January 1");
    expect(errors).toEqual([expect.objectContaining({ action: { label: "View my usage", command: Commands.showBudget } })]);
    expect(finished).toEqual([{ model: "gpt-5.6", answered: false, cost: undefined }]);
  });

  it("names the gateway and stays on it when the gateway cannot be reached", async () => {
    const client = fakeGateway(modelGroups, () => new APIConnectionError({ cause: new Error("getaddrinfo ENOTFOUND litellm.example.com") }));
    const { provider, errors } = harness({ gateway: client, sessions: new FakeSessions("sso") });
    await expect(collect(provider, model({ route: sessionRoute })).run).rejects.toThrow(
      `Could not reach ${SESSION_ROOT}. Check your VPN. The request was not sent anywhere else`,
    );
    expect(client.streamRequests).toHaveLength(1);
    expect(errors.map((notice) => notice.action?.command)).toEqual([Commands.refreshModels]);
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
    const { provider, finished } = harness({ gateway: client });
    const { parts, run } = collect(provider, model({ prices: { inputCostPerToken: 3e-6, outputCostPerToken: 1.5e-5 } }));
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
      connection: () => ({ gatewayRoot: SESSION_ROOT, lockedGateway: SESSION_ROOT, organization: undefined }),
    });
    await expect(collect(provider).run).rejects.toThrow(`Your organization only allows the LiteLLM gateway at ${SESSION_ROOT}`);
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
