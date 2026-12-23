import type { ChatCompletionChunk, ChatCompletionCreateParamsStreaming } from "openai/resources/chat/completions";
import * as vscode from "vscode";
import {
  classifyThrown,
  copilotFallbackIn,
  describeFailure,
  fallbackWarning,
  isExpiredKeyBody,
  isExpiredSession,
  type FailureNotice,
  type GatewayFailure,
} from "./failures";
import {
  gatewayConfigFrom,
  summarizeErrorBody,
  type ChatStream,
  type GatewayClient,
  type GatewayConfig,
  type GatewayConfigResult,
  type ModelGroupsResult,
} from "./gateway";
import { buildChatCompletionParams, estimateMessageTokens } from "./messages";
import { describeModels, estimateTokens, reasoningEffortFrom, requestCost, type ModelDescriptor, type ModelPrices, type TokenUsage } from "./models";
import { lockRefusal, type EffectiveSettings } from "./policy";
import { callWithSession, type SessionAccess } from "./session";
import { responseParts, type ResponsePart } from "./stream";

export type ModelRoute =
  | { readonly kind: "manual"; readonly gateway: GatewayConfig }
  | { readonly kind: "session"; readonly gatewayRoot: string };

export interface LiteLLMModel extends vscode.LanguageModelChatInformation {
  readonly route: ModelRoute;
  readonly prices: ModelPrices;
}

export interface Notifier {
  error(notice: FailureNotice): void;
  warning(notice: FailureNotice): void;
}

export interface AccountContext {
  readonly teamName: string | undefined;
  readonly budgetResetsAt: string | undefined;
}

export interface RequestSummary {
  readonly model: string;
  readonly answered: boolean;
  readonly cost: number | undefined;
}

export type ConnectionSettings = Pick<EffectiveSettings, "gatewayRoot" | "lockedGateway" | "organization">;

export interface ProviderDeps {
  readonly gateway: GatewayClient;
  readonly sessions: SessionAccess;
  readonly connection: () => ConnectionSettings;
  readonly notifier: Notifier;
  readonly account: () => AccountContext;
  readonly onRequestFinished: (summary: RequestSummary) => void;
}

type StreamOpening = { readonly kind: "opened"; readonly stream: ChatStream } | { readonly kind: "rejected"; readonly error: unknown };

type OpenedStream = StreamOpening | { readonly kind: "signed_out" } | { readonly kind: "refused"; readonly message: string };

export const TRUNCATED_MESSAGE = "The model stopped at its output token limit before finishing the response";

const RECONFIGURE_HINT =
  'Fix it from the gear on its row in Manage Language Models: "Update API Key" for the key, "Open in Language Models (JSON)" for the URL';

const configurationProblem = (result: Exclude<GatewayConfigResult, { kind: "ok" | "unconfigured" }>): string => {
  switch (result.kind) {
    case "missing_fields":
      return `LiteLLM provider is missing its ${result.fields.join(" and ")}. ${RECONFIGURE_HINT}`;
    case "invalid_url":
      return `LiteLLM gateway URL "${result.baseUrl}" is not an http or https URL. ${RECONFIGURE_HINT}`;
  }
};

const discoveryFailure = (result: Exclude<ModelGroupsResult, { kind: "ok" }>, baseUrl: string): string => {
  switch (result.kind) {
    case "http_error":
      return `LiteLLM gateway at ${baseUrl} answered ${result.status} for /model_group/info: ${summarizeErrorBody(result.body)}`;
    case "invalid_response":
      return `LiteLLM gateway at ${baseUrl} returned an unexpected /model_group/info payload: ${result.reason}`;
    case "unreachable":
      return `Could not reach the LiteLLM gateway at ${baseUrl} (${result.reason}). Check your VPN`;
  }
};

const isExpiredListing = (result: ModelGroupsResult): boolean => result.kind === "http_error" && isExpiredKeyBody(result.status, result.body);

const gatewayOf = (route: ModelRoute): string => (route.kind === "manual" ? route.gateway.baseUrl : route.gatewayRoot);

const toModel = (descriptor: ModelDescriptor, route: ModelRoute): LiteLLMModel => ({
  id: descriptor.id,
  name: descriptor.name,
  family: descriptor.family,
  version: descriptor.version,
  detail: descriptor.detail,
  tooltip: descriptor.tooltip,
  maxInputTokens: descriptor.maxInputTokens,
  maxOutputTokens: descriptor.maxOutputTokens,
  capabilities: { imageInput: descriptor.imageInput, toolCalling: descriptor.toolCalling },
  ...(descriptor.configurationSchema === undefined ? {} : { configurationSchema: descriptor.configurationSchema }),
  route,
  prices: descriptor.prices,
});

const modelsFrom = (result: ModelGroupsResult, route: ModelRoute): LiteLLMModel[] => {
  if (result.kind !== "ok") {
    throw new Error(discoveryFailure(result, gatewayOf(route)));
  }
  return describeModels(result.groups).map((descriptor) => toModel(descriptor, route));
};

const toVscodePart = (part: Exclude<ResponsePart, { kind: "usage" }>): vscode.LanguageModelResponsePart => {
  switch (part.kind) {
    case "text":
      return new vscode.LanguageModelTextPart(part.value);
    case "tool_call":
      return new vscode.LanguageModelToolCallPart(part.callId, part.name, part.input);
    case "invalid_tool_call":
      throw new Error(`Model returned invalid JSON arguments for tool ${part.name}: ${part.arguments}`);
    case "truncated":
      throw new Error(TRUNCATED_MESSAGE);
  }
};

const relay = async (
  chunks: AsyncIterable<ChatCompletionChunk>,
  progress: vscode.Progress<vscode.LanguageModelResponsePart>,
): Promise<TokenUsage | undefined> => {
  let usage: TokenUsage | undefined;
  for await (const part of responseParts(chunks)) {
    if (part.kind === "usage") {
      usage = part.usage;
    } else {
      progress.report(toVscodePart(part));
    }
  }
  return usage;
};

const withAbortSignal = async <T>(token: vscode.CancellationToken, run: (signal: AbortSignal) => Promise<T>): Promise<T> => {
  const controller = new AbortController();
  const subscription = token.onCancellationRequested(() => controller.abort());
  try {
    return await run(controller.signal);
  } finally {
    subscription.dispose();
  }
};

export class LiteLLMChatProvider implements vscode.LanguageModelChatProvider<LiteLLMModel>, vscode.Disposable {
  private readonly changeEmitter = new vscode.EventEmitter<void>();
  readonly onDidChangeLanguageModelChatInformation = this.changeEmitter.event;

  constructor(private readonly deps: ProviderDeps) {}

  refresh(): void {
    this.changeEmitter.fire();
  }

  dispose(): void {
    this.changeEmitter.dispose();
  }

  async provideLanguageModelChatInformation(
    options: vscode.PrepareLanguageModelChatModelOptions,
    token: vscode.CancellationToken,
  ): Promise<LiteLLMModel[]> {
    if (options.configuration === undefined) {
      return this.sessionModels(token);
    }
    const configured = gatewayConfigFrom(options.configuration);
    if (configured.kind === "unconfigured") {
      return [];
    }
    if (configured.kind !== "ok") {
      throw new Error(configurationProblem(configured));
    }
    const refusal = lockRefusal(this.deps.connection(), configured.config.baseUrl);
    if (refusal !== undefined) {
      throw new Error(refusal);
    }
    const result = await withAbortSignal(token, (signal) => this.deps.gateway.listModelGroups(configured.config, signal));
    return modelsFrom(result, { kind: "manual", gateway: configured.config });
  }

  async provideLanguageModelChatResponse(
    model: LiteLLMModel,
    messages: readonly vscode.LanguageModelChatRequestMessage[],
    options: vscode.ProvideLanguageModelChatResponseOptions,
    progress: vscode.Progress<vscode.LanguageModelResponsePart>,
    token: vscode.CancellationToken,
  ): Promise<void> {
    const params = buildChatCompletionParams({
      model: model.id,
      messages,
      tools: options.tools ?? [],
      requireToolCall: options.toolMode === vscode.LanguageModelChatToolMode.Required,
      reasoningEffort: reasoningEffortFrom(options.modelConfiguration),
      modelOptions: options.modelOptions ?? {},
    });
    try {
      await withAbortSignal(token, (signal) => this.respond(model, params, progress, signal));
    } catch (error) {
      if (token.isCancellationRequested) {
        return;
      }
      throw error;
    }
  }

  async provideTokenCount(_model: LiteLLMModel, text: string | vscode.LanguageModelChatRequestMessage): Promise<number> {
    return typeof text === "string" ? estimateTokens(text) : estimateMessageTokens(text);
  }

  private async sessionModels(token: vscode.CancellationToken): Promise<LiteLLMModel[]> {
    const root = this.deps.connection().gatewayRoot;
    if (root === undefined) {
      return [];
    }
    const called = await callWithSession(
      this.deps.sessions,
      root,
      (apiKey) => withAbortSignal(token, (signal) => this.deps.gateway.listModelGroups({ baseUrl: root, apiKey }, signal)),
      isExpiredListing,
    );
    return called.kind === "signed_out" ? [] : modelsFrom(called.value, { kind: "session", gatewayRoot: root });
  }

  private async openStream(route: ModelRoute, params: ChatCompletionCreateParamsStreaming, signal: AbortSignal): Promise<OpenedStream> {
    const open = (config: GatewayConfig): Promise<StreamOpening> =>
      this.deps.gateway.streamChatCompletion(config, params, signal).then(
        (stream): StreamOpening => ({ kind: "opened", stream }),
        (error: unknown): StreamOpening => ({ kind: "rejected", error }),
      );
    switch (route.kind) {
      case "manual": {
        const refusal = lockRefusal(this.deps.connection(), route.gateway.baseUrl);
        return refusal === undefined ? open(route.gateway) : { kind: "refused", message: refusal };
      }
      case "session": {
        const called = await callWithSession(
          this.deps.sessions,
          route.gatewayRoot,
          (apiKey) => open({ baseUrl: route.gatewayRoot, apiKey }),
          (opening) => opening.kind === "rejected" && isExpiredSession(classifyThrown(opening.error)),
        );
        return called.kind === "signed_out" ? called : called.value;
      }
    }
  }

  private async respond(
    model: LiteLLMModel,
    params: ChatCompletionCreateParamsStreaming,
    progress: vscode.Progress<vscode.LanguageModelResponsePart>,
    signal: AbortSignal,
  ): Promise<void> {
    const opened = await this.openStream(model.route, params, signal);
    if (opened.kind !== "opened") {
      this.deps.onRequestFinished({ model: model.id, answered: false, cost: undefined });
      throw this.openingError(model, opened);
    }
    if (copilotFallbackIn(opened.stream.fallbackErrors)) {
      this.deps.notifier.warning(fallbackWarning(model.id));
    }
    const relayed = await relay(opened.stream.chunks, progress).then(
      (usage) => ({ kind: "done", usage }) as const,
      (error: unknown) => ({ kind: "failed", error }) as const,
    );
    this.deps.onRequestFinished({
      model: model.id,
      answered: relayed.kind === "done",
      cost: relayed.kind === "done" ? requestCost(relayed.usage, model.prices) : undefined,
    });
    if (relayed.kind === "failed") {
      throw this.thrownError(model, relayed.error);
    }
  }

  private openingError(model: LiteLLMModel, opened: Exclude<OpenedStream, { kind: "opened" }>): unknown {
    switch (opened.kind) {
      case "refused":
        return new Error(opened.message);
      case "signed_out":
        return this.surface(model, { kind: "signed_out", expired: false });
      case "rejected":
        return this.thrownError(model, opened.error);
    }
  }

  private thrownError(model: LiteLLMModel, error: unknown): unknown {
    const failure = classifyThrown(error);
    if (failure === undefined || failure.kind === "other" || (failure.kind === "signed_out" && model.route.kind === "manual")) {
      return error;
    }
    return this.surface(model, failure);
  }

  private surface(model: LiteLLMModel, failure: GatewayFailure): Error {
    const notice = describeFailure(failure, { model: model.id, gateway: gatewayOf(model.route), ...this.deps.account() });
    if (notice.action !== undefined) {
      this.deps.notifier.error(notice);
    }
    return new Error(notice.message);
  }
}
