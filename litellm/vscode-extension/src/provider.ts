import type { ChatCompletionChunk, ChatCompletionCreateParamsStreaming } from "openai/resources/chat/completions";
import * as vscode from "vscode";
import { GITHUB_COPILOT_PROVIDER, hasUnconnectedCopilotSeat, type CopilotApi } from "./copilot";
import {
  SIGNED_OUT_NOTICE,
  classifyHttpFailure,
  isExpiredSession,
  keyRejectedNotice,
  sessionEndedNotice,
  renewalUnavailableNotice,
  classifyThrown,
  copilotFallbackIn,
  describeFailure,
  fallbackWarning,
  copilotProblemAmong,
  type BudgetResets,
  type FailureNotice,
  type GatewayFailure,
  type NamedBudget,
  type Notifier,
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
import {
  answerPricing,
  describeModels,
  estimateTokens,
  groupPricesOf,
  reasoningEffortFrom,
  requestCost,
  type GroupPrices,
  type ModelDescriptor,
  type ModelPrices,
} from "./models";
import { Commands } from "./ids";
import { manualGroupRefusal, sessionRouteRefusal, signInModeRefusal, type EffectiveSettings } from "./policy";
import { callWithSession, type SessionAccess, type SessionChange, type StoredSession } from "./session";
import { NO_STREAM_FACTS, observeChunk, observeChunks, responseParts, type ResponsePart, type StreamFacts } from "./stream";

export type SessionRoute = { readonly kind: "session"; readonly gatewayRoot: string };

export type ModelRoute = { readonly kind: "manual"; readonly gateway: GatewayConfig } | SessionRoute;

export interface LiteLLMModel extends vscode.LanguageModelChatInformation {
  readonly route: ModelRoute;
  readonly prices: ModelPrices;
  readonly providers: readonly string[];
  readonly groupPrices: GroupPrices;
}

export interface AccountContext {
  readonly teamName: string | undefined;
  readonly budgetResets: BudgetResets;
}

export interface RequestSummary {
  readonly model: string;
  readonly answeredBy: string | undefined;
  readonly answered: boolean;
  readonly cost: number | undefined;
  readonly blockedBy: NamedBudget | undefined;
}

export interface Subscription {
  dispose(): void;
}

export type InputChange = SessionChange | "settings";

export type ConnectionSettings = Pick<EffectiveSettings, "blocked" | "gatewayRoot" | "lockedGateway" | "organization" | "requiredSignIn">;

export interface ProviderDeps {
  readonly gateway: GatewayClient;
  readonly sessions: SessionAccess;
  readonly connection: () => ConnectionSettings;
  readonly notifier: Notifier;
  readonly account: () => AccountContext;
  readonly onRequestFinished: (summary: RequestSummary) => void;
  readonly copilotApi: (gatewayRoot: string) => CopilotApi;
  readonly onDidChangeInputs: (listener: (change: InputChange) => void) => Subscription;
  readonly ready: () => Promise<void>;
}

type CredentialProbe = { readonly kind: "accepted" } | { readonly kind: "unreachable" } | { readonly kind: "rejected"; readonly reason: string | undefined };

interface Rejection {
  readonly root: string;
  readonly apiKey: string | undefined;
  readonly notice: FailureNotice;
}

interface UsedCredential {
  readonly apiKey: string;
  readonly mode: StoredSession["kind"];
}

type GatewayOpening = { readonly kind: "opened"; readonly stream: ChatStream } | { readonly kind: "rejected"; readonly error: unknown };

type StreamOpening = GatewayOpening | { readonly kind: "wrong_sign_in"; readonly message: string };

type Listing = { readonly kind: "listed"; readonly result: ModelGroupsResult } | { readonly kind: "wrong_sign_in"; readonly message: string };

type OpenedStream =
  | { readonly kind: "opened"; readonly stream: ChatStream; readonly credential: UsedCredential }
  | { readonly kind: "rejected"; readonly error: unknown; readonly credential: UsedCredential }
  | { readonly kind: "wrong_sign_in"; readonly message: string; readonly credential: UsedCredential }
  | { readonly kind: "signed_out" }
  | { readonly kind: "renewal_unavailable"; readonly reason: string }
  | { readonly kind: "refused"; readonly message: string };

type Relayed = { readonly kind: "done"; readonly facts: StreamFacts } | { readonly kind: "failed"; readonly facts: StreamFacts; readonly error: unknown };

export const SESSION_REQUEST_EXTRAS = { include_fallback_errors: true } as const;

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


const gatewayOf = (route: ModelRoute): string => (route.kind === "manual" ? route.gateway.baseUrl : route.gatewayRoot);

const toModel = (descriptor: ModelDescriptor, route: ModelRoute, groupPrices: GroupPrices): LiteLLMModel => ({
  id: descriptor.id,
  name: descriptor.name,
  family: descriptor.family,
  version: descriptor.version,
  detail: descriptor.detail,
  tooltip: descriptor.tooltip,
  maxInputTokens: descriptor.maxInputTokens,
  maxOutputTokens: descriptor.maxOutputTokens,
  capabilities: { imageInput: descriptor.imageInput, toolCalling: descriptor.toolCalling },
  ...(descriptor.pricing === undefined ? {} : { pricing: descriptor.pricing }),
  ...(descriptor.configurationSchema === undefined ? {} : { configurationSchema: descriptor.configurationSchema }),
  route,
  prices: descriptor.prices,
  providers: descriptor.providers,
  groupPrices,
});

const modelsFrom = (result: ModelGroupsResult, route: ModelRoute): LiteLLMModel[] => {
  if (result.kind !== "ok") {
    throw new Error(discoveryFailure(result, gatewayOf(route)));
  }
  const groupPrices = groupPricesOf(result.groups);
  return describeModels(result.groups).map((descriptor) => toModel(descriptor, route, groupPrices));
};

const sessionRejection = (result: ModelGroupsResult): Extract<GatewayFailure, { kind: "signed_out" }> | undefined => {
  if (result.kind !== "http_error" || result.status !== 401) {
    return undefined;
  }
  const failure = classifyHttpFailure(result.status, result.body);
  return failure.kind === "signed_out" ? failure : undefined;
};

const isSessionRejection = (result: ModelGroupsResult): boolean => sessionRejection(result) !== undefined;

const signedOutNotice = (mode: StoredSession["kind"], reason: string | undefined): FailureNotice =>
  mode === "key" ? keyRejectedNotice(reason) : sessionEndedNotice(reason);

const wrongSignInNotice = (message: string): FailureNotice => ({ message, action: { label: "Sign in", command: Commands.signIn } });

const isExpiredListing = (result: ModelGroupsResult): boolean => {
  const rejection = sessionRejection(result);
  return rejection !== undefined && rejection.cause === "expired_key";
};

const budgetThatBlocked = (error: unknown): NamedBudget | undefined => {
  const failure = classifyThrown(error);
  return failure?.kind === "budget_exceeded" ? failure.budget : undefined;
};

const toVscodePart = (part: ResponsePart): vscode.LanguageModelResponsePart => {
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

const relay = async (chunks: AsyncIterable<ChatCompletionChunk>, progress: vscode.Progress<vscode.LanguageModelResponsePart>): Promise<Relayed> => {
  let facts = NO_STREAM_FACTS;
  const observed = observeChunks(chunks, (chunk) => {
    facts = observeChunk(facts, chunk);
  });
  try {
    for await (const part of responseParts(observed)) {
      progress.report(toVscodePart(part));
    }
    return { kind: "done", facts };
  } catch (error) {
    return { kind: "failed", facts, error };
  }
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
  private readonly inputsSubscription: Subscription;
  private lastSessionModels: readonly LiteLLMModel[] = [];
  private lastRejection: Rejection | undefined;
  readonly onDidChangeLanguageModelChatInformation = this.changeEmitter.event;

  constructor(private readonly deps: ProviderDeps) {
    this.inputsSubscription = deps.onDidChangeInputs((change) => {
      if (change === "signed_in") {
        this.lastRejection = undefined;
      }
      if (change !== "session_ended") {
        this.refresh();
      }
    });
  }

  refresh(): void {
    this.changeEmitter.fire();
  }

  dispose(): void {
    this.inputsSubscription.dispose();
    this.changeEmitter.dispose();
  }

  async provideLanguageModelChatInformation(
    options: vscode.PrepareLanguageModelChatModelOptions,
    token: vscode.CancellationToken,
  ): Promise<LiteLLMModel[]> {
    await this.deps.ready();
    const blocked = this.deps.connection().blocked;
    if (blocked !== undefined) {
      if (options.configuration === undefined && this.lastSessionModels.length > 0) {
        return [...this.lastSessionModels];
      }
      throw new Error(blocked);
    }
    if (options.configuration === undefined) {
      this.lastSessionModels = await this.sessionModels(token);
      return [...this.lastSessionModels];
    }
    const configured = gatewayConfigFrom(options.configuration);
    if (configured.kind === "unconfigured") {
      return [];
    }
    if (configured.kind !== "ok") {
      throw new Error(configurationProblem(configured));
    }
    const refusal = manualGroupRefusal(this.deps.connection());
    if (refusal !== undefined) {
      throw new Error(refusal);
    }
    const result = await withAbortSignal(token, (signal) => this.deps.gateway.listModelGroupsAsBefore(configured.config, signal));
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
    const connection = this.deps.connection();
    const called = await callWithSession(
      this.deps.sessions,
      root,
      (apiKey, mode): Promise<Listing> => {
        const refusal = signInModeRefusal(connection, mode);
        return refusal !== undefined
          ? Promise.resolve({ kind: "wrong_sign_in", message: refusal })
          : withAbortSignal(token, (signal) => this.deps.gateway.listModelGroups({ baseUrl: root, apiKey }, signal)).then(
              (result): Listing => ({ kind: "listed", result }),
            );
      },
      (listing) => listing.kind === "listed" && isExpiredListing(listing.result),
    );
    if (called.kind === "renewal_unavailable") {
      throw new Error(renewalUnavailableNotice(root).message);
    }
    if (called.kind === "signed_out") {
      if (called.renewalFailed) {
        this.noticeOnce(root, undefined, SIGNED_OUT_NOTICE);
      }
      return [];
    }
    if (called.value.kind === "wrong_sign_in") {
      this.noticeOnce(root, `wrong-sign-in:${called.apiKey}`, wrongSignInNotice(called.value.message));
      return [];
    }
    const rejection = sessionRejection(called.value.result);
    if (rejection !== undefined) {
      await this.rejectSession(root, { apiKey: called.apiKey, mode: called.mode }, rejection.reason);
      return [];
    }
    return modelsFrom(called.value.result, { kind: "session", gatewayRoot: root });
  }

  private openWith(config: GatewayConfig, body: ChatCompletionCreateParamsStreaming, signal: AbortSignal): Promise<GatewayOpening> {
    return this.deps.gateway.streamChatCompletion(config, body, signal).then(
      (stream): GatewayOpening => ({ kind: "opened", stream }),
      (error: unknown): GatewayOpening => ({ kind: "rejected", error }),
    );
  }

  private async respondAsBefore(
    gateway: GatewayConfig,
    params: ChatCompletionCreateParamsStreaming,
    progress: vscode.Progress<vscode.LanguageModelResponsePart>,
    signal: AbortSignal,
  ): Promise<void> {
    const refusal = manualGroupRefusal(this.deps.connection());
    if (refusal !== undefined) {
      throw new Error(refusal);
    }
    const opening = await this.openWith(gateway, params, signal);
    if (opening.kind === "rejected") {
      throw opening.error;
    }
    const relayed = await relay(opening.stream.chunks, progress);
    if (relayed.kind === "failed") {
      throw relayed.error;
    }
  }

  private async openSession(route: SessionRoute, params: ChatCompletionCreateParamsStreaming, signal: AbortSignal): Promise<OpenedStream> {
    const refusal = sessionRouteRefusal(this.deps.connection(), route.gatewayRoot);
    if (refusal !== undefined) {
      return { kind: "refused", message: refusal };
    }
    const sessionParams = { ...params, ...SESSION_REQUEST_EXTRAS };
    const connection = this.deps.connection();
    const called = await callWithSession(
      this.deps.sessions,
      route.gatewayRoot,
      (apiKey, mode): Promise<StreamOpening> => {
        const modeRefusal = signInModeRefusal(connection, mode);
        return modeRefusal !== undefined
          ? Promise.resolve({ kind: "wrong_sign_in", message: modeRefusal })
          : this.openWith({ baseUrl: route.gatewayRoot, apiKey }, mode === "sso" ? sessionParams : params, signal);
      },
      (opening) => opening.kind === "rejected" && isExpiredSession(classifyThrown(opening.error)),
    );
    if (called.kind !== "done") {
      return called;
    }
    return { ...called.value, credential: { apiKey: called.apiKey, mode: called.mode } };
  }

  private async respond(
    model: LiteLLMModel,
    params: ChatCompletionCreateParamsStreaming,
    progress: vscode.Progress<vscode.LanguageModelResponsePart>,
    signal: AbortSignal,
  ): Promise<void> {
    await this.deps.ready();
    const blocked = this.deps.connection().blocked;
    if (blocked !== undefined) {
      throw new Error(blocked);
    }
    if (model.route.kind === "manual") {
      return this.respondAsBefore(model.route.gateway, params, progress, signal);
    }
    const route = model.route;
    const opened = await this.openSession(route, params, signal);
    if (opened.kind !== "opened") {
      this.deps.onRequestFinished({
        model: model.id,
        answeredBy: undefined,
        answered: false,
        cost: undefined,
        blockedBy: opened.kind === "rejected" ? budgetThatBlocked(opened.error) : undefined,
      });
      throw await this.openingError(model, route, opened);
    }
    const { stream } = opened;
    const headerProblem = copilotFallbackIn(stream.fallbackErrors);
    if (headerProblem !== undefined) {
      this.deps.notifier.warning(fallbackWarning(model.id, headerProblem));
    }
    const seatMissing =
      headerProblem === undefined && stream.attemptedFallbacks > 0 && model.providers.includes(GITHUB_COPILOT_PROVIDER)
        ? hasUnconnectedCopilotSeat(this.deps.copilotApi(route.gatewayRoot))
        : Promise.resolve(false);
    const relayed = await relay(stream.chunks, progress);
    const answer = answerPricing({
      requested: model.id,
      served: relayed.facts.servedBy,
      fellBack: stream.attemptedFallbacks > 0,
      requestedPrices: model.prices,
      groupPrices: model.groupPrices,
    });
    this.deps.onRequestFinished({
      model: model.id,
      answeredBy: answer.answeredBy,
      answered: relayed.kind === "done",
      cost: relayed.kind === "done" && answer.prices !== undefined ? requestCost(relayed.facts.usage, answer.prices) : undefined,
      blockedBy: relayed.kind === "failed" ? budgetThatBlocked(relayed.error) : undefined,
    });
    const streamProblem = copilotProblemAmong(relayed.facts.fallbackErrors);
    if (headerProblem === undefined && !signal.aborted && (streamProblem !== undefined || (await seatMissing))) {
      this.deps.notifier.warning(fallbackWarning(model.id, streamProblem));
    }
    if (relayed.kind === "failed") {
      throw await this.thrownError(model, route, relayed.error, opened.credential);
    }
  }

  private async openingError(model: LiteLLMModel, route: SessionRoute, opened: Exclude<OpenedStream, { kind: "opened" }>): Promise<unknown> {
    switch (opened.kind) {
      case "refused":
        return new Error(opened.message);
      case "signed_out":
        return this.lastRejection?.root === route.gatewayRoot
          ? new Error(this.lastRejection.notice.message)
          : this.surface(model, { kind: "signed_out", cause: "no_credential", reason: undefined });
      case "renewal_unavailable":
        return this.surface(model, { kind: "renewal_unavailable", reason: opened.reason });
      case "wrong_sign_in":
        return new Error(this.noticeOnce(route.gatewayRoot, `wrong-sign-in:${opened.credential.apiKey}`, wrongSignInNotice(opened.message)).message);
      case "rejected":
        return this.thrownError(model, route, opened.error, opened.credential);
    }
  }

  private async thrownError(model: LiteLLMModel, route: SessionRoute, error: unknown, credential: UsedCredential): Promise<unknown> {
    const failure = classifyThrown(error);
    if (failure === undefined || failure.kind === "other") {
      return error;
    }
    if (failure.kind !== "signed_out") {
      return this.surface(model, failure);
    }
    if (failure.cause !== "auth_error") {
      return new Error((await this.rejectSession(route.gatewayRoot, credential, failure.reason)).message);
    }
    const probe = await this.probeCredential(route.gatewayRoot, credential.apiKey);
    switch (probe.kind) {
      case "accepted":
        return error;
      case "unreachable":
        return this.surface(model, { kind: "unreachable", reason: "the credential check could not reach the gateway" });
      case "rejected":
        return new Error((await this.rejectSession(route.gatewayRoot, credential, probe.reason ?? failure.reason)).message);
    }
  }

  private async probeCredential(root: string, apiKey: string): Promise<CredentialProbe> {
    const result = await this.deps.gateway.listModelGroups({ baseUrl: root, apiKey }, new AbortController().signal);
    if (result.kind === "unreachable") {
      return { kind: "unreachable" };
    }
    const rejection = sessionRejection(result);
    return rejection === undefined ? { kind: "accepted" } : { kind: "rejected", reason: rejection.reason };
  }

  private async rejectSession(root: string, credential: UsedCredential, reason: string | undefined): Promise<FailureNotice> {
    await this.deps.sessions.endSession(root, credential.apiKey);
    return this.noticeOnce(root, credential.apiKey, signedOutNotice(credential.mode, reason));
  }

  private noticeOnce(root: string, apiKey: string | undefined, notice: FailureNotice): FailureNotice {
    if (this.lastRejection?.root === root && this.lastRejection.apiKey === apiKey) {
      return this.lastRejection.notice;
    }
    this.lastRejection = { root, apiKey, notice };
    this.deps.notifier.error(notice);
    return notice;
  }

  private surface(model: LiteLLMModel, failure: GatewayFailure): Error {
    const notice = describeFailure(failure, { model: model.id, gateway: gatewayOf(model.route), ...this.deps.account() });
    if (notice.action !== undefined) {
      this.deps.notifier.error(notice);
    }
    return new Error(notice.message);
  }
}
