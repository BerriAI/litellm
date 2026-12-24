import { APIConnectionError, APIError, APIUserAbortError } from "openai";
import { summarizeErrorBody } from "./gateway";
import { describeNetworkError, isRecord, optionalString, parseJson } from "./http";
import { Commands } from "./ids";
import { formatUsd } from "./models";

export interface ErrorEnvelope {
  readonly message: string | undefined;
  readonly type: string | undefined;
  readonly detailOnly: boolean;
}

export type AccessScope = "team" | "key" | "user" | "org" | "project" | "other";

export type SignOutCause = "expired_key" | "auth_error" | "token_not_found_in_db" | "detail_only" | "no_credential";

export interface CopilotProblem {
  readonly credential: string;
  readonly rejected: boolean;
}

export type GatewayFailure =
  | { readonly kind: "signed_out"; readonly cause: SignOutCause; readonly reason: string | undefined }
  | { readonly kind: "copilot_not_connected"; readonly credential: string; readonly rejected: boolean }
  | { readonly kind: "budget_exceeded"; readonly spend: number | undefined; readonly maxBudget: number | undefined }
  | { readonly kind: "model_not_allowed"; readonly scope: AccessScope }
  | { readonly kind: "unreachable"; readonly reason: string }
  | { readonly kind: "renewal_unavailable"; readonly reason: string }
  | { readonly kind: "other"; readonly message: string };

export interface FixAction {
  readonly label: string;
  readonly command: string;
  readonly args?: readonly string[];
}

export interface FailureNotice {
  readonly message: string;
  readonly action: FixAction | undefined;
}

export interface Notifier {
  error(notice: FailureNotice): void;
  warning(notice: FailureNotice): void;
}

export interface FailureContext {
  readonly model: string;
  readonly gateway: string;
  readonly teamName: string | undefined;
  readonly budgetResetsAt: string | undefined;
}

const NOT_CONNECTED = /has not connected GitHub Copilot for '([^']*)'/;
const REJECTED_BY_GITHUB = /GitHub rejected the GitHub Copilot connection for credential '([^']*)'/;

const GATEWAY_AUTH_TYPES: ReadonlyMap<string, SignOutCause> = new Map([
  ["auth_error", "auth_error"],
  ["token_not_found_in_db", "token_not_found_in_db"],
]);

const BUDGET_NUMBERS = /Current cost:\s*([-+0-9.eE]+),\s*Max budget:\s*([-+0-9.eE]+)/;

const ACCESS_SCOPES: ReadonlyMap<string, AccessScope> = new Map([
  ["team_model_access_denied", "team"],
  ["key_model_access_denied", "key"],
  ["user_model_access_denied", "user"],
  ["org_model_access_denied", "org"],
  ["project_model_access_denied", "project"],
]);

export const copilotProblemIn = (message: string): CopilotProblem | undefined => {
  const rejected = REJECTED_BY_GITHUB.exec(message)?.[1];
  if (rejected !== undefined) {
    return { credential: rejected, rejected: true };
  }
  const notConnected = NOT_CONNECTED.exec(message)?.[1];
  return notConnected === undefined ? undefined : { credential: notConnected, rejected: false };
};

const finiteNumber = (text: string | undefined): number | undefined => {
  const value = text === undefined ? Number.NaN : Number(text);
  return Number.isFinite(value) ? value : undefined;
};

const budgetNumbers = (message: string): { readonly spend: number | undefined; readonly maxBudget: number | undefined } => {
  const match = BUDGET_NUMBERS.exec(message);
  return { spend: finiteNumber(match?.[1]), maxBudget: finiteNumber(match?.[2]) };
};

export const classifyFailure = (status: number | undefined, envelope: ErrorEnvelope, summary: string): GatewayFailure => {
  const message = envelope.message ?? summary;
  const copilot = copilotProblemIn(message);
  if (copilot !== undefined) {
    return { kind: "copilot_not_connected", ...copilot };
  }
  const type = envelope.type;
  if (type === "budget_exceeded") {
    return { kind: "budget_exceeded", ...budgetNumbers(message) };
  }
  if (type?.endsWith("_model_access_denied") === true) {
    return { kind: "model_not_allowed", scope: ACCESS_SCOPES.get(type) ?? "other" };
  }
  if (type === "expired_key") {
    return { kind: "signed_out", cause: "expired_key", reason: message };
  }
  const gatewayCause = type === undefined ? undefined : GATEWAY_AUTH_TYPES.get(type);
  if (status === 401 && gatewayCause !== undefined) {
    return { kind: "signed_out", cause: gatewayCause, reason: message };
  }
  if (status === 401 && envelope.detailOnly) {
    return { kind: "signed_out", cause: "detail_only", reason: message };
  }
  return { kind: "other", message: summary };
};

const NO_ENVELOPE: ErrorEnvelope = { message: undefined, type: undefined, detailOnly: false };

const isDetailOnly = (value: Record<string, unknown>): boolean =>
  "detail" in value && value.error === undefined && value.type === undefined && value.message === undefined;

export const envelopeFromBody = (body: string): ErrorEnvelope => {
  const parsed = parseJson(body);
  if (!isRecord(parsed)) {
    return NO_ENVELOPE;
  }
  if (isRecord(parsed.error)) {
    return { message: optionalString(parsed.error.message), type: optionalString(parsed.error.type), detailOnly: false };
  }
  return isDetailOnly(parsed) ? { message: optionalString(parsed.detail), type: undefined, detailOnly: true } : NO_ENVELOPE;
};

export const isExpiredKeyBody = (status: number, body: string): boolean => status === 401 && envelopeFromBody(body).type === "expired_key";

export const classifyHttpFailure = (status: number, body: string): GatewayFailure =>
  classifyFailure(status, envelopeFromBody(body), summarizeErrorBody(body));

const envelopeFromApiError = (error: APIError): ErrorEnvelope => {
  const body = error.error;
  if (!isRecord(body)) {
    return NO_ENVELOPE;
  }
  const detailOnly = isDetailOnly(body);
  return {
    message: optionalString(body.message) ?? (detailOnly ? optionalString(body.detail) : undefined),
    type: optionalString(body.type),
    detailOnly,
  };
};

export const classifyThrown = (error: unknown): GatewayFailure | undefined => {
  if (error instanceof APIUserAbortError) {
    return undefined;
  }
  if (error instanceof APIConnectionError) {
    return { kind: "unreachable", reason: describeNetworkError(error) };
  }
  if (error instanceof APIError) {
    return classifyFailure(error.status, envelopeFromApiError(error), error.message);
  }
  return undefined;
};

export const isExpiredSession = (failure: GatewayFailure | undefined): boolean =>
  failure?.kind === "signed_out" && failure.cause === "expired_key";

export const formatResetDate = (iso: string): string | undefined => {
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? undefined : date.toLocaleDateString("en-US", { month: "long", day: "numeric", timeZone: "UTC" });
};

const whoCannotUse = (scope: AccessScope, teamName: string | undefined): string => {
  switch (scope) {
    case "team":
      return teamName ?? "Your team";
    case "key":
      return "Your key";
    case "user":
      return "Your account";
    case "org":
      return "Your organization";
    case "project":
      return "Your project";
    case "other":
      return "You";
  }
};

const budgetMessage = (failure: Extract<GatewayFailure, { kind: "budget_exceeded" }>, resetsAt: string | undefined): string => {
  const used =
    failure.spend === undefined || failure.maxBudget === undefined
      ? "You have reached your LiteLLM budget"
      : `You have used ${formatUsd(failure.spend)} of ${formatUsd(failure.maxBudget)}`;
  const reset = resetsAt === undefined ? undefined : formatResetDate(resetsAt);
  return reset === undefined ? used : `${used}. Resets on ${reset}`;
};

export const SIGNED_OUT_NOTICE: FailureNotice = {
  message: "You were signed out of LiteLLM. Your chat is kept",
  action: { label: "Sign in again", command: Commands.signIn },
};

export const keyRejectedNotice = (reason: string | undefined): FailureNotice => ({
  message: reason === undefined ? "Your LiteLLM key was rejected" : `Your LiteLLM key was rejected: ${reason}`,
  action: { label: "Sign in again", command: Commands.signIn },
});

export const unreachableNotice = (gateway: string): FailureNotice => ({
  message: `Could not reach ${gateway}. Check your VPN. The request was not sent anywhere else`,
  action: { label: "Try again", command: Commands.retryGateway, args: [gateway] },
});

export const renewalUnavailableNotice = (gateway: string): FailureNotice => ({
  message: `Could not renew your LiteLLM sign-in with ${gateway} right now. You are still signed in, so check your VPN and try again`,
  action: { label: "Try again", command: Commands.retryGateway, args: [gateway] },
});

const CONNECT_ACTION: FixAction = { label: "Connect Copilot seat", command: Commands.connectCopilotSeat };

const reconnectAction = (credential: string): FixAction => ({
  label: "Reconnect Copilot seat",
  command: Commands.reconnectCopilotSeat,
  args: [credential],
});

export const describeFailure = (failure: GatewayFailure, context: FailureContext): FailureNotice => {
  switch (failure.kind) {
    case "signed_out":
      return SIGNED_OUT_NOTICE;
    case "copilot_not_connected":
      return failure.rejected
        ? {
            message: `${context.model} runs on a GitHub Copilot seat that GitHub no longer accepts`,
            action: reconnectAction(failure.credential),
          }
        : {
            message: `${context.model} runs on a GitHub Copilot seat that is not connected`,
            action: CONNECT_ACTION,
          };
    case "budget_exceeded":
      return {
        message: budgetMessage(failure, context.budgetResetsAt),
        action: { label: "View my usage", command: Commands.showBudget },
      };
    case "model_not_allowed":
      return {
        message: `${whoCannotUse(failure.scope, context.teamName)} cannot use ${context.model} on this gateway`,
        action: { label: "Pick a model", command: Commands.pickModel },
      };
    case "unreachable":
      return unreachableNotice(context.gateway);
    case "renewal_unavailable":
      return renewalUnavailableNotice(context.gateway);
    case "other":
      return { message: failure.message, action: undefined };
  }
};

const fallbackMessages = (header: string): readonly string[] => {
  const parsed = parseJson(header);
  return Array.isArray(parsed)
    ? parsed.map((entry: unknown) => (isRecord(entry) ? optionalString(entry.message) : undefined)).filter((message): message is string => message !== undefined)
    : [];
};

export const copilotProblemAmong = (messages: readonly string[]): CopilotProblem | undefined =>
  messages.map(copilotProblemIn).find((problem) => problem !== undefined);

export const copilotFallbackIn = (header: string | undefined): CopilotProblem | undefined =>
  header === undefined ? undefined : copilotProblemAmong(fallbackMessages(header));

export const fallbackWarning = (model: string, problem: CopilotProblem | undefined): FailureNotice =>
  problem?.rejected === true
    ? {
        message: `This answer came from a fallback model, not ${model}, because GitHub no longer accepts your GitHub Copilot seat`,
        action: reconnectAction(problem.credential),
      }
    : {
        message: `This answer came from a fallback model, not ${model}, because your GitHub Copilot seat is not connected`,
        action: CONNECT_ACTION,
      };
