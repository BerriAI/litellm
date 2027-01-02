import OpenAI from "openai";
import type { ChatCompletionChunk, ChatCompletionCreateParamsStreaming } from "openai/resources/chat/completions";
import { HTTP_TIMEOUT_MS, USER_AGENT, isRecord, sendRequest } from "./http";
import { parseModelGroups, type ConfigurationValues, type ModelGroupInfo } from "./models";

export { USER_AGENT } from "./http";

export interface GatewayConfig {
  readonly baseUrl: string;
  readonly apiKey: string;
}

export type GatewayConfigResult =
  | { readonly kind: "ok"; readonly config: GatewayConfig }
  | { readonly kind: "unconfigured" }
  | { readonly kind: "missing_fields"; readonly fields: readonly string[] }
  | { readonly kind: "invalid_url"; readonly baseUrl: string };

export type ModelGroupsResult =
  | { readonly kind: "ok"; readonly groups: readonly ModelGroupInfo[] }
  | { readonly kind: "http_error"; readonly status: number; readonly body: string }
  | { readonly kind: "invalid_response"; readonly reason: string }
  | { readonly kind: "unreachable"; readonly reason: string };

export interface ChatStream {
  readonly chunks: AsyncIterable<ChatCompletionChunk>;
  readonly fallbackErrors: string | undefined;
  readonly attemptedFallbacks: number;
}

export interface GatewayClient {
  listModelGroups(config: GatewayConfig, signal: AbortSignal): Promise<ModelGroupsResult>;
  listModelGroupsAsBefore(config: GatewayConfig, signal: AbortSignal): Promise<ModelGroupsResult>;
  streamChatCompletion(config: GatewayConfig, params: ChatCompletionCreateParamsStreaming, signal: AbortSignal): Promise<ChatStream>;
}

export const ERROR_SUMMARY_LIMIT = 200;
export const FALLBACK_ERRORS_HEADER = "x-litellm-fallback-errors";
export const ATTEMPTED_FALLBACKS_HEADER = "x-litellm-attempted-fallbacks";

export const attemptedFallbacksIn = (header: string | null): number => {
  const count = header === null ? Number.NaN : Number(header);
  return Number.isInteger(count) && count > 0 ? count : 0;
};

const GATEWAY_PROTOCOLS: ReadonlySet<string> = new Set(["http:", "https:"]);

const parsesAsHttpUrl = (value: string): boolean => {
  try {
    return GATEWAY_PROTOCOLS.has(new URL(value).protocol);
  } catch {
    return false;
  }
};

export const gatewayRoot = (baseUrl: string): string | undefined => {
  const root = baseUrl.trim().replace(/\/+$/, "").replace(/\/v1$/, "");
  return parsesAsHttpUrl(root) ? root : undefined;
};

const nonEmptyString = (value: unknown): string | undefined =>
  typeof value === "string" && value.trim() !== "" ? value.trim() : undefined;

export const gatewayConfigFrom = (configuration: ConfigurationValues | undefined): GatewayConfigResult => {
  if (configuration === undefined) {
    return { kind: "unconfigured" };
  }
  const baseUrl = nonEmptyString(configuration.baseUrl);
  const apiKey = nonEmptyString(configuration.apiKey);
  if (baseUrl === undefined || apiKey === undefined) {
    const fields = [...(baseUrl === undefined ? ["Gateway URL"] : []), ...(apiKey === undefined ? ["API key"] : [])];
    return { kind: "missing_fields", fields };
  }
  const root = gatewayRoot(baseUrl);
  return root === undefined ? { kind: "invalid_url", baseUrl } : { kind: "ok", config: { baseUrl: root, apiKey } };
};

const canonicalGateway = (root: string): string => {
  const url = new URL(root);
  return `${url.origin}${url.pathname.replace(/\/+$/, "")}`;
};

export const sameGateway = (left: string, right: string): boolean => {
  const leftRoot = gatewayRoot(left);
  const rightRoot = gatewayRoot(right);
  return leftRoot !== undefined && rightRoot !== undefined && canonicalGateway(leftRoot) === canonicalGateway(rightRoot);
};

export const modelGroupInfoUrl = (root: string): string => `${root}/model_group/info`;

export const openAiBaseUrl = (root: string): string => `${root}/v1`;

const errorMessageIn = (body: string): string | undefined => {
  try {
    const parsed: unknown = JSON.parse(body);
    if (!isRecord(parsed)) {
      return undefined;
    }
    if (isRecord(parsed.error) && typeof parsed.error.message === "string") {
      return parsed.error.message;
    }
    return typeof parsed.detail === "string" ? parsed.detail : undefined;
  } catch {
    return undefined;
  }
};

export const summarizeErrorBody = (body: string): string => {
  const message = (errorMessageIn(body) ?? body).replace(/\s+/g, " ").trim();
  return message.length > ERROR_SUMMARY_LIMIT ? `${message.slice(0, ERROR_SUMMARY_LIMIT)}...` : message;
};

export const createGatewayClient = (fetchImpl: typeof fetch = fetch, sessionTimeoutMs: number = HTTP_TIMEOUT_MS): GatewayClient => ({
  async listModelGroupsAsBefore(config, signal) {
    const response = await fetchImpl(modelGroupInfoUrl(config.baseUrl), {
      headers: { Authorization: `Bearer ${config.apiKey}`, "User-Agent": USER_AGENT },
      signal,
    });
    if (!response.ok) {
      return { kind: "http_error", status: response.status, body: await response.text() };
    }
    const parsed = parseModelGroups(await response.json());
    return parsed.kind === "ok" ? parsed : { kind: "invalid_response", reason: parsed.reason };
  },
  async listModelGroups(config, signal) {
    const result = await sendRequest(
      fetchImpl,
      { method: "GET", url: modelGroupInfoUrl(config.baseUrl), bearer: config.apiKey, signal },
      sessionTimeoutMs,
    );
    switch (result.kind) {
      case "ok": {
        const parsed = parseModelGroups(result.body);
        return parsed.kind === "ok" ? parsed : { kind: "invalid_response", reason: parsed.reason };
      }
      case "http_error":
        return result;
      case "redirected":
        return { kind: "invalid_response", reason: `redirected to ${result.location ?? "another address"}` };
      case "invalid_json":
        return { kind: "invalid_response", reason: "response is not JSON" };
      case "unreachable":
        return result;
    }
  },
  async streamChatCompletion(config, params, signal) {
    const client = new OpenAI({
      apiKey: config.apiKey,
      baseURL: openAiBaseUrl(config.baseUrl),
      defaultHeaders: { "User-Agent": USER_AGENT },
      fetch: fetchImpl,
      maxRetries: 0,
    });
    const { data, response } = await client.chat.completions.create(params, { signal }).withResponse();
    return {
      chunks: data,
      fallbackErrors: response.headers.get(FALLBACK_ERRORS_HEADER) ?? undefined,
      attemptedFallbacks: attemptedFallbacksIn(response.headers.get(ATTEMPTED_FALLBACKS_HEADER)),
    };
  },
});
