import { z } from "zod";
import { getGatewayBaseUrl, getGlobalLitellmHeaderName, getProxyBaseUrl } from "@/components/networking";
import { withRequiredHeaders } from "@/components/llm_calls/request_headers";
import { createApiClient } from "@/lib/http/client";
import { isDecisionEntry } from "@/lib/decisionModels";
import {
  systemOneResponseSchema,
  type PlaygroundRequest,
  type SystemOneResponse,
} from "../components/systemOneUI/lib/schemas";
import {
  openAIDecisionsResponseSchema,
  type OpenAIDecisionsRequest,
  type OpenAIDecisionsResponse,
} from "../components/systemOneUI/lib/openAIDecisions";

export interface DecisionResult<T> {
  response: T;
  latencyMs: number;
}

export type SystemOneResult = DecisionResult<SystemOneResponse>;
export type OpenAIDecisionsResult = DecisionResult<OpenAIDecisionsResponse>;
export type PlaygroundDecisionRequest =
  | { endpoint: "/v1/systemone"; payload: PlaygroundRequest }
  | { endpoint: "/v1/decisions"; payload: OpenAIDecisionsRequest };

export interface DecisionModelInfo {
  model_group: string;
  providers: string[];
  supports_vision: boolean;
  supports_audio_input: boolean;
  supports_video_input: boolean;
}

const modelGroupEntryShape = {
  model_group: z.string(),
  mode: z.string().nullish(),
  supported_endpoints: z.array(z.string()).nullish(),
  providers: z.array(z.string()).nullish(),
  supports_vision: z.boolean().nullish(),
  supports_audio_input: z.boolean().nullish(),
  supports_video_input: z.boolean().nullish(),
};
const modelGroupInfoSchema = z.object({
  data: z.array(z.object(modelGroupEntryShape)),
});

function proxyClient(customBaseUrl?: string, getDefaultBaseUrl: () => string = getProxyBaseUrl) {
  const proxyBaseUrl = customBaseUrl || getDefaultBaseUrl();
  const normalizedBaseUrl = proxyBaseUrl.endsWith("/") ? proxyBaseUrl.slice(0, -1) : proxyBaseUrl;
  return createApiClient({ getBaseUrl: () => normalizedBaseUrl });
}

function authHeaders(accessToken: string): Record<string, string> {
  return withRequiredHeaders(
    {},
    {
      "Content-Type": "application/json",
      [getGlobalLitellmHeaderName()]: `Bearer ${accessToken}`,
    },
  );
}

export async function fetchDecisionModelCatalog(
  accessToken: string,
  customBaseUrl?: string,
  signal?: AbortSignal,
): Promise<DecisionModelInfo[]> {
  const body = await proxyClient(customBaseUrl).get<unknown>("/model_group/info", {
    headers: authHeaders(accessToken),
    signal,
  });
  return modelGroupInfoSchema
    .parse(body)
    .data.filter(isDecisionEntry)
    .map((group) => ({
      model_group: group.model_group,
      providers: group.providers ?? [],
      supports_vision: group.supports_vision ?? false,
      supports_audio_input: group.supports_audio_input ?? false,
      supports_video_input: group.supports_video_input ?? false,
    }))
    .sort((a, b) => a.model_group.localeCompare(b.model_group));
}

export async function fetchDecisionModels(
  accessToken: string,
  customBaseUrl?: string,
  signal?: AbortSignal,
): Promise<string[]> {
  const catalog = await fetchDecisionModelCatalog(accessToken, customBaseUrl, signal);
  return catalog.map((group) => group.model_group);
}

async function sendDecisionRequest<T>(
  request: { endpoint: PlaygroundDecisionRequest["endpoint"]; payload: object; schema: z.ZodType<T> },
  accessToken: string,
  customBaseUrl?: string,
  signal?: AbortSignal,
): Promise<DecisionResult<T>> {
  const startedAt = performance.now();
  const body = await proxyClient(customBaseUrl, getGatewayBaseUrl).post<unknown>(request.endpoint, {
    body: request.payload,
    headers: authHeaders(accessToken),
    signal,
  });
  const parsed = request.schema.safeParse(body);
  if (!parsed.success) {
    throw new Error(`${request.endpoint} response has an invalid shape.`);
  }
  return { response: parsed.data, latencyMs: performance.now() - startedAt };
}

export function makeSystemOneRequest(
  payload: PlaygroundRequest,
  accessToken: string,
  customBaseUrl?: string,
  { signal }: { signal?: AbortSignal } = {},
): Promise<SystemOneResult> {
  return sendDecisionRequest(
    { endpoint: "/v1/systemone", payload, schema: systemOneResponseSchema },
    accessToken,
    customBaseUrl,
    signal,
  );
}

export function makePlaygroundDecisionRequest(
  request: PlaygroundDecisionRequest,
  accessToken: string,
  customBaseUrl?: string,
  { signal }: { signal?: AbortSignal } = {},
): Promise<SystemOneResult | OpenAIDecisionsResult> {
  if (request.endpoint === "/v1/systemone") {
    return makeSystemOneRequest(request.payload, accessToken, customBaseUrl, { signal });
  }
  return sendDecisionRequest({ ...request, schema: openAIDecisionsResponseSchema }, accessToken, customBaseUrl, signal);
}
