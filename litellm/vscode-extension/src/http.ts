import packageJson from "../package.json";

export const USER_AGENT = `litellm-vscode/${packageJson.version}`;
export const HTTP_TIMEOUT_MS = 15_000;

export type HttpResult =
  | { readonly kind: "ok"; readonly status: number; readonly body: unknown }
  | { readonly kind: "http_error"; readonly status: number; readonly body: string }
  | { readonly kind: "redirected"; readonly status: number; readonly location: string | undefined }
  | { readonly kind: "invalid_json"; readonly status: number }
  | { readonly kind: "unreachable"; readonly reason: string };

export type HttpRequest =
  | { readonly method: "GET" | "DELETE"; readonly url: string; readonly bearer?: string; readonly signal?: AbortSignal }
  | {
      readonly method: "POST";
      readonly url: string;
      readonly bearer?: string;
      readonly body: { readonly form: Readonly<Record<string, string>> } | { readonly json: unknown };
      readonly signal?: AbortSignal;
    };

export const isRecord = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null;

export const optionalString = (value: unknown): string | undefined =>
  typeof value === "string" && value !== "" ? value : undefined;

export const optionalNumber = (value: unknown): number | undefined =>
  typeof value === "number" && Number.isFinite(value) ? value : undefined;

export const parseJson = (text: string): unknown => {
  try {
    return JSON.parse(text);
  } catch {
    return undefined;
  }
};

const causeOf = (error: unknown): unknown => (error instanceof Error ? error.cause : undefined);

export const describeNetworkError = (error: unknown): string => {
  const cause = causeOf(error);
  if (isRecord(cause) && typeof cause.code === "string") {
    return cause.code;
  }
  if (cause instanceof Error) {
    return cause.message;
  }
  return error instanceof Error ? error.message : String(error);
};

const headersFor = (request: HttpRequest): Record<string, string> => ({
  "User-Agent": USER_AGENT,
  Accept: "application/json",
  ...(request.bearer === undefined ? {} : { Authorization: `Bearer ${request.bearer}` }),
  ...(request.method === "POST" && "json" in request.body ? { "Content-Type": "application/json" } : {}),
});

const bodyFor = (request: HttpRequest): string | URLSearchParams | undefined => {
  if (request.method !== "POST") {
    return undefined;
  }
  return "form" in request.body ? new URLSearchParams(request.body.form) : JSON.stringify(request.body.json);
};

const parseResponseJson = (text: string): { readonly parsed: true; readonly value: unknown } | { readonly parsed: false } => {
  try {
    return { parsed: true, value: JSON.parse(text) };
  } catch {
    return { parsed: false };
  }
};

const receive = async (fetchImpl: typeof fetch, request: HttpRequest, signal: AbortSignal): Promise<HttpResult> => {
  const response = await fetchImpl(request.url, {
    method: request.method,
    headers: headersFor(request),
    body: bodyFor(request),
    redirect: request.method === "GET" ? "follow" : "manual",
    signal,
  });
  if (response.status >= 300 && response.status < 400) {
    return { kind: "redirected", status: response.status, location: response.headers.get("location") ?? undefined };
  }
  const text = await response.text();
  if (!response.ok) {
    return { kind: "http_error", status: response.status, body: text };
  }
  const json = parseResponseJson(text);
  return json.parsed ? { kind: "ok", status: response.status, body: json.value } : { kind: "invalid_json", status: response.status };
};

export const sendRequest = async (fetchImpl: typeof fetch, request: HttpRequest, timeoutMs: number = HTTP_TIMEOUT_MS): Promise<HttpResult> => {
  const timeout = AbortSignal.timeout(timeoutMs);
  const signal = request.signal === undefined ? timeout : AbortSignal.any([request.signal, timeout]);
  try {
    return await receive(fetchImpl, request, signal);
  } catch (error) {
    if (request.signal?.aborted === true) {
      throw error;
    }
    return { kind: "unreachable", reason: timeout.aborted ? `no answer within ${timeoutMs / 1000} seconds` : describeNetworkError(error) };
  }
};
