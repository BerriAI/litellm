import { classifyHttpFailure, isExpiredKeyBody, type GatewayFailure } from "./failures";
import { sendRequest, type HttpRequest, type HttpResult } from "./http";
import { callWithSession, type SessionAccess } from "./session";

export type ApiResult<T> =
  | { readonly kind: "ok"; readonly value: T }
  | { readonly kind: "failed"; readonly failure: GatewayFailure; readonly status: number | undefined };

export const SIGNED_OUT_FAILURE: ApiResult<never> = { kind: "failed", failure: { kind: "signed_out", cause: "no_credential", reason: undefined }, status: undefined };

const isExpiredKeyResponse = (result: HttpResult): boolean => result.kind === "http_error" && isExpiredKeyBody(result.status, result.body);

export const toApiResult = (result: HttpResult): ApiResult<unknown> => {
  switch (result.kind) {
    case "ok":
      return { kind: "ok", value: result.body };
    case "http_error":
      return { kind: "failed", failure: classifyHttpFailure(result.status, result.body), status: result.status };
    case "redirected":
      return {
        kind: "failed",
        failure: { kind: "other", message: `The gateway redirected to ${result.location ?? "another address"}` },
        status: result.status,
      };
    case "invalid_json":
      return { kind: "failed", failure: { kind: "other", message: "The gateway answered with a body that is not JSON" }, status: result.status };
    case "unreachable":
      return { kind: "failed", failure: { kind: "unreachable", reason: result.reason }, status: undefined };
  }
};

export const gatewayCall = async (
  fetchImpl: typeof fetch,
  sessions: SessionAccess,
  root: string,
  request: (apiKey: string) => HttpRequest,
): Promise<ApiResult<unknown>> => {
  const called = await callWithSession(sessions, root, (apiKey) => sendRequest(fetchImpl, request(apiKey)), isExpiredKeyResponse);
  switch (called.kind) {
    case "signed_out":
      return SIGNED_OUT_FAILURE;
    case "renewal_unavailable":
      return { kind: "failed", failure: { kind: "renewal_unavailable", reason: called.reason }, status: undefined };
    case "wrong_sign_in":
      return { kind: "failed", failure: { kind: "wrong_sign_in", message: called.message }, status: undefined };
    case "done":
      return toApiResult(called.value);
  }
};

export const mapApi = <T, U>(result: ApiResult<T>, parse: (value: T) => U | undefined, what: string): ApiResult<U> => {
  if (result.kind === "failed") {
    return result;
  }
  const parsed = parse(result.value);
  return parsed === undefined
    ? { kind: "failed", failure: { kind: "other", message: `The gateway returned an unexpected ${what} response` }, status: undefined }
    : { kind: "ok", value: parsed };
};
