import type { FieldPath, FieldValues, UseFormReturn } from "react-hook-form";
import { ApiError, extractProxyErrorMessage, unwrapProxyErrorMessage } from "@/lib/http/client";

export type ServerFieldResolver<TFieldValues extends FieldValues> =
  | Readonly<Record<string, FieldPath<TFieldValues>>>
  | ((serverPath: string) => FieldPath<TFieldValues> | undefined);

export interface ApplyServerErrorsOptions<TFieldValues extends FieldValues> {
  fieldMap?: ServerFieldResolver<TFieldValues>;
  fallbackMessage?: string;
}

export interface ApplyServerErrorsResult<TFieldValues extends FieldValues = FieldValues> {
  fieldErrorCount: number;
  mappedFields: FieldPath<TFieldValues>[];
  rootError: string | null;
}

interface ValidationDetailItem {
  loc?: unknown;
  msg?: unknown;
}

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null;

const resolveField = <TFieldValues extends FieldValues>(
  serverPath: string,
  fieldMap?: ServerFieldResolver<TFieldValues>,
): FieldPath<TFieldValues> | undefined => {
  if (!fieldMap) return undefined;
  return typeof fieldMap === "function" ? fieldMap(serverPath) : fieldMap[serverPath];
};

const normalizeLocPath = (loc: unknown): string | null => {
  if (!Array.isArray(loc) || loc.length === 0) return null;
  const parts = loc.map(String);
  const trimmed = parts[0] === "body" || parts[0] === "query" || parts[0] === "path" ? parts.slice(1) : parts;
  return trimmed.length > 0 ? trimmed.join(".") : null;
};

const extractProxyErrorObject = (body: Record<string, unknown>): Record<string, unknown> | null => {
  if (isRecord(body.error)) return body.error;
  if (isRecord(body.detail) && !Array.isArray(body.detail) && isRecord(body.detail.error)) {
    return body.detail.error;
  }
  return null;
};

const extractProxyErrorParam = (body: Record<string, unknown>): { param: string; message?: string } | null => {
  const errorObj = extractProxyErrorObject(body);
  if (!errorObj || typeof errorObj.param !== "string") return null;
  const param = errorObj.param.trim();
  if (!param) return null;
  const message = typeof errorObj.message === "string" ? unwrapProxyErrorMessage(errorObj.message) : undefined;
  return { param, message };
};

const applyValidationDetails = <
  TFieldValues extends FieldValues,
  TContext,
  TTransformedValues extends FieldValues,
>(
  details: ValidationDetailItem[],
  form: UseFormReturn<TFieldValues, TContext, TTransformedValues>,
  fieldMap?: ServerFieldResolver<TFieldValues>,
): ApplyServerErrorsResult<TFieldValues> => {
  const mappedFields: FieldPath<TFieldValues>[] = [];
  const unmapped: string[] = [];

  for (const item of details) {
    const msg = typeof item?.msg === "string" ? unwrapProxyErrorMessage(item.msg) : "";
    if (!msg) continue;
    const serverPath = normalizeLocPath(item?.loc);
    const mappedField = serverPath ? resolveField(serverPath, fieldMap) : undefined;
    if (mappedField) {
      form.setError(mappedField, { type: "server", message: msg });
      mappedFields.push(mappedField);
    } else {
      unmapped.push(serverPath ? `${serverPath}: ${msg}` : msg);
    }
  }

  if (mappedFields.length > 0) {
    form.setFocus(mappedFields[0]);
  }

  if (unmapped.length > 0) {
    const rootError = unmapped.join("; ");
    form.setError("root.serverError", { type: "server", message: rootError });
    return { fieldErrorCount: mappedFields.length, mappedFields, rootError };
  }

  return { fieldErrorCount: mappedFields.length, mappedFields, rootError: null };
};

export function applyServerErrors<
  TFieldValues extends FieldValues,
  TContext = unknown,
  TTransformedValues extends FieldValues = TFieldValues,
>(
  error: unknown,
  form: UseFormReturn<TFieldValues, TContext, TTransformedValues>,
  options: ApplyServerErrorsOptions<TFieldValues> = {},
): ApplyServerErrorsResult<TFieldValues> {
  const { fieldMap, fallbackMessage = "Request failed" } = options;

  if (error instanceof ApiError && isRecord(error.body)) {
    const body = error.body;

    if (Array.isArray(body.detail)) {
      const detailResult = applyValidationDetails(body.detail as ValidationDetailItem[], form, fieldMap);
      if (detailResult.fieldErrorCount > 0 || detailResult.rootError !== null) {
        return detailResult;
      }
    }

    const proxyParam = extractProxyErrorParam(body);
    const mappedField = proxyParam ? resolveField(proxyParam.param, fieldMap) : undefined;
    if (proxyParam && mappedField) {
      const message = proxyParam.message || extractProxyErrorMessage(error) || fallbackMessage;
      form.setError(mappedField, { type: "server", message });
      form.setFocus(mappedField);
      return { fieldErrorCount: 1, mappedFields: [mappedField], rootError: null };
    }
  }

  const rootError = extractProxyErrorMessage(error).trim() || fallbackMessage;
  form.setError("root.serverError", { type: "server", message: rootError });
  return { fieldErrorCount: 0, mappedFields: [], rootError };
}
