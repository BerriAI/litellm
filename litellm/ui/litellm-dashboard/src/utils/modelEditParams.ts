import { isFormPricingParam } from "@/components/model-edit/customPricing";
import { isMaskedSecret } from "./maskedSecretUtils";

const FORM_PARAMS = new Set([
  "api_base",
  "custom_llm_provider",
  "organization",
  "tpm",
  "rpm",
  "max_retries",
  "timeout",
  "stream_timeout",
  "keepalive_timeout",
  "model",
  "litellm_credential_name",
  "upstream_proxy",
  "cache_control_injection_points",
  "vector_store_ids",
  "guardrails",
  "tags",
]);

export const editableModelExtraParams = (params: Record<string, unknown>): Record<string, unknown> =>
  Object.fromEntries(
    Object.entries(params).filter(
      ([key, value]) => !FORM_PARAMS.has(key) && !isFormPricingParam(key) && !isMaskedSecret(value),
    ),
  );

export const parseModelExtraParams = (value: string | undefined): Record<string, unknown> | null => {
  try {
    const parsed: unknown = JSON.parse(value?.trim() || "{}");
    return parsed !== null && typeof parsed === "object" && !Array.isArray(parsed)
      ? (parsed as Record<string, unknown>)
      : null;
  } catch {
    return null;
  }
};
