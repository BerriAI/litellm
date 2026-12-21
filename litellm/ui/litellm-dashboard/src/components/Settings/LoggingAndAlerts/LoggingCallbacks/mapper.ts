import type { components } from "@/lib/http/schema";

import type { AlertType, CallbackFormValues, SlackFormValues } from "./schema";

type ConfigPayload = components["schemas"]["ConfigYAML"];

export const callbackToForm = (
  name: string,
  variables: Record<string, unknown>,
  params: string[],
  config: { dynamic_params?: Record<string, { type?: string; default?: unknown }> } | undefined,
): CallbackFormValues => ({
  ...Object.fromEntries(
    Object.entries(variables).flatMap(([key, value]) => {
      const fieldName = params.find((param) => param.toUpperCase() === key.toUpperCase()) ?? key;
      const param = config?.dynamic_params?.[fieldName];
      if (value == null && (param?.type === "select" || param?.default !== undefined)) {
        return [];
      }
      return [[fieldName, value ?? ""]];
    }),
  ),
  callback: name,
});

export const callbackToPayload = (formValues: CallbackFormValues, callbackName: string): ConfigPayload => ({
  environment_variables: Object.fromEntries(Object.entries(formValues).filter(([, value]) => value !== undefined)),
  litellm_settings: {
    success_callback: [callbackName],
  },
});

type SlackPayload = {
  general_settings: Pick<NonNullable<ConfigPayload["general_settings"]>, "alert_to_webhook_url" | "alert_types">;
};

export const slackToPayload = (
  { activeAlerts, ...webhookUrls }: SlackFormValues,
  alertTypes: AlertType[],
  {
    saved = {},
    fallback = "",
    previousAlerts,
  }: {
    saved?: Readonly<Record<string, string | string[]>>;
    fallback?: string;
    previousAlerts: readonly AlertType[];
  },
): SlackPayload => ({
  general_settings: {
    alert_to_webhook_url: Object.fromEntries(
      alertTypes.flatMap((key) => {
        const value = webhookUrls[key] ?? "";
        if (!key.startsWith("agent_change_") || value !== String(saved?.[key] || fallback)) return [[key, value]];
        return saved?.[key] === undefined ? [] : [[key, saved[key]]];
      }),
    ),
    ...(previousAlerts.length === activeAlerts.length && activeAlerts.every((key) => previousAlerts.includes(key))
      ? {}
      : { alert_types: activeAlerts }),
  },
});
