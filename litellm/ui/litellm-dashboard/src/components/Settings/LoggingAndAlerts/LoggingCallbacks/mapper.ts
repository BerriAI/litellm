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
  general_settings: Pick<NonNullable<ConfigPayload["general_settings"]>, "alert_to_webhook_url"> & {
    alert_types?: AlertType[];
  };
};

export const slackToPayload = (
  { activeAlerts, ...webhookUrls }: SlackFormValues,
  alertTypes: AlertType[],
  previousAlerts: readonly AlertType[],
  inherited: { saved?: Readonly<Record<string, string | string[]>> | null; fallback?: string | null } = {},
): SlackPayload => ({
  general_settings: {
    alert_to_webhook_url: Object.fromEntries([
      // A save replaces every webhook, so what is stored for an agent change alert goes back even when its row is hidden.
      ...Object.entries(inherited.saved ?? {}).filter(([key]) => key.startsWith("agent_change_")),
      ...alertTypes.flatMap((key) => {
        const value = webhookUrls[key] ?? "";
        // An untouched agent change input only shows what is inherited or saved. Writing that text would pin the
        // default URL to the alert, or turn a saved list into one string.
        const shown = String(inherited.saved?.[key] || inherited.fallback || "");
        return key.startsWith("agent_change_") && value === shown ? [] : [[key, value]];
      }),
    ]),
    ...(previousAlerts.length === activeAlerts.length && activeAlerts.every((key) => previousAlerts.includes(key))
      ? {}
      : { alert_types: activeAlerts }),
  },
});
