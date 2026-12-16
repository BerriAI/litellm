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
  general_settings: { alert_to_webhook_url?: Record<string, string>; alert_types?: AlertType[] };
};

type SavedSlackAlerting = {
  alertTypes: readonly AlertType[];
  webhooks: Readonly<Record<string, string>>;
  catchAllWebhook: string;
};

const sameAlertTypes = (left: readonly AlertType[], right: readonly AlertType[]): boolean => {
  const leftSet = new Set(left);
  const rightSet = new Set(right);
  return leftSet.size === rightSet.size && left.every((alert) => rightSet.has(alert));
};

const changedWebhooks = (
  webhookUrls: Omit<SlackFormValues, "activeAlerts">,
  rows: readonly AlertType[],
  { webhooks, catchAllWebhook }: SavedSlackAlerting,
): Record<string, string> | undefined => {
  const typed = (key: AlertType): string => {
    const url = webhookUrls[key];
    return typeof url === "string" && url !== catchAllWebhook ? url : "";
  };
  if (rows.every((key) => typed(key) === (webhooks[key] ?? ""))) {
    return undefined;
  }
  return {
    ...webhooks,
    ...Object.fromEntries(rows.filter((key) => typed(key) !== "" || key in webhooks).map((key) => [key, typed(key)])),
  };
};

export const slackToPayload = (
  { activeAlerts, ...webhookUrls }: SlackFormValues,
  rows: readonly AlertType[],
  saved: SavedSlackAlerting,
): SlackPayload => {
  const webhooks = changedWebhooks(webhookUrls, rows, saved);
  return {
    general_settings: {
      ...(webhooks === undefined ? {} : { alert_to_webhook_url: webhooks }),
      ...(sameAlertTypes(activeAlerts, saved.alertTypes) ? {} : { alert_types: activeAlerts }),
    },
  };
};
