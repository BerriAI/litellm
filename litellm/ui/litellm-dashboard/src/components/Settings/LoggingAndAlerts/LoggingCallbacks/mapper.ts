import type { components } from "@/lib/http/schema";

import type { AlertType, CallbackFormValues, SlackFormValues } from "./schema";
import type { SlackWebhook } from "./types";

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
  general_settings: {
    alerting?: string[];
    alert_to_webhook_url?: Record<string, SlackWebhook>;
    alert_types?: AlertType[];
  };
};

export type SavedSlackAlerting = {
  alertTypes: readonly AlertType[];
  webhooks: Readonly<Record<string, SlackWebhook>>;
  catchAllWebhook: string;
  destinations: readonly string[];
  destinationsSetInConfig: boolean;
};

export const webhookText = (webhook: unknown): string => {
  if (typeof webhook === "string") {
    return webhook;
  }
  return Array.isArray(webhook) ? webhook.filter((url: unknown) => typeof url === "string").join(", ") : "";
};

const splitBeforeQuery = (text: string): string[] => {
  const queryStart = text.includes("?") ? text.indexOf("?") : text.length;
  const parts = text.slice(0, queryStart).split(/,(?=https?:\/\/|os\.environ\/)/);
  return [...parts.slice(0, -1), parts[parts.length - 1] + text.slice(queryStart)];
};

const toWebhook = (text: string): SlackWebhook => {
  const urls = text
    .replace(/(?<![\s,])[\s,]+$/, "")
    .split(/,\s+(?=https?:\/\/|os\.environ\/)/)
    .flatMap(splitBeforeQuery)
    .map((url) => url.trim());
  return urls.length > 1 ? urls : urls[0];
};

const sameWebhook = (text: string, saved: unknown): boolean =>
  Array.isArray(saved) ? webhookText(toWebhook(text)) === webhookText(saved) : text === webhookText(saved);

const sameAlertTypes = (left: readonly AlertType[], right: readonly AlertType[]): boolean => {
  const leftSet = new Set(left);
  const rightSet = new Set(right);
  return leftSet.size === rightSet.size && left.every((alert) => rightSet.has(alert));
};

const changedWebhooks = (
  webhookUrls: Omit<SlackFormValues, "activeAlerts">,
  rows: readonly AlertType[],
  { webhooks, catchAllWebhook }: SavedSlackAlerting,
): Record<string, SlackWebhook> | undefined => {
  const typed = (key: AlertType): string => {
    const url = webhookUrls[key];
    return typeof url === "string" && url !== catchAllWebhook ? url : "";
  };
  const changed = rows.filter((key) => !sameWebhook(typed(key), webhooks[key]));
  if (changed.length === 0) {
    return undefined;
  }
  return { ...webhooks, ...Object.fromEntries(changed.map((key) => [key, toWebhook(typed(key))])) };
};

export const slackToPayload = (
  { activeAlerts, ...webhookUrls }: SlackFormValues,
  rows: readonly AlertType[],
  saved: SavedSlackAlerting,
): SlackPayload => {
  const webhooks = changedWebhooks(webhookUrls, rows, saved);
  return {
    general_settings: {
      ...(saved.destinations.length === 0 && !saved.destinationsSetInConfig ? { alerting: ["slack"] } : {}),
      ...(webhooks === undefined ? {} : { alert_to_webhook_url: webhooks }),
      ...(sameAlertTypes(activeAlerts, saved.alertTypes) ? {} : { alert_types: activeAlerts }),
    },
  };
};
