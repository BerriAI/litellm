import type { components, operations } from "@/lib/http/schema";
import i18n from "@/i18n/i18n";
import type { DeprecationAlert } from "@/components/ModelDeprecationAlerts/deprecationAlerts";
import { effectiveAlertStatus } from "@/components/ModelDeprecationAlerts/migrationState";
import { keyDetailHref, teamDetailHref, userDetailHref, modelGroupHref } from "@/utils/entityLinks";
import { logsSessionsHref } from "@/components/logs/request/logFilterRouting";
import { DEFAULT_PROXY_ADMIN_USER_ID } from "@/utils/sentinels";
import { uiHref } from "@/utils/uiHref";

export type SavedAlert = components["schemas"]["AlertView"];
export type AlertItem =
  | { source: "performance"; alert: SavedAlert }
  | { source: "deprecation"; alert: DeprecationAlert };
export type MetricUnit = "usd" | "requests" | "milliseconds" | "ratio";
export type HistoryPoint = { date: string; value: number | null };
export type PromptCacheDetails = {
  deploymentId: string;
  model: string;
  misses: number;
  provenWriteTokens: number;
  ttlSeconds: number;
  firstMiss: string;
  lastMiss: string;
};
export const ALERT_TYPES = [
  "all",
  "performance",
  "model-deprecations",
  "spend",
  "traffic",
  "latency",
  "reliability",
] as const;
export type AlertFilter = (typeof ALERT_TYPES)[number];
export type ListedAlertType = NonNullable<
  NonNullable<operations["list_alerts_alerts_get"]["parameters"]["query"]>["type"]
>;
export function listedAlertType(filter: AlertFilter): ListedAlertType | null {
  if (filter === "model-deprecations") return null;
  return filter === "all" ? "performance" : filter;
}
const METRIC_LABEL_KEYS = {
  usd: "alerts.unified.metrics.spend",
  requests: "alerts.unified.metrics.traffic",
  milliseconds: "alerts.unified.metrics.latency",
  ratio: "alerts.unified.metrics.reliability",
} as const;
function linkLabel(resource: SavedAlert["resource_type"]): string {
  if (resource === "deployment") return "";
  return i18n.t(`alerts.unified.links.${resource}`);
}
export const TYPE_LABEL_KEYS = {
  all: "alerts.unified.types.all",
  performance: "alerts.unified.types.performance",
  "model-deprecations": "alerts.page.tabs.modelDeprecations",
  spend: "alerts.unified.types.spend",
  traffic: "alerts.unified.types.traffic",
  latency: "alerts.unified.types.latency",
  reliability: "alerts.unified.types.reliability",
} as const;
const dateFormat = { year: "numeric", month: "short", day: "numeric", timeZone: "UTC" } as const;
export const dateLabel = (value: string) =>
  new Date(value.length === 10 ? `${value}T00:00:00Z` : value).toLocaleDateString(i18n.language, dateFormat);
export function metricValue(value: number, unit: MetricUnit): string {
  if (unit === "usd") return new Intl.NumberFormat(undefined, { style: "currency", currency: "USD" }).format(value);
  if (unit === "ratio") return `${(value * 100).toLocaleString(undefined, { maximumFractionDigits: 2 })}%`;
  if (unit === "milliseconds") return `${(value / 1000).toLocaleString(undefined, { maximumFractionDigits: 2 })} s`;
  return value.toLocaleString(undefined, { maximumFractionDigits: 0 });
}

export function activityLink(alert: SavedAlert): string | undefined {
  const href = (() => {
    switch (alert.resource_type) {
      case "key":
        return keyDetailHref(alert.resource_id);
      case "team":
        return teamDetailHref(alert.resource_id);
      case "user":
        return userDetailHref(alert.resource_id);
      case "model":
        return modelGroupHref(alert.resource_id);
      case "gateway":
        return uiHref("usage");
    }
  })();
  if (!href || alert.resource_type === "model") return href;
  const from = new Date(Date.parse(alert.window_start) - 7 * 86400000).toISOString().slice(0, 10);
  const to = alert.window_start.slice(0, 10);
  const query =
    alert.resource_type === "gateway"
      ? `from=${from}&to=${to}`
      : `detail_tab=activity&activity_from=${from}&activity_to=${to}`;
  return `${href}${href.includes("?") ? "&" : "?"}${query}`;
}

function inclusiveLogEndTime(windowStart: string, windowEnd: string): string {
  const startMs = Date.parse(windowStart);
  const endMs = Date.parse(windowEnd);
  if (!Number.isFinite(startMs) || !Number.isFinite(endMs) || endMs <= startMs) {
    return windowEnd;
  }
  const inclusiveEndMs = Math.max(startMs, endMs - 1000);
  return new Date(inclusiveEndMs).toISOString().replace(/\.000Z$/, "Z");
}

export function sessionsLink(alert: SavedAlert): string | undefined {
  if (alert.resource_type !== "user" || alert.resource_id === DEFAULT_PROXY_ADMIN_USER_ID) return undefined;
  const params = {
    userId: alert.resource_id,
    startTime: alert.window_start,
    endTime: inclusiveLogEndTime(alert.window_start, alert.window_end),
    status: alert.type === "reliability" ? ("failure" as const) : undefined,
  };
  return logsSessionsHref(params);
}

export function presentAlert(item: AlertItem) {
  if (item.source === "deprecation") {
    const alert = item.alert;
    return {
      id: alert.id,
      title: i18n.t(
        alert.model.status === "deprecated" ? "alerts.unified.retiredTitle" : "alerts.unified.retiresTitle",
        {
          name: alert.usageModel,
          date: dateLabel(alert.model.deprecation_date),
        },
      ),
      description: i18n.t("alerts.unified.deprecationDescription", {
        requests: alert.requests.toLocaleString(),
        date: dateLabel(alert.lastUsedDate),
      }),
      status: effectiveAlertStatus(alert),
      resourceType: "model" as const,
      resourceName: alert.usageModel,
      href: modelGroupHref(alert.model.model_name),
      linkLabel: i18n.t("alerts.unified.links.model"),
      sessionsHref: undefined,
      sessionsLinkLabel: "",
      unit: "requests" as MetricUnit,
      history: alert.history ?? null,
      baseline: undefined,
      observed: alert.lastUsedDate,
      dates: [
        [
          i18n.t(alert.model.status === "deprecated" ? "alerts.unified.retired" : "alerts.unified.retires"),
          alert.model.deprecation_date,
        ],
        [i18n.t("alerts.unified.lastUsed"), alert.lastUsedDate],
      ],
      chartTitle: i18n.t("alerts.usageChart.title"),
      promptCache: null,
    };
  }
  const alert = item.alert;
  const name =
    alert.resource_name ||
    (alert.resource_type === "key"
      ? i18n.t("alerts.unified.keyFallback", { id: alert.resource_id.slice(0, 8) })
      : alert.resource_id);
  if ("consecutive_misses" in alert.evidence) {
    const evidence = alert.evidence;
    const promptCache: PromptCacheDetails = {
      deploymentId: alert.resource_id,
      model: evidence.provider_model,
      misses: evidence.consecutive_misses,
      provenWriteTokens: evidence.proven_write_tokens,
      ttlSeconds: evidence.ttl_seconds,
      firstMiss: alert.window_start,
      lastMiss: alert.window_end,
    };
    return {
      id: alert.id,
      title: i18n.t("alerts.unified.promptCache.title", { name }),
      description: i18n.t("alerts.unified.promptCache.description", {
        misses: evidence.consecutive_misses.toLocaleString(),
        model: evidence.provider_model,
      }),
      status: alert.status,
      resourceType: alert.resource_type,
      resourceName: name,
      href: undefined,
      linkLabel: "",
      sessionsHref: undefined,
      sessionsLinkLabel: "",
      unit: "requests" as MetricUnit,
      history: null,
      baseline: undefined,
      observed: alert.window_start.slice(0, 10),
      dates: [[i18n.t("alerts.unified.firstDetected"), alert.created_at]],
      chartTitle: i18n.t("alerts.usageChart.title"),
      promptCache,
    };
  }
  if (!("value" in alert.evidence)) {
    return {
      id: alert.id,
      title: i18n.t("alerts.unified.retiresTitle", { name, date: dateLabel(alert.evidence.deprecation_date) }),
      description: i18n.t("alerts.unified.deprecation"),
      status: alert.status,
      resourceType: alert.resource_type,
      resourceName: name,
      href: modelGroupHref(alert.resource_id),
      linkLabel: i18n.t("alerts.unified.links.model"),
      sessionsHref: undefined,
      sessionsLinkLabel: "",
      unit: "requests" as MetricUnit,
      history: null,
      baseline: undefined,
      observed: alert.window_start.slice(0, 10),
      dates: [[i18n.t("alerts.unified.retires"), alert.evidence.deprecation_date]],
      chartTitle: i18n.t("alerts.usageChart.title"),
      promptCache: null,
    };
  }
  const evidence = alert.evidence;
  const observed = alert.window_start.slice(0, 10);
  const label = i18n.t(METRIC_LABEL_KEYS[evidence.unit]);
  const direction = evidence.value < evidence.baseline ? "fell" : "rose";
  return {
    id: alert.id,
    title:
      evidence.baseline > 0
        ? i18n.t(`alerts.unified.comparison.${direction}`, {
            label,
            name,
            ratio: (evidence.value / evidence.baseline).toLocaleString(undefined, { maximumFractionDigits: 2 }),
          })
        : i18n.t(`alerts.unified.value.${direction}`, {
            label,
            name,
            value: metricValue(evidence.value, evidence.unit),
          }),
    description: i18n.t("alerts.unified.description", {
      value: metricValue(evidence.value, evidence.unit),
      date: dateLabel(observed),
      baseline: metricValue(evidence.baseline, evidence.unit),
    }),
    status: alert.status,
    resourceType: alert.resource_type,
    resourceName: name,
    href: activityLink(alert),
    linkLabel: linkLabel(alert.resource_type),
    sessionsHref: sessionsLink(alert),
    sessionsLinkLabel: i18n.t("alerts.unified.links.sessions"),
    unit: evidence.unit,
    history: alert.history,
    baseline: evidence.baseline,
    observed,
    dates: [
      [i18n.t("alerts.unified.observed"), observed],
      [i18n.t("alerts.unified.firstDetected"), alert.created_at],
    ],
    chartTitle: i18n.t(`alerts.unified.chart.titles.${evidence.unit}`),
    promptCache: null,
  };
}
export type AlertPresentation = ReturnType<typeof presentAlert>;
