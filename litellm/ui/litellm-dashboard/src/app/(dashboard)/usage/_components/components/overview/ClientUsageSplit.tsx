"use client";

import { Bot } from "lucide-react";
import { useTranslation } from "react-i18next";

import { clientCredentialMode } from "@/components/shared/clientUsage";
import { $api } from "@/lib/http/api";
import type { components } from "@/lib/http/schema";

import { agentDisplayLabel, clientIdentityForProduct } from "./agentCatalog";
import { formatUsd } from "./overviewData";
import { ChartSkeleton, Panel } from "./Primitives";
import { AgentMark } from "./TopAgents";

type Metrics = Pick<components["schemas"]["ClientUsageMetrics"], "requests" | "tokens" | "spend">;
const modes = ["subscription", "apiKey", "gateway"] as const;
type Breakdown = Record<(typeof modes)[number], Metrics>;
const emptyMetrics = (): Metrics => ({ requests: 0, tokens: 0, spend: 0 });

const emptyBreakdown = (): Breakdown => ({
  subscription: emptyMetrics(),
  apiKey: emptyMetrics(),
  gateway: emptyMetrics(),
});

function addMetrics(target: Metrics, metrics: Metrics): Metrics {
  return {
    requests: target.requests + metrics.requests,
    tokens: target.tokens + metrics.tokens,
    spend: target.spend === null || metrics.spend === null ? null : target.spend + metrics.spend,
  };
}

const requests = (breakdown: Breakdown) => modes.reduce((sum, mode) => sum + breakdown[mode].requests, 0);

function summarize(rows: readonly components["schemas"]["ClientUsageMetrics"][]) {
  const total = emptyBreakdown();
  const clients = new Map<string, ReturnType<typeof clientIdentityForProduct> & Breakdown>();
  for (const row of rows) {
    const identity = clientIdentityForProduct(row.product);
    let client = clients.get(identity.id);
    if (!client) {
      client = { ...identity, ...emptyBreakdown() };
      clients.set(identity.id, client);
    }
    const mode = clientCredentialMode(row.subscription, row.authenticated_with_virtual_key);
    client[mode] = addMetrics(client[mode], row);
    total[mode] = addMetrics(total[mode], row);
  }
  return {
    total,
    clients: [...clients.values()].sort((a, b) => requests(b) - requests(a) || a.label.localeCompare(b.label)),
  };
}

const isoDay = (date: Date) =>
  `${date.getFullYear()}-${String(date.getMonth() + 1).padStart(2, "0")}-${String(date.getDate()).padStart(2, "0")}`;

export default function ClientUsageSplit({ start, end }: { start: Date; end: Date }) {
  const { t, i18n } = useTranslation();
  const title = t("usage.clientUsage.split.title");
  const query = $api.useQuery("get", "/tag/client-usage", {
    params: { query: { start_date: isoDay(start), end_date: isoDay(end) } },
  });
  const { total, clients } = summarize(query.data?.results ?? []);

  const metrics = (values: Metrics) =>
    t("usage.clientUsage.split.metrics", {
      requests: values.requests.toLocaleString(i18n.language),
      tokens: values.tokens.toLocaleString(i18n.language),
      spend:
        values.spend === null
          ? t("logs.requestClient.unknownPrice")
          : formatUsd(values.spend, values.spend !== 0 && Math.abs(values.spend) < 0.01 ? 6 : 2),
    });

  return (
    <Panel icon={Bot} title={title}>
      <p className="mb-3 text-xs text-muted-foreground">{t("usage.clientUsage.split.subtitle")}</p>
      {query.isPending && (
        <div role="status" aria-label={t("usage.clientUsage.split.loading")}>
          <ChartSkeleton className="h-24" />
        </div>
      )}
      {query.isError && <p role="alert">{t("usage.clientUsage.errors.loadFailed")}</p>}
      {query.isSuccess && clients.length === 0 && (
        <p className="text-sm text-muted-foreground">{t("usage.clientUsage.split.empty")}</p>
      )}
      {query.isSuccess && clients.length > 0 && (
        <div className="overflow-x-auto">
          <table aria-label={title} className="w-full text-left text-sm">
            <thead className="text-xs text-muted-foreground">
              <tr>
                <th scope="col" className="px-2 py-2">
                  {t("usage.clientUsage.split.client")}
                </th>
                <th scope="col" className="px-2 py-2">
                  {t("usage.clientUsage.split.estimatedSubscription")}
                </th>
                <th scope="col" className="px-2 py-2">
                  {t("logs.requestClient.apiKey")}
                </th>
                <th scope="col" className="px-2 py-2">
                  {t("logs.requestClient.gateway")}
                </th>
              </tr>
            </thead>
            <tbody className="divide-y border-t">
              <tr className="bg-muted/40 font-medium">
                <th scope="row" className="px-2 py-3">
                  {t("usage.clientUsage.split.allClients")}
                </th>
                {modes.map((mode) => (
                  <td key={mode} className="px-2 py-2 tabular-nums">
                    {metrics(total[mode])}
                  </td>
                ))}
              </tr>
              {clients.map((client) => {
                const label = client.label || t("usage.clientUsage.split.unknownClient");
                return (
                  <tr key={client.id}>
                    <th scope="row" className="px-2 py-2 font-medium">
                      <span className="flex items-center gap-2">
                        <span aria-hidden="true">
                          <AgentMark agent={{ ...client, label }} />
                        </span>
                        {agentDisplayLabel(label, t)}
                      </span>
                    </th>
                    {modes.map((mode) => (
                      <td key={mode} className="px-2 py-2 tabular-nums">
                        {metrics(client[mode])}
                      </td>
                    ))}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </Panel>
  );
}
