"use client";

import React, { useMemo } from "react";
import type { TFunction } from "i18next";
import { Trans, useTranslation } from "react-i18next";
import type { DailyData } from "@/components/UsagePage/types";
import { cn } from "@/lib/cva.config";
import { Popover, PopoverContent, PopoverTitle, PopoverTrigger } from "@/components/ui/popover";
import { Button } from "@/components/ui/button";
import { ArrowUpRight } from "lucide-react";
import { dailyTotals, type OverviewTotals, type UsageMetric } from "./overviewData";
import { PANEL_INSET_X, Sparkline, Stat } from "./Primitives";

const BRAND = "#2b3fd6";
const CONTAINER_CLASSES = {
  cards: "group",
  strip: "group overflow-hidden rounded-xl border bg-card",
} as const;
const ONE_DECIMAL = { minimumFractionDigits: 1, maximumFractionDigits: 1 } as const;
const FOUR_DECIMALS = { minimumFractionDigits: 4, maximumFractionDigits: 4 } as const;
const MILLISECONDS = { style: "unit", unit: "millisecond", unitDisplay: "narrow", maximumFractionDigits: 0 } as const;
const SECONDS = { ...ONE_DECIMAL, style: "unit", unit: "second", unitDisplay: "narrow" } as const;

interface UsageStatStripProps {
  results: readonly DailyData[];
  totals: OverviewTotals;
  loading: boolean;
  requestCountsPending: boolean;
  budget: number | null;
  showBudgetHint?: boolean;
  spendDetails?: React.ReactNode;
  metric?: UsageMetric;
  onMetricChange?: (metric: UsageMetric) => void;
  onOpenErrors?: () => void;
}

/** Spend, requests, tokens and averages for a range, each with a daily sparkline. */
export default function UsageStatStrip({
  results,
  totals,
  loading,
  requestCountsPending,
  budget,
  showBudgetHint = true,
  spendDetails,
  metric,
  onMetricChange,
  onOpenErrors,
}: UsageStatStripProps) {
  const { t, i18n } = useTranslation();
  const layout = onMetricChange ? "cards" : "strip";
  const daily = useMemo(() => dailyTotals(results, i18n.language), [results, i18n.language]);
  const budgetHint =
    budget !== null
      ? t("usage.statStrip.budgetHint", { budget: t("format.usd", { val: budget }) })
      : t("usage.statStrip.noBudget");
  const metricReadout = (value: UsageMetric, children: React.ReactNode) =>
    onMetricChange ? (
      <button
        type="button"
        aria-pressed={metric === value}
        onClick={() => onMetricChange(value)}
        className="w-full rounded-md text-left outline-none focus-visible:ring-2 focus-visible:ring-ring"
      >
        {children}
      </button>
    ) : (
      children
    );
  return (
    <div data-layout={layout} className={CONTAINER_CLASSES[layout]}>
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 lg:divide-x group-data-[layout=cards]:gap-4 group-data-[layout=cards]:divide-x-0">
        <StatCell
          label={t("usage.statStrip.spend")}
          selected={onMetricChange ? metric === "spend" : undefined}
          trend={
            daily.length > 1 ? <Sparkline data={daily} dataKey="spend" color={BRAND} className="h-10" /> : undefined
          }
        >
          {metricReadout(
            "spend",
            <Stat
              label={t("usage.statStrip.spend")}
              value={t("format.usd", { val: totals.spend })}
              pending={loading}
              hint={showBudgetHint ? budgetHint : t("usage.overview.selectedPeriod")}
              size={onMetricChange ? "lg" : "md"}
            />,
          )}
          {spendDetails}
        </StatCell>
        <StatCell
          label={t("usage.statStrip.totalRequests")}
          selected={onMetricChange ? metric === "requests" : undefined}
          trend={
            daily.length > 1 ? <Sparkline data={daily} dataKey="requests" color={BRAND} className="h-10" /> : undefined
          }
        >
          {metricReadout(
            "requests",
            <Stat
              label={t("usage.statStrip.totalRequests")}
              value={t("format.number", { val: totals.requests })}
              pending={requestCountsPending}
              size={onMetricChange ? "lg" : "md"}
            />,
          )}
          {!requestCountsPending && (
            <div className="mt-0.5 flex gap-3 text-xs leading-4 text-muted-foreground">
              <span>
                <Trans
                  i18nKey="usage.statStrip.successfulCount"
                  components={{
                    count: (
                      <span className="text-success tabular-nums">
                        {t("format.number", { val: totals.successful })}
                      </span>
                    ),
                  }}
                />
              </span>
              <span>
                <Trans
                  i18nKey="usage.statStrip.failedCount"
                  components={{
                    count: (
                      <span className={totals.failed > 0 ? "text-destructive tabular-nums" : "tabular-nums"}>
                        {t("format.number", { val: totals.failed })}
                      </span>
                    ),
                  }}
                />
              </span>
            </div>
          )}
        </StatCell>
        <StatCell
          label={t("usage.statStrip.totalTokens")}
          selected={onMetricChange ? metric === "tokens" : undefined}
          trend={
            daily.length > 1 ? <Sparkline data={daily} dataKey="tokens" color={BRAND} className="h-10" /> : undefined
          }
        >
          {metricReadout(
            "tokens",
            <Stat
              label={t("usage.statStrip.totalTokens")}
              value={loading ? null : t("format.compactNumber", { val: totals.tokens })}
              exact={t("usage.statStrip.exactTokens", { tokens: t("format.number", { val: totals.tokens }) })}
              pending={loading}
              size={onMetricChange ? "lg" : "md"}
              hint={
                loading
                  ? undefined
                  : t("usage.statStrip.cacheReadHint", {
                      tokens: t("format.compactNumber", { val: totals.cacheReadTokens }),
                    })
              }
            />,
          )}
          {!loading && (
            <Popover>
              <PopoverTrigger className="mt-1 text-xs font-medium text-primary underline-offset-4 hover:underline">
                {t("usage.statStrip.viewTokenBreakdown")}
              </PopoverTrigger>
              <PopoverContent side="right" align="start" className="w-80 gap-3">
                <PopoverTitle>{t("usage.statStrip.tokenPopover.title")}</PopoverTitle>
                <dl className="space-y-2 text-sm tabular-nums">
                  <div className="flex justify-between gap-4">
                    <dt>{t("usage.statStrip.tokenPopover.inputTokens")}</dt>
                    <dd>{t("format.number", { val: totals.inputTokens })}</dd>
                  </div>
                  <div className="flex justify-between gap-4 pl-3 text-xs text-muted-foreground">
                    <dt>{t("usage.statStrip.tokenPopover.cacheReads")}</dt>
                    <dd>{t("format.number", { val: totals.cacheReadTokens })}</dd>
                  </div>
                  <div className="flex justify-between gap-4 pl-3 text-xs text-muted-foreground">
                    <dt>{t("usage.statStrip.tokenPopover.cacheWrites")}</dt>
                    <dd>{t("format.number", { val: totals.cacheWriteTokens })}</dd>
                  </div>
                  <div className="flex justify-between gap-4">
                    <dt>{t("usage.statStrip.tokenPopover.outputTokens")}</dt>
                    <dd>{t("format.number", { val: totals.outputTokens })}</dd>
                  </div>
                  <div className="flex justify-between gap-4 border-t pt-2 font-medium">
                    <dt>{t("usage.statStrip.tokenPopover.totalTokens")}</dt>
                    <dd>{t("format.number", { val: totals.tokens })}</dd>
                  </div>
                </dl>
                <p className="text-xs leading-5 text-muted-foreground">
                  {t("usage.statStrip.tokenPopover.pricingNote")}
                </p>
                <p className="text-xs leading-5 text-muted-foreground">
                  {t("usage.statStrip.tokenPopover.clientNote")}
                </p>
              </PopoverContent>
            </Popover>
          )}
        </StatCell>
        <UsageHealth
          totals={totals}
          loading={loading}
          requestCountsPending={requestCountsPending}
          interactive={!!onMetricChange}
          onOpenErrors={onOpenErrors}
        />
      </div>
      {onMetricChange && <UsageAverages totals={totals} loading={loading} />}
    </div>
  );
}

function UsageHealth({
  totals,
  loading,
  requestCountsPending,
  interactive,
  onOpenErrors,
}: Pick<UsageStatStripProps, "totals" | "loading" | "requestCountsPending" | "onOpenErrors"> & {
  interactive: boolean;
}) {
  const { t } = useTranslation();
  const canInvestigateFailures = !requestCountsPending && totals.failed > 0;
  return (
    <StatCell label={interactive ? t("usage.overview.successRate") : t("usage.statStrip.avgLatency")}>
      {interactive ? (
        <>
          <Stat
            label={t("usage.overview.successRate")}
            value={
              totals.successRate === null
                ? t("usage.overview.notAvailable")
                : `${t("format.number", { val: totals.successRate, ...ONE_DECIMAL })}%`
            }
            pending={requestCountsPending}
            size="lg"
            hint={totals.requests === 0 ? t("usage.overview.noRequests") : t("usage.overview.successDescription")}
          />
          {onOpenErrors && canInvestigateFailures && (
            <Button
              variant="link"
              size="sm"
              className="mt-1 h-auto p-0 text-xs text-destructive"
              onClick={onOpenErrors}
            >
              {t("usage.overview.investigateFailures", { count: totals.failed })}
              <ArrowUpRight className="size-3" />
            </Button>
          )}
        </>
      ) : (
        <div className="grid gap-3">
          <Stat
            label={t("usage.statStrip.avgCostPerRequest")}
            value={t("format.usd", { val: totals.avgCostPerRequest, ...FOUR_DECIMALS })}
            pending={loading}
          />
          <Stat
            label={t("usage.statStrip.avgLatency")}
            value={totals.avgLatencyMs === null ? "—" : latency(totals.avgLatencyMs, t)}
            pending={loading}
            hint={
              totals.successRate === null
                ? undefined
                : t("usage.statStrip.successRateHint", {
                    rate: t("format.number", { val: totals.successRate, ...ONE_DECIMAL }),
                  })
            }
          />
        </div>
      )}
    </StatCell>
  );
}

function UsageAverages({ totals, loading }: Pick<UsageStatStripProps, "totals" | "loading">) {
  const { t } = useTranslation();
  return (
    <div className="flex flex-wrap gap-x-6 gap-y-2 border-t bg-muted/20 px-5 py-2.5 text-xs text-muted-foreground">
      <span>
        {t("usage.statStrip.avgCostPerRequest")}{" "}
        <strong className="ml-1 font-medium text-foreground tabular-nums">
          {loading
            ? t("usage.overview.notAvailable")
            : t("format.usd", { val: totals.avgCostPerRequest, ...FOUR_DECIMALS })}
        </strong>
      </span>
      <span>
        {t("usage.statStrip.avgLatency")}{" "}
        <strong className="ml-1 font-medium text-foreground tabular-nums">
          {loading || totals.avgLatencyMs === null ? t("usage.overview.notAvailable") : latency(totals.avgLatencyMs, t)}
        </strong>
      </span>
      <span className="lg:ml-auto">{t("usage.overview.metricHint")}</span>
    </div>
  );
}

function latency(ms: number, t: TFunction): string {
  return ms < 1000
    ? t("format.number", { val: ms, ...MILLISECONDS })
    : t("format.number", { val: ms / 1000, ...SECONDS });
}

function StatCell({
  label,
  children,
  trend,
  selected,
}: {
  label: string;
  children: React.ReactNode;
  trend?: React.ReactNode;
  selected?: boolean;
}) {
  return (
    <div
      role="group"
      aria-label={label}
      className={cn(
        "flex min-w-0 flex-col justify-between gap-2 border-b bg-card py-3 last:border-b-0 lg:border-b-0 group-data-[layout=cards]:rounded-xl group-data-[layout=cards]:border group-data-[layout=cards]:py-5",
        PANEL_INSET_X,
        selected === true && "bg-primary/5 shadow-[inset_0_2px_0_var(--primary)]",
      )}
    >
      <div className="min-w-0">{children}</div>
      {trend}
    </div>
  );
}
