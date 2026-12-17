import { Activity, CircleCheck, Layers3, Wallet } from "lucide-react";
import { useTranslation } from "react-i18next";
import { dailyTotals, type OverviewTotals } from "@/app/(dashboard)/usage/_components/components/overview/overviewData";
import { Sparkline } from "@/app/(dashboard)/usage/_components/components/overview/Primitives";
import type { DailyData } from "@/components/UsagePage/types";

export default function HomeMetrics({
  totals,
  results,
  number,
  money,
}: {
  totals: OverviewTotals;
  results: readonly DailyData[];
  number: (value: number) => string;
  money: (value: number) => string;
}) {
  const { t, i18n } = useTranslation();
  const noData = t("home.consumption.noMetricValue");
  const percent = new Intl.NumberFormat(i18n.language, { style: "percent", maximumFractionDigits: 1 });
  const trend = dailyTotals(results, i18n.language);
  const stats = [
    {
      key: "spend",
      label: t("home.consumption.cost"),
      value: money(totals.spend),
      detail:
        totals.requests > 0 ? t("home.consumption.costPerRequest", { value: money(totals.avgCostPerRequest) }) : null,
      icon: Wallet,
      color: "var(--color-violet-500)",
      accent: "border-violet-500/25 bg-violet-500/5",
      badge: "bg-violet-500/15 text-violet-700 dark:text-violet-300",
    },
    {
      key: "tokens",
      label: t("home.consumption.totalTokens"),
      value: number(totals.tokens),
      detail: t("home.consumption.tokenSplit", {
        input: number(totals.inputTokens),
        output: number(totals.outputTokens),
      }),
      icon: Layers3,
      color: "var(--color-cyan-500)",
      accent: "border-cyan-500/25 bg-cyan-500/5",
      badge: "bg-cyan-500/15 text-cyan-800 dark:text-cyan-300",
    },
    {
      key: "requests",
      label: t("home.consumption.requests"),
      value: number(totals.requests),
      detail: t("home.consumption.failedRequests", { value: number(totals.failed) }),
      icon: Activity,
      color: "var(--color-blue-500)",
      accent: "border-blue-500/25 bg-blue-500/5",
      badge: "bg-blue-500/15 text-blue-700 dark:text-blue-300",
    },
    {
      key: "success",
      label: t("home.consumption.successRate"),
      value: totals.successRate === null ? noData : percent.format(totals.successRate / 100),
      detail: t("home.consumption.successfulRequests", { value: number(totals.successful) }),
      icon: CircleCheck,
      color: "var(--color-emerald-500)",
      accent: "border-emerald-500/25 bg-emerald-500/5",
      badge: "bg-emerald-500/15 text-emerald-800 dark:text-emerald-300",
    },
  ];

  return (
    <dl className="grid grid-cols-2 gap-2 @3xl:grid-cols-4">
      {stats.map(({ key, label, value, detail, icon: Icon, color, accent, badge }) => (
        <div key={key} className={`flex min-w-0 flex-col gap-0.5 rounded-lg border px-2.5 py-2 @3xl:px-3 ${accent}`}>
          <dt className="flex items-center gap-1.5 text-xs font-medium">
            <span className={`grid size-6 shrink-0 place-items-center rounded-lg ${badge}`}>
              <Icon className="size-3.5" aria-hidden="true" />
            </span>
            {label}
          </dt>
          <dd className="mt-0.5 text-xl font-semibold tracking-tight tabular-nums wrap-anywhere">{value}</dd>
          {detail && <dd className="text-xs text-muted-foreground">{detail}</dd>}
          {key !== "success" && trend.length > 1 && (
            <dd aria-hidden="true" className="mt-auto pt-1">
              <Sparkline className="h-4" data={trend} dataKey={key} color={color} />
            </dd>
          )}
          {key === "success" && totals.successRate !== null && (
            <dd aria-hidden="true" className="mt-auto pt-2">
              <div className="h-1.5 overflow-hidden rounded-full bg-emerald-500/15">
                <div className="h-full rounded-full bg-emerald-500" style={{ width: `${totals.successRate}%` }} />
              </div>
            </dd>
          )}
        </div>
      ))}
    </dl>
  );
}
