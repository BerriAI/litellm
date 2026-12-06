import { useTranslation } from "react-i18next";
import type { WrappedSummary } from "./WrappedDialog";

type Insight = { label: string; value: string; detail?: string };

export function WrappedInsights({ summary, metric }: { summary: WrappedSummary; metric: "tokens" | "spend" }) {
  const { t, i18n } = useTranslation();
  const decimal = new Intl.NumberFormat(i18n.language, { maximumFractionDigits: 1 });
  const percent = new Intl.NumberFormat(i18n.language, { style: "percent", maximumFractionDigits: 1 });
  const compact = new Intl.NumberFormat(i18n.language, { notation: "compact", maximumFractionDigits: 1 });
  const money = new Intl.NumberFormat(i18n.language, { style: "currency", currency: "USD", notation: "compact" });
  const month = new Intl.DateTimeFormat(i18n.language, { month: "short", timeZone: "UTC" });
  const formatMonth = (value: number) => month.format(new Date(Date.UTC(2000, value - 1)));
  const formatMultiple = (value: number) => t("usage.wrapped.insights.multiple", { value: decimal.format(value) });
  const { growth, top_ai_tool: tool } = summary.insights ?? {};
  const savingsRate = summary.cache_savings / (summary.total_spend + summary.cache_savings);
  const showCache = summary.cache_savings > 0 && (metric === "spend" || summary.total_spend >= 0);
  const insights: (Insight | null)[] = [
    growth
      ? {
          label: t("usage.wrapped.insights.growth"),
          value: formatMultiple(growth.multiple),
          detail: t("usage.wrapped.insights.growthMonths", {
            first: formatMonth(growth.first_month),
            last: formatMonth(growth.last_month),
          }),
        }
      : null,
    tool
      ? {
          label: t("usage.wrapped.insights.tool"),
          value: tool.name,
          detail: t("usage.wrapped.requestCount", { count: tool.requests, formatted: compact.format(tool.requests) }),
        }
      : null,
    showCache
      ? {
          label: t("usage.wrapped.cacheSaved"),
          value: metric === "spend" ? money.format(summary.cache_savings) : percent.format(savingsRate),
          detail: metric === "tokens" ? t("usage.wrapped.insights.cacheBaseline") : undefined,
        }
      : null,
  ];
  const visibleInsights = insights.filter((insight) => insight !== null);
  if (!visibleInsights.length) return null;
  return (
    <dl className="mt-2.5 grid auto-cols-fr grid-flow-col gap-2">
      {visibleInsights.map((insight) => (
        <div key={insight.label} className="min-w-0 rounded-xl bg-[#242036] p-2.5 [overflow-wrap:anywhere]">
          <dt className="font-mono text-[11px] font-bold tracking-wider text-[#dccfff] uppercase">{insight.label}</dt>
          <dd className="mt-1 text-base leading-tight font-black">{insight.value}</dd>
          {insight.detail && <dd className="mt-1 text-xs text-[#ded8ec]">{insight.detail}</dd>}
        </div>
      ))}
    </dl>
  );
}
