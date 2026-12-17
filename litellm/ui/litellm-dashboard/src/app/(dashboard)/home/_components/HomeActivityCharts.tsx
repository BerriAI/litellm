import { ChartNoAxesCombined, KeyRound } from "lucide-react";
import { useTranslation } from "react-i18next";
import { BarChart, LineChart } from "@/components/shared/charts";
import type { DailyData } from "@/components/UsagePage/types";
import { Panel, Segmented } from "@/app/(dashboard)/usage/_components/components/overview/Primitives";
import { formatDayLabel } from "@/app/(dashboard)/usage/_components/components/overview/overviewData";

export default function HomeActivityCharts({
  results,
  number,
  money,
  metric,
  onMetricChange,
  onSelectDate,
  onSelectKey,
}: {
  results: readonly DailyData[];
  number: (value: number) => string;
  money: ((value: number) => string) | null;
  metric: "tokens" | "spend" | "requests";
  onMetricChange: (metric: "tokens" | "spend" | "requests") => void;
  onSelectDate: (date: string) => void;
  onSelectKey: (key: string, label: string) => void;
}) {
  const { t, i18n } = useTranslation();
  const dayLabel = (date: string) => formatDayLabel(date, i18n.language);
  const days = results.toSorted((a, b) => a.date.localeCompare(b.date));
  const daily = days.map(({ date, metrics }) => ({
    date,
    input: metrics.prompt_tokens,
    output: metrics.completion_tokens,
    spend: metrics.spend,
    requests: metrics.api_requests,
  }));
  const keys = [...new Set(days.flatMap((day) => Object.keys(day.breakdown.api_keys)))];
  const keySeries = keys.map((key, index) => ({
    key,
    series: `key${index}`,
    label:
      days.map((day) => day.breakdown.api_keys[key]?.metadata.key_alias).find(Boolean) ||
      `${key.slice(0, 6)}…${key.slice(-4)}`,
  }));
  const keyDaily = days.map((day) => ({
    date: dayLabel(day.date),
    ...Object.fromEntries(
      keySeries.map(({ key, series }) => [series, day.breakdown.api_keys[key]?.metrics.total_tokens ?? 0]),
    ),
  }));

  return (
    <div className="grid min-w-0 gap-2.5 @3xl:grid-cols-[3fr_2fr]">
      <Panel
        title={t("home.consumption.daily")}
        icon={ChartNoAxesCombined}
        compact
        action={
          <Segmented
            label={t("home.consumption.metric")}
            value={metric}
            options={[
              { value: "tokens", label: t("home.consumption.totalTokens") },
              { value: "spend", label: t("home.consumption.cost") },
              { value: "requests", label: t("home.consumption.requests") },
            ]}
            onChange={onMetricChange}
          />
        }
      >
        {metric === "spend" && money === null ? (
          <p className="grid h-44 place-content-center text-sm text-muted-foreground">
            {t("home.consumption.rateUnavailable")}
          </p>
        ) : (
          <BarChart
            className="h-44"
            data={daily}
            index="date"
            indexFormatter={dayLabel}
            categories={metric === "tokens" ? ["input", "output"] : [metric]}
            categoryLabels={{
              input: t("home.consumption.inputTokens"),
              output: t("home.consumption.outputTokens"),
              spend: t("home.consumption.cost"),
              requests: t("home.consumption.requests"),
            }}
            colors={metric === "tokens" ? ["cyan", "indigo"] : [metric === "spend" ? "violet" : "blue"]}
            maxBarSize={48}
            stack
            showLegend={metric === "tokens"}
            valueFormatter={metric === "spend" ? money ?? undefined : number}
            onValueChange={(day) => onSelectDate(day.date)}
          />
        )}
      </Panel>
      <Panel title={t("home.consumption.dailyByKey")} icon={KeyRound} compact>
        {keySeries.length > 0 ? (
          <LineChart
            className="h-44"
            data={keyDaily}
            index="date"
            categories={keySeries.map(({ series }) => series)}
            categoryLabels={Object.fromEntries(keySeries.map(({ series, label }) => [series, label]))}
            valueFormatter={number}
            showLegend={false}
            showDots={days.length <= 14}
            onCategoryClick={(series) => {
              const selected = keySeries.find((item) => item.series === series);
              if (selected) onSelectKey(selected.key, selected.label);
            }}
          />
        ) : (
          <p className="py-8 text-sm text-muted-foreground">{t("home.consumption.noKeyData")}</p>
        )}
      </Panel>
    </div>
  );
}
