"use client";

import { ChevronDown, Cpu, KeyRound } from "lucide-react";
import { useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import type { DailyData } from "@/components/UsagePage/types";
import { BarChart } from "@/components/shared/charts";
import { truncateString } from "@/utils/textUtils";
import { Panel } from "@/app/(dashboard)/usage/_components/components/overview/Primitives";
import { rollUpBreakdown } from "@/app/(dashboard)/usage/_components/components/overview/overviewData";

export default function ConsumptionRanking({
  results,
  dimension,
  money,
  selected,
  onSelect,
  expanded,
  onExpandedChange,
}: {
  results: readonly DailyData[];
  dimension: "models" | "api_keys";
  money: (value: number) => string;
  selected: string | null;
  onSelect: (key: string, label: string) => void;
  expanded: boolean;
  onExpandedChange: (open: boolean) => void;
}) {
  const { t, i18n } = useTranslation();
  const title = t(dimension === "models" ? "home.consumption.byModel" : "home.consumption.byKey");
  const number = new Intl.NumberFormat(i18n.language).format;
  const rows = rollUpBreakdown(results, dimension).sort((a, b) => b.tokens - a.tokens);
  const label = (key: string) => {
    if (dimension === "models") return key;
    const alias = results.map((day) => day.breakdown.api_keys[key]?.metadata.key_alias).find(Boolean);
    return alias || `${key.slice(0, 6)}…${key.slice(-4)}`;
  };
  const data = rows.map((row, index) => ({ ...row, label: `${index + 1}. ${label(row.key)}` }));
  return (
    <Collapsible open={expanded} onOpenChange={onExpandedChange} className="min-w-0">
      <Panel
        title={title}
        icon={dimension === "models" ? Cpu : KeyRound}
        compact
        action={
          data.length > 0 && (
            <CollapsibleTrigger
              render={<Button variant="ghost" size="xs" />}
              aria-label={t(expanded ? "home.consumption.hideRankingTable" : "home.consumption.showRankingTable", {
                title,
              })}
              className="group/ranking"
            >
              {t(expanded ? "home.consumption.hideTable" : "home.consumption.showTable")}
              <ChevronDown aria-hidden="true" className="transition-transform group-aria-expanded/ranking:rotate-180" />
            </CollapsibleTrigger>
          )
        }
      >
        <BarChart
          data={data.slice(0, 10)}
          index="label"
          indexFormatter={(label) => truncateString(label, 17)}
          categories={["tokens"]}
          layout="vertical"
          colors={dimension === "models" ? ["indigo"] : ["teal"]}
          maxBarSize={12}
          className="h-40"
          yAxisWidth={140}
          categoryLabels={{ tokens: t("home.consumption.totalTokens") }}
          valueFormatter={number}
          showLegend={false}
          onValueChange={(row) => onSelect(row.key, label(row.key))}
        />
        {data.length > 0 && (
          <CollapsibleContent className="overflow-x-auto border-t pt-1">
            <table className="w-full text-sm tabular-nums">
              <caption className="sr-only">{title}</caption>
              <thead>
                <tr className="border-b text-left text-muted-foreground">
                  <th scope="col" className="py-2">
                    {t(dimension === "models" ? "home.consumption.model" : "home.consumption.key")}
                  </th>
                  <th scope="col" className="px-3 py-2 text-right">
                    {t("home.consumption.totalTokens")}
                  </th>
                  <th scope="col" className="py-2 text-right">
                    {t("home.consumption.cost")}
                  </th>
                </tr>
              </thead>
              <tbody>
                {data.map((row) => (
                  <tr
                    key={row.key}
                    className="border-b last:border-0 hover:bg-muted/40 has-[button[aria-pressed=true]]:bg-accent"
                  >
                    <th scope="row" className="max-w-48 truncate py-2 text-left font-normal" title={label(row.key)}>
                      <button
                        type="button"
                        aria-pressed={selected === row.key}
                        className="text-left underline-offset-4 hover:underline focus-visible:outline-2 focus-visible:outline-ring"
                        onClick={() => onSelect(row.key, label(row.key))}
                      >
                        {row.label}
                      </button>
                    </th>
                    <td className="px-3 py-2 text-right">{number(row.tokens)}</td>
                    <td className="py-2 text-right">{money(row.spend)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </CollapsibleContent>
        )}
      </Panel>
    </Collapsible>
  );
}
