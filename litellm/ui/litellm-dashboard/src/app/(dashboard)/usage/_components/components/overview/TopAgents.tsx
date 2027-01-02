"use client";

import { useTerminology } from "@/contexts/TerminologyContext";
import React, { useMemo, useState } from "react";
import type { ParseKeys } from "i18next";
import { useTranslation } from "react-i18next";
import { ArrowRight, Bot, Monitor, Terminal } from "lucide-react";
import { StackedUsageChart } from "@/components/shared/charts";
import { Logo } from "@/components/molecules/logo/Logo";
import type { DailyData } from "@/components/UsagePage/types";
import { cn } from "@/lib/cva.config";
import {
  bucketTotals,
  labelForDate,
  formatCompact,
  formatCompactUsd,
  formatMetricValue,
  seriesBy,
  type UsageMetric,
} from "./overviewData";
import { ChartSkeleton, Panel, PANEL_INSET_X, Segmented } from "./Primitives";
import { agentDailyData, agentDisplayLabel, topAgents, type AgentRow, type TagSummaryRow } from "./agentCatalog";

const ROWS = 10;
const CHART_SERIES = 6;
/** Below this share of tokens carrying a User-Agent, say so rather than imply the list is the whole picture. */
const COVERAGE_NOTE_BELOW = 0.5;
const METRICS = [
  { value: "tokens", labelKey: "usage.topAgents.metricOptions.tokens" },
  { value: "spend", labelKey: "usage.topAgents.metricOptions.spend" },
  { value: "requests", labelKey: "usage.topAgents.metricOptions.requests" },
] as const satisfies readonly { value: UsageMetric; labelKey: ParseKeys }[];

/** Brand-tinted monograms for runtimes that have no logo file, so a top spender never shows a blank tile. */
const MONOGRAMS: Readonly<Record<string, { text: string; className: string }>> = {
  python: { text: "Py", className: "bg-[#3776ab] text-[#ffd43b]" },
  node: { text: "JS", className: "bg-[#3c873a] text-white" },
  curl: { text: "cu", className: "bg-[#073551] text-white" },
};
const CLIENT_SURFACES: Readonly<Partial<Record<string, typeof Monitor>>> = {
  "claude-desktop": Monitor,
  "claude-code": Terminal,
};

function AgentGlyph({ agent }: { agent: Pick<AgentRow, "id" | "label" | "logo"> }) {
  const { t } = useTranslation();
  const label = agentDisplayLabel(agent.label, t);
  if (agent.logo) return <Logo src={agent.logo} label={label} className="size-6 object-contain" />;
  const monogram = MONOGRAMS[agent.id];
  if (monogram) {
    return (
      <span
        className={cn(
          "flex size-full items-center justify-center text-xs font-semibold tracking-tight",
          monogram.className,
        )}
      >
        {monogram.text}
      </span>
    );
  }
  return <span className="text-sm font-semibold uppercase text-muted-foreground">{label.charAt(0)}</span>;
}

export function AgentMark({ agent }: { agent: Pick<AgentRow, "id" | "label" | "logo"> }) {
  const Surface = CLIENT_SURFACES[agent.id];
  return (
    <span className="relative inline-flex size-9 shrink-0 items-center justify-center overflow-hidden rounded-lg border bg-background">
      <AgentGlyph agent={agent} />
      {Surface && (
        <span className="absolute top-0 right-0 rounded-bl border-b border-l bg-background p-0.5 text-foreground">
          <Surface aria-hidden="true" className="size-2.5" />
        </span>
      )}
    </span>
  );
}

function AgentItem({
  agent,
  rank,
  share,
  color,
  onOpen,
}: {
  agent: AgentRow;
  rank: number;
  share: number;
  color: string | undefined;
  onOpen?: (agent: AgentRow) => void;
}) {
  const { t } = useTranslation();
  const term = useTerminology();
  const openRow = onOpen && agent.tags.length > 0 ? () => onOpen(agent) : undefined;
  const content = (
    <>
      <span className="text-sm tabular-nums text-muted-foreground">{rank}.</span>
      <span className="relative">
        <AgentMark agent={agent} />
        {color && (
          <span
            aria-hidden="true"
            className="absolute -right-0.5 -bottom-0.5 size-2.5 rounded-full ring-2 ring-card"
            style={{ backgroundColor: color }}
          />
        )}
      </span>
      <span className="min-w-0">
        <span className="block truncate text-sm font-medium text-foreground">{agentDisplayLabel(agent.label, t)}</span>
        {openRow ? (
          <span className="inline-flex items-center gap-1 text-xs whitespace-nowrap text-muted-foreground group-hover:text-foreground">
            {t("usage.topAgents.viewActivity")}
            <ArrowRight aria-hidden="true" className="size-3 transition-transform group-hover:translate-x-0.5" />
          </span>
        ) : (
          <span className="block truncate text-xs text-muted-foreground">{term(agent.description)}</span>
        )}
      </span>
      <span className="text-right">
        <span className="block text-sm tabular-nums text-foreground">
          {t("usage.topAgents.tokens", { tokens: formatCompact(agent.tokens) })}
        </span>
        <span className="block text-xs tabular-nums text-muted-foreground">
          {formatCompactUsd(agent.spend)} · {share.toFixed(1)}%
        </span>
      </span>
    </>
  );
  const rowClassName =
    "group grid w-full grid-cols-[1.5rem_auto_minmax(0,1fr)_auto] items-center gap-3 py-2.5 text-left";
  return (
    <li>
      {openRow ? (
        <button
          type="button"
          aria-label={t("usage.topAgents.viewAgentUsage", { agent: agentDisplayLabel(agent.label, t) })}
          onClick={openRow}
          className={cn(
            rowClassName,
            "cursor-pointer rounded-md transition-colors hover:bg-muted/50 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary",
          )}
        >
          {content}
        </button>
      ) : (
        <div className={rowClassName}>{content}</div>
      )}
    </li>
  );
}

function TopAgentsBody({ loading, empty, children }: { loading: boolean; empty: boolean; children: React.ReactNode }) {
  const { t } = useTranslation();
  if (loading) return <ChartSkeleton className="mx-5 h-64 w-auto" />;
  if (empty) return <p className="py-10 text-center text-xs text-muted-foreground">{t("usage.topAgents.empty")}</p>;
  return <>{children}</>;
}

/**
 * The agents and clients driving traffic, read from the proxy's `User-Agent:` tags: a daily stacked
 * chart (like Top models) over a ranked list. Named agents lead the list; SDKs and scripts follow,
 * so agents are not buried under raw HTTP clients that can outspend them. Each row opens User Agent
 * Activity filtered to that agent's tags.
 */
export default function TopAgents({
  rows,
  daily,
  loading,
  totalTokens,
  onOpenAgent,
  compact = false,
}: {
  rows: readonly TagSummaryRow[] | undefined;
  /** Tag daily activity; each day's tags are folded into agents for the chart. */
  daily: readonly DailyData[];
  loading: boolean;
  /** All tokens in the range, so the panel can say how much traffic carried no User-Agent to attribute. */
  totalTokens: number;
  onOpenAgent?: (agent: AgentRow) => void;
  compact?: boolean;
}) {
  const { t, i18n } = useTranslation();
  const [metric, setMetric] = useState<UsageMetric>("tokens");
  const allAgents = useMemo(() => topAgents(rows ?? [], metric), [rows, metric]);
  const agents = useMemo(
    () =>
      [
        ...allAgents.filter((agent) => agent.kind === "agent"),
        ...allAgents.filter((agent) => agent.kind === "sdk"),
      ].slice(0, ROWS),
    [allAgents],
  );
  const otherLabel = t("usage.overview.otherSeries");
  const series = useMemo(
    () => seriesBy(agentDailyData(daily), "models", metric, { top: CHART_SERIES, otherLabel, language: i18n.language }),
    [daily, metric, otherLabel, i18n.language],
  );
  const totalsByDay = useMemo(() => bucketTotals(series), [series]);
  const colorOf = (label: string) => {
    const index = series.labels.indexOf(label);
    return index === -1 ? undefined : series.colors[index];
  };

  const totalShare = agents.reduce((sum, agent) => sum + agent[metric], 0);
  const attributedTokens = allAgents.reduce((sum, agent) => sum + agent.tokens, 0);
  const coverage = totalTokens > 0 ? Math.min(attributedTokens / totalTokens, 1) : 1;
  const subtitle =
    coverage < COVERAGE_NOTE_BELOW
      ? t("usage.topAgents.subtitleLowCoverage", { percent: Math.round(coverage * 100) })
      : t("usage.topAgents.subtitle");
  const half = compact ? agents.length : Math.ceil(agents.length / 2);
  const columns = compact ? [agents] : [agents.slice(0, half), agents.slice(half)];

  return (
    <Panel
      icon={Bot}
      title={t("usage.topAgents.title")}
      subtitle={subtitle}
      testId="top-agents"
      action={
        <Segmented
          label={t("usage.topAgents.metricLabel")}
          value={metric}
          options={METRICS.map(({ value, labelKey }) => ({ value, label: t(labelKey) }))}
          onChange={setMetric}
        />
      }
      bodyClassName={compact ? "px-0 pt-3 pb-3" : "px-0 pt-4 pb-0"}
    >
      <TopAgentsBody loading={loading} empty={agents.length === 0}>
        {!compact && (
          <div className="px-2 pb-2">
            <StackedUsageChart
              data={series.data}
              series={series.keys}
              labels={series.labels.map((label) => agentDisplayLabel(label, t))}
              colors={series.colors}
              xKey="date"
              xLabel={(date) => labelForDate(series, date)}
              format={(value) => formatMetricValue(value, metric)}
              totalFor={(date) => totalsByDay.get(date)}
              className="h-64"
            />
          </div>
        )}
        <div className="@container">
          <div className={cn("grid gap-x-10 py-2", !compact && "border-t @3xl:grid-cols-2", PANEL_INSET_X)}>
            {columns.map((column, columnIndex) => (
              <ol key={columnIndex} className="divide-y divide-border/60">
                {column.map((agent, index) => (
                  <AgentItem
                    key={agent.id}
                    agent={agent}
                    rank={columnIndex * half + index + 1}
                    share={totalShare > 0 ? (agent[metric] / totalShare) * 100 : 0}
                    color={colorOf(agent.label)}
                    onOpen={onOpenAgent}
                  />
                ))}
              </ol>
            ))}
          </div>
        </div>
      </TopAgentsBody>
    </Panel>
  );
}
