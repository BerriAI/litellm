"use client";

import React, { useMemo, useState } from "react";
import { AlertTriangle, ArrowDown, ArrowUp, ArrowUpDown, Search, X } from "lucide-react";
import { useTranslation } from "react-i18next";
import { CartesianGrid, Line, LineChart, ReferenceArea, ReferenceLine, XAxis, YAxis } from "recharts";

import { ProviderLogo } from "@/components/molecules/models/ProviderLogo";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { ChartContainer, ChartTooltip, ChartTooltipContent, type ChartConfig } from "@/components/ui/chart";
import { InputGroup, InputGroupAddon, InputGroupButton, InputGroupInput } from "@/components/ui/input-group";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { cn } from "@/lib/cva.config";
import { formatCompact, formatCompactUsd } from "../overview/overviewData";
import { ChartSkeleton, Panel, Segmented } from "../overview/Primitives";
import { BarMetric, ModelBarChart } from "./ModelBarChart";
import { ModelDiagnosticDialog } from "./ModelDiagnosticDialog";
import { PromptCachingKpiStrip } from "./PromptCachingKpiStrip";
import type { ModelPromptCachingRow, PromptCachingAnalytics, PromptCachingDimension } from "./promptCachingData";

interface PromptCachingTabProps {
  analytics: PromptCachingAnalytics;
  loading: boolean;
  thresholdPct: number;
  onThresholdChange: (next: number) => void;
  dimension?: PromptCachingDimension;
  claudeSettingsAccessToken?: string | null;
}

enum FilterMode {
  All = "all",
  Flagged = "flagged",
  New = "new",
  Regressions = "regressions",
}
enum SortColumn {
  Model = "model",
  HitRate = "hitRate",
  Delta = "deltaPct",
  PromptTokens = "promptTokens",
  CacheReadTokens = "cacheReadTokens",
  CacheWriteTokens = "cacheWriteTokens",
  UncachedTokens = "uncachedTokens",
  EstimatedMissedSavings = "estMissedSavings",
}

enum SortDir {
  Ascending = "asc",
  Descending = "desc",
}

const ALERT_RED = "#ef4444";

const getHitRateBarColor = (row: ModelPromptCachingRow): string => {
  if (row.isLow) return "bg-destructive";
  if (row.isRegression) return "bg-amber-500";
  return "bg-[#2b3fd6]";
};

const getHitRateLabelTone = (row: ModelPromptCachingRow): string => {
  if (row.isLow) return "text-destructive";
  if (row.isRegression) return "text-amber-600";
  return "text-foreground";
};

const getDeltaTone = (row: ModelPromptCachingRow): string => {
  if (row.isRegression) return "text-destructive";
  if (row.deltaPct !== null && row.deltaPct >= 0) return "text-emerald-600";
  return "text-muted-foreground";
};

function SortDirectionIcon({ active, sortDir }: { active: boolean; sortDir: SortDir }) {
  const className = cn("size-3", active ? "text-foreground" : "text-muted-foreground/70");
  if (!active) return <ArrowUpDown className={className} />;
  if (sortDir === SortDir.Ascending) return <ArrowUp className={className} />;
  return <ArrowDown className={className} />;
}

function HitRateBar({ row }: { row: ModelPromptCachingRow }) {
  const width = Math.min(100, Math.max(row.hitRate, row.hitRate > 0 ? 3 : 0));
  return (
    <div className="flex items-center justify-end gap-2">
      <div className="h-1.5 w-14 overflow-hidden rounded-full bg-muted" aria-hidden="true">
        <div className={cn("h-full rounded-full", getHitRateBarColor(row))} style={{ width: `${width}%` }} />
      </div>
      <span className={cn("w-12 text-right font-medium tabular-nums", getHitRateLabelTone(row))}>
        {`${row.hitRate.toFixed(1)}%`}
      </span>
    </div>
  );
}

function SortableHeader({
  column,
  label,
  align = "right",
  sortColumn,
  sortDir,
  onSort,
}: {
  column: SortColumn;
  label: string;
  align?: "left" | "right";
  sortColumn: SortColumn;
  sortDir: SortDir;
  onSort: (column: SortColumn) => void;
}) {
  const active = sortColumn === column;
  return (
    <TableHead className={align === "right" ? "text-right" : "text-left"}>
      <button
        type="button"
        onClick={() => onSort(column)}
        className={cn(
          "inline-flex items-center gap-1 font-medium text-muted-foreground hover:text-foreground",
          align === "right" && "justify-end",
        )}
      >
        <span>{label}</span>
        <SortDirectionIcon active={active} sortDir={sortDir} />
      </button>
    </TableHead>
  );
}

function FlaggedAlertStrip({
  flaggedRows,
  thresholdPct,
  filterMode,
  onInspect,
  onToggleFlaggedFilter,
}: {
  flaggedRows: readonly ModelPromptCachingRow[];
  thresholdPct: number;
  filterMode: FilterMode;
  onInspect: (modelName: string) => void;
  onToggleFlaggedFilter: () => void;
}) {
  const { t } = useTranslation();
  const primaryFlagged = flaggedRows[0] ?? null;

  return (
    <div
      role="alert"
      className="flex flex-col gap-3 rounded-xl border border-destructive/25 border-l-[3px] border-l-destructive bg-card px-4 py-3 shadow-2xs sm:flex-row sm:items-center sm:justify-between"
    >
      <div className="flex items-start gap-2.5">
        <span className="mt-0.5 inline-flex size-6 shrink-0 items-center justify-center rounded-md bg-destructive/10 text-destructive">
          <AlertTriangle className="size-3.5" />
        </span>
        <div className="space-y-1.5">
          <div className="text-sm font-medium text-foreground">
            <span>
              {t("usage.pageView.promptCaching.flaggedBannerTitle", {
                count: flaggedRows.length,
              })}
            </span>{" "}
            <span className="font-normal text-muted-foreground">
              {t("usage.pageView.promptCaching.flaggedBannerCriteria", { threshold: thresholdPct })}
            </span>
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            {flaggedRows.map((row) => (
              <button
                key={row.model}
                type="button"
                onClick={() => onInspect(row.model)}
                className="inline-flex items-center gap-1.5 rounded-md border bg-muted/35 px-2 py-0.5 text-xs text-foreground transition-colors hover:border-destructive/40 hover:bg-destructive/5"
              >
                <ProviderLogo provider={row.provider} className="size-3.5 rounded-[3px]" />
                <span className="font-mono font-medium">{row.model}</span>
                <span className="font-semibold text-destructive tabular-nums">{`${row.hitRate.toFixed(1)}%`}</span>
                {row.isNew && (
                  <Badge variant="secondary" className="h-4 px-1.5 text-[10px]">
                    {t("usage.pageView.promptCaching.badgeNew")}
                  </Badge>
                )}
                {row.isRegression && row.deltaPct !== null && (
                  <span className="text-destructive tabular-nums">
                    {`(${t("usage.pageView.promptCaching.deltaPp", { delta: row.deltaPct })})`}
                  </span>
                )}
              </button>
            ))}
          </div>
        </div>
      </div>
      <div className="flex shrink-0 flex-wrap items-center gap-2">
        {primaryFlagged && (
          <Button
            size="sm"
            variant="outline"
            className="border-destructive/30 text-destructive hover:bg-destructive/10"
            onClick={() => onInspect(primaryFlagged.model)}
          >
            {t("usage.pageView.promptCaching.inspectModel", { model: primaryFlagged.model })}
          </Button>
        )}
        <Button
          size="sm"
          variant={filterMode === FilterMode.Flagged ? "default" : "outline"}
          onClick={onToggleFlaggedFilter}
        >
          {filterMode === FilterMode.Flagged
            ? t("usage.pageView.promptCaching.showAllModels")
            : t("usage.pageView.promptCaching.filterFlagged", { count: flaggedRows.length })}
        </Button>
      </div>
    </div>
  );
}

const matchesRowFilters = (
  row: ModelPromptCachingRow,
  filterMode: FilterMode,
  selectedProvider: string | null,
  query: string,
): boolean => {
  if (filterMode === FilterMode.Flagged && !row.isFlagged) return false;
  if (filterMode === FilterMode.New && !row.isNew) return false;
  if (filterMode === FilterMode.Regressions && !row.isRegression) return false;
  if (selectedProvider !== null && row.provider !== selectedProvider) return false;
  if (query && !row.model.toLowerCase().includes(query) && !row.providerLabel.toLowerCase().includes(query)) {
    return false;
  }
  return true;
};

const compareRows = (
  a: ModelPromptCachingRow,
  b: ModelPromptCachingRow,
  sortColumn: SortColumn,
  sortDir: SortDir,
): number => {
  const av = a[sortColumn];
  const bv = b[sortColumn];
  if (av === null) return bv === null ? 0 : 1;
  if (bv === null) return -1;
  const difference = typeof av === "number" && typeof bv === "number" ? av - bv : String(av).localeCompare(String(bv));
  return sortDir === SortDir.Ascending ? difference : -difference;
};

export default function PromptCachingTab({
  analytics,
  loading,
  thresholdPct,
  onThresholdChange,
  dimension = "model_groups",
  claudeSettingsAccessToken,
}: PromptCachingTabProps) {
  const { t } = useTranslation();
  const [barMetric, setBarMetric] = useState<BarMetric>(BarMetric.HitRate);
  const [filterMode, setFilterMode] = useState<FilterMode>(FilterMode.All);
  const [selectedProvider, setSelectedProvider] = useState<string | null>(null);
  const [searchQuery, setSearchQuery] = useState("");
  const [sortColumn, setSortColumn] = useState<SortColumn>(SortColumn.HitRate);
  const [sortDir, setSortDir] = useState<SortDir>(SortDir.Ascending);
  const [inspectedModelName, setInspectedModelName] = useState<string | null>(null);

  const effectiveProvider =
    selectedProvider !== null && analytics.providers.includes(selectedProvider) ? selectedProvider : null;

  const barMetricOptions = useMemo(
    () => [
      { value: BarMetric.HitRate, label: t("usage.pageView.promptCaching.barMetricHitRate") },
      { value: BarMetric.UncachedTokens, label: t("usage.pageView.promptCaching.barMetricUncached") },
      { value: BarMetric.EstimatedMissedSavings, label: t("usage.pageView.promptCaching.barMetricMissed") },
    ],
    [t],
  );

  const inspectedModel = useMemo<ModelPromptCachingRow | null>(() => {
    if (!inspectedModelName) return null;
    return analytics.rows.find((row) => row.model === inspectedModelName) ?? null;
  }, [analytics.rows, inspectedModelName]);

  const handleSort = (column: SortColumn) => {
    if (sortColumn === column) {
      setSortDir((prev) => (prev === SortDir.Ascending ? SortDir.Descending : SortDir.Ascending));
    } else {
      setSortColumn(column);
      setSortDir(
        column === SortColumn.Model || column === SortColumn.HitRate || column === SortColumn.Delta
          ? SortDir.Ascending
          : SortDir.Descending,
      );
    }
  };

  const filteredRows = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return [...analytics.rows]
      .filter((row) => matchesRowFilters(row, filterMode, effectiveProvider, q))
      .sort((a, b) => compareRows(a, b, sortColumn, sortDir));
  }, [analytics.rows, filterMode, effectiveProvider, searchQuery, sortColumn, sortDir]);

  const barChartData = useMemo(() => {
    return [...analytics.rows].sort((a, b) => {
      if (barMetric === BarMetric.HitRate) return a.hitRate - b.hitRate;
      const av = a[barMetric] ?? 0;
      const bv = b[barMetric] ?? 0;
      return bv - av;
    });
  }, [analytics.rows, barMetric]);

  const trendChartConfig = useMemo<ChartConfig>(
    () =>
      Object.fromEntries(
        analytics.trend.keys.map((key, index) => [
          key,
          { label: analytics.trend.labels[index], color: analytics.trend.colors[index] },
        ]),
      ),
    [analytics.trend],
  );

  const rowByModel = useMemo(() => new Map(analytics.rows.map((r) => [r.model, r])), [analytics.rows]);

  const filterCounts = useMemo(
    () => ({
      all: analytics.rows.length,
      flagged: analytics.flaggedRows.length,
      new: analytics.rows.filter((r) => r.isNew).length,
      regressions: analytics.rows.filter((r) => r.isRegression).length,
    }),
    [analytics.rows, analytics.flaggedRows.length],
  );

  const getBarChartSubtitle = (): string => {
    if (barMetric === BarMetric.HitRate) return t("usage.pageView.promptCaching.barChartSubtitleHitRate");
    if (barMetric === BarMetric.UncachedTokens) return t("usage.pageView.promptCaching.barChartSubtitleUncached");
    return t("usage.pageView.promptCaching.barChartSubtitleMissed");
  };

  const renderBarChartBody = () => {
    if (loading) return <ChartSkeleton className="h-[340px]" />;
    if (barChartData.length === 0) {
      return (
        <p className="py-12 text-center text-sm text-muted-foreground">
          {t("usage.pageView.promptCaching.noDataInRange")}
        </p>
      );
    }
    return (
      <ModelBarChart
        rows={barChartData}
        barMetric={barMetric}
        thresholdPct={thresholdPct}
        onThresholdChange={onThresholdChange}
        onInspect={(modelName) => setInspectedModelName(modelName)}
      />
    );
  };

  const renderTrendChartBody = () => {
    if (loading) return <ChartSkeleton className="h-[340px]" />;
    if (analytics.trend.data.length === 0) {
      return (
        <p className="py-12 text-center text-sm text-muted-foreground">
          {t("usage.pageView.promptCaching.noTrendData")}
        </p>
      );
    }
    return (
      <div className="flex h-full flex-col justify-between gap-2">
        <ChartContainer config={trendChartConfig} className="aspect-auto h-[304px] w-full">
          <LineChart data={[...analytics.trend.data]} margin={{ top: 12, right: 12, left: 0, bottom: 4 }}>
            <CartesianGrid vertical={false} />
            <XAxis dataKey="label" tickLine={false} axisLine={false} minTickGap={32} />
            <YAxis
              domain={[0, 100]}
              tickFormatter={(v: number) => `${v}%`}
              tickLine={false}
              axisLine={false}
              width={42}
            />
            <ReferenceArea y1={0} y2={thresholdPct} fill={ALERT_RED} fillOpacity={0.05} />
            <ReferenceLine
              y={thresholdPct}
              stroke={ALERT_RED}
              strokeDasharray="4 4"
              label={{
                value: t("usage.pageView.promptCaching.alertLineLabel", { threshold: thresholdPct }),
                position: "insideBottomRight",
                dy: -4,
                fill: ALERT_RED,
                fontSize: 11,
              }}
            />
            <ChartTooltip
              content={
                <ChartTooltipContent
                  className="min-w-48"
                  formatter={(value, name, item) => (
                    <div className="flex w-full items-center gap-2">
                      <span className="size-2.5 shrink-0 rounded-[2px]" style={{ backgroundColor: item.color }} />
                      <span className="min-w-0 flex-1 truncate text-muted-foreground">
                        {trendChartConfig[String(name)]?.label ?? String(name)}
                      </span>
                      <span className="ml-3 font-medium tabular-nums text-foreground">
                        {`${Number(value ?? 0).toFixed(1)}%`}
                      </span>
                    </div>
                  )}
                />
              }
            />
            {analytics.trend.keys.map((key, index) => (
              <Line
                key={key}
                type="monotone"
                dataKey={key}
                stroke={analytics.trend.colors[index]}
                strokeWidth={2}
                dot={false}
                activeDot={{ r: 4 }}
                connectNulls={false}
                isAnimationActive={false}
              />
            ))}
          </LineChart>
        </ChartContainer>
        <div className="flex flex-wrap items-center justify-center gap-x-4 gap-y-1.5 pt-1 text-xs text-muted-foreground">
          {analytics.trend.keys.map((key, index) => {
            const modelName = analytics.trend.labels[index];
            const row = rowByModel.get(modelName);
            return (
              <button
                key={key}
                type="button"
                onClick={() => setInspectedModelName(modelName)}
                className="inline-flex items-center gap-1.5 rounded-md px-1.5 py-0.5 transition-colors hover:bg-muted/60"
              >
                <span
                  className="size-2.5 shrink-0 rounded-[2px]"
                  style={{ backgroundColor: analytics.trend.colors[index] }}
                />
                {row && <ProviderLogo provider={row.provider} className="size-3.5 rounded-[3px]" />}
                <span className="font-mono text-[11px] text-foreground">{modelName}</span>
              </button>
            );
          })}
        </div>
      </div>
    );
  };

  return (
    <div className="grid gap-3" data-testid="usage-prompt-caching-tab">
      {!loading && analytics.flaggedRows.length > 0 && (
        <FlaggedAlertStrip
          flaggedRows={analytics.flaggedRows}
          thresholdPct={thresholdPct}
          filterMode={filterMode}
          onInspect={(modelName) => setInspectedModelName(modelName)}
          onToggleFlaggedFilter={() =>
            setFilterMode((prev) => (prev === FilterMode.Flagged ? FilterMode.All : FilterMode.Flagged))
          }
        />
      )}

      <PromptCachingKpiStrip analytics={analytics} loading={loading} thresholdPct={thresholdPct} />

      <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
        <Panel
          title={t("usage.pageView.promptCaching.barChartTitle")}
          subtitle={getBarChartSubtitle()}
          action={
            <Segmented
              label={t("usage.pageView.promptCaching.barMetricLabel")}
              value={barMetric}
              options={barMetricOptions}
              onChange={setBarMetric}
            />
          }
        >
          {renderBarChartBody()}
        </Panel>

        <Panel
          title={t("usage.pageView.promptCaching.trendChartTitle")}
          subtitle={t("usage.pageView.promptCaching.trendChartSubtitle")}
        >
          {renderTrendChartBody()}
        </Panel>
      </div>

      <Panel
        title={t("usage.pageView.promptCaching.tableTitle")}
        subtitle={t("usage.pageView.promptCaching.tableSubtitle")}
        action={
          <div className="flex flex-wrap items-center gap-2">
            <Segmented
              label={t("usage.pageView.promptCaching.filterStatusLabel")}
              value={filterMode}
              options={[
                {
                  value: FilterMode.All,
                  label: t("usage.pageView.promptCaching.filterAll", { count: filterCounts.all }),
                },
                {
                  value: FilterMode.Flagged,
                  label: t("usage.pageView.promptCaching.filterFlaggedTab", { count: filterCounts.flagged }),
                },
                {
                  value: FilterMode.New,
                  label: t("usage.pageView.promptCaching.filterNew", { count: filterCounts.new }),
                },
                {
                  value: FilterMode.Regressions,
                  label: t("usage.pageView.promptCaching.filterDrops", { count: filterCounts.regressions }),
                },
              ]}
              onChange={setFilterMode}
            />
            <InputGroup className="w-48">
              <InputGroupAddon>
                <Search className="size-3.5 text-muted-foreground" />
              </InputGroupAddon>
              <InputGroupInput
                aria-label={t("usage.pageView.promptCaching.searchLabel")}
                placeholder={t("usage.pageView.promptCaching.searchPlaceholder")}
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
              />
              {searchQuery && (
                <InputGroupAddon align="inline-end">
                  <InputGroupButton
                    size="icon-xs"
                    aria-label={t("usage.pageView.promptCaching.clearSearch")}
                    onClick={() => setSearchQuery("")}
                  >
                    <X className="size-3.5" />
                  </InputGroupButton>
                </InputGroupAddon>
              )}
            </InputGroup>
          </div>
        }
        bodyClassName="px-0 pt-2 pb-0"
      >
        {analytics.providers.length > 1 && (
          <div className="flex flex-wrap items-center gap-1.5 border-b px-5 pb-3">
            <button
              type="button"
              onClick={() => setSelectedProvider(null)}
              className={cn(
                "inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs font-medium transition-colors",
                effectiveProvider === null
                  ? "border-foreground bg-foreground text-background"
                  : "bg-background text-muted-foreground hover:text-foreground",
              )}
            >
              {t("usage.pageView.promptCaching.allProviders")}
            </button>
            {analytics.providers.map((provider) => {
              const label = analytics.rows.find((r) => r.provider === provider)?.providerLabel ?? provider;
              const active = effectiveProvider === provider;
              return (
                <button
                  key={provider}
                  type="button"
                  onClick={() => setSelectedProvider(active ? null : provider)}
                  className={cn(
                    "inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs font-medium transition-colors",
                    active
                      ? "border-primary bg-primary/10 text-foreground"
                      : "bg-background text-muted-foreground hover:text-foreground",
                  )}
                >
                  <ProviderLogo provider={provider} className="size-3.5 rounded-[3px]" />
                  <span>{label}</span>
                </button>
              );
            })}
          </div>
        )}

        <div className="overflow-x-auto">
          <Table>
            <TableHeader>
              <TableRow>
                <SortableHeader
                  column={SortColumn.Model}
                  label={t("usage.pageView.promptCaching.columnModel")}
                  align="left"
                  sortColumn={sortColumn}
                  sortDir={sortDir}
                  onSort={handleSort}
                />
                <SortableHeader
                  column={SortColumn.HitRate}
                  label={t("usage.pageView.promptCaching.columnCacheHitRate")}
                  sortColumn={sortColumn}
                  sortDir={sortDir}
                  onSort={handleSort}
                />
                <SortableHeader
                  column={SortColumn.Delta}
                  label={t("usage.pageView.promptCaching.columnTrend")}
                  sortColumn={sortColumn}
                  sortDir={sortDir}
                  onSort={handleSort}
                />
                <SortableHeader
                  column={SortColumn.PromptTokens}
                  label={t("usage.pageView.promptCaching.columnInput")}
                  sortColumn={sortColumn}
                  sortDir={sortDir}
                  onSort={handleSort}
                />
                <SortableHeader
                  column={SortColumn.CacheReadTokens}
                  label={t("usage.pageView.promptCaching.columnCacheRead")}
                  sortColumn={sortColumn}
                  sortDir={sortDir}
                  onSort={handleSort}
                />
                <SortableHeader
                  column={SortColumn.CacheWriteTokens}
                  label={t("usage.pageView.promptCaching.columnCacheWrite")}
                  sortColumn={sortColumn}
                  sortDir={sortDir}
                  onSort={handleSort}
                />
                <SortableHeader
                  column={SortColumn.UncachedTokens}
                  label={t("usage.pageView.promptCaching.columnUncached")}
                  sortColumn={sortColumn}
                  sortDir={sortDir}
                  onSort={handleSort}
                />
                <SortableHeader
                  column={SortColumn.EstimatedMissedSavings}
                  label={t("usage.pageView.promptCaching.columnEstMissed")}
                  sortColumn={sortColumn}
                  sortDir={sortDir}
                  onSort={handleSort}
                />
                <TableHead className="text-right">{t("usage.pageView.promptCaching.columnDetails")}</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {filteredRows.map((row) => (
                <TableRow
                  key={row.model}
                  className="cursor-pointer transition-colors hover:bg-muted/40"
                  onClick={() => setInspectedModelName(row.model)}
                >
                  <TableCell className="whitespace-nowrap">
                    <div className="flex items-center gap-2.5">
                      <ProviderLogo
                        provider={row.provider}
                        className="size-6 shrink-0 rounded-md border bg-background p-1 shadow-2xs"
                      />
                      <div className="min-w-0">
                        <div className="flex items-center gap-1.5">
                          <span className="font-mono text-xs font-medium text-foreground">{row.model}</span>
                          {row.isNew && (
                            <Badge variant="secondary" className="h-4 px-1.5 text-[10px]">
                              {t("usage.pageView.promptCaching.badgeNew")}
                            </Badge>
                          )}
                          {row.isLow && (
                            <Badge variant="destructive" className="h-4 px-1.5 text-[10px]">
                              {t("usage.pageView.promptCaching.badgeLowCache")}
                            </Badge>
                          )}
                          {row.isRegression && (
                            <Badge
                              variant="outline"
                              className="h-4 border-amber-500/40 bg-amber-500/10 px-1.5 text-[10px] text-amber-700 dark:text-amber-400"
                            >
                              {t("usage.pageView.promptCaching.badgeDrop")}
                            </Badge>
                          )}
                          {!row.isFlagged && row.hitRate >= 60 && (
                            <Badge
                              variant="outline"
                              className="h-4 border-emerald-500/40 bg-emerald-500/10 px-1.5 text-[10px] text-emerald-700 dark:text-emerald-400"
                            >
                              {t("usage.pageView.promptCaching.badgeHealthy")}
                            </Badge>
                          )}
                        </div>
                        <div className="text-[11px] text-muted-foreground">{row.providerLabel}</div>
                      </div>
                    </div>
                  </TableCell>
                  <TableCell className="text-right whitespace-nowrap">
                    <HitRateBar row={row} />
                  </TableCell>
                  <TableCell className="text-right text-xs tabular-nums whitespace-nowrap">
                    {row.deltaPct === null ? (
                      <span className="text-muted-foreground">
                        {row.isNew ? t("usage.pageView.promptCaching.newDays", { days: row.activeDays }) : "—"}
                      </span>
                    ) : (
                      <span className={cn("font-medium", getDeltaTone(row))}>
                        {t("usage.pageView.promptCaching.deltaPp", {
                          delta: row.deltaPct > 0 ? `+${row.deltaPct}` : row.deltaPct,
                        })}
                      </span>
                    )}
                  </TableCell>
                  <TableCell className="text-right text-xs tabular-nums">{formatCompact(row.promptTokens)}</TableCell>
                  <TableCell className="text-right text-xs tabular-nums">
                    {formatCompact(row.cacheReadTokens)}
                  </TableCell>
                  <TableCell className="text-right text-xs tabular-nums">
                    {formatCompact(row.cacheWriteTokens)}
                  </TableCell>
                  <TableCell className="text-right text-xs tabular-nums">{formatCompact(row.uncachedTokens)}</TableCell>
                  <TableCell className="text-right text-xs font-medium tabular-nums">
                    <span className={(row.estMissedSavings ?? 0) >= 100 ? "text-amber-600" : "text-muted-foreground"}>
                      {row.estMissedSavings === null ? "—" : formatCompactUsd(row.estMissedSavings)}
                    </span>
                  </TableCell>
                  <TableCell className="text-right whitespace-nowrap" onClick={(e) => e.stopPropagation()}>
                    <Button
                      size="sm"
                      variant="outline"
                      className="h-7 px-2.5 text-xs"
                      onClick={() => setInspectedModelName(row.model)}
                    >
                      {t("usage.pageView.promptCaching.inspect")}
                    </Button>
                  </TableCell>
                </TableRow>
              ))}
              {filteredRows.length === 0 && (
                <TableRow>
                  <TableCell colSpan={9} className="py-8 text-center text-sm text-muted-foreground">
                    {t("usage.pageView.promptCaching.noMatchingModels")}
                  </TableCell>
                </TableRow>
              )}
            </TableBody>
          </Table>
        </div>
      </Panel>

      <ModelDiagnosticDialog
        model={inspectedModel}
        dimension={dimension}
        claudeSettingsAccessToken={claudeSettingsAccessToken}
        thresholdPct={thresholdPct}
        onClose={() => setInspectedModelName(null)}
      />
    </div>
  );
}
