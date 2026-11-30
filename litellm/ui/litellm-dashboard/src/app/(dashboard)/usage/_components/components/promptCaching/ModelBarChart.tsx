"use client";

import React, { useCallback, useMemo, useRef, useState } from "react";
import { GripVertical } from "lucide-react";
import { useTranslation } from "react-i18next";

import { ProviderLogo } from "@/components/molecules/models/ProviderLogo";
import { cn } from "@/lib/cva.config";
import type { ModelPromptCachingRow } from "./promptCachingData";

export type BarMetric = "hitRate" | "uncachedTokens" | "estMissedSavings";

const BRAND = "#2b3fd6";
const ALERT_RED = "#ef4444";
const ALERT_AMBER = "#f59e0b";
const MIN_THRESHOLD = 5;
const MAX_THRESHOLD = 80;
const AXIS_TICKS = [0, 25, 50, 75, 100] as const;

export const formatCompactTokens = (value: number): string => {
  if (value >= 1_000_000_000) return `${(value / 1_000_000_000).toFixed(1)}B`;
  if (value >= 1_000_000) return `${(value / 1_000_000).toFixed(1)}M`;
  if (value >= 1_000) return `${(value / 1_000).toFixed(0)}K`;
  return value.toLocaleString();
};

export const formatUsd = (value: number | null): string => {
  if (value === null) return "—";
  if (value > 0 && value < 1) return `$${value.toFixed(2)}`;
  return `$${Math.round(value).toLocaleString()}`;
};

export const formatPct = (value: number): string => `${value.toFixed(1)}%`;

export function ProviderBadgeTile({ provider, size = "sm" }: { provider: string; size?: "sm" | "md" }) {
  return (
    <span
      className={cn(
        "inline-flex shrink-0 items-center justify-center rounded-md border bg-background shadow-2xs",
        size === "md" ? "size-9 rounded-lg" : "size-6",
      )}
    >
      <ProviderLogo provider={provider} className={size === "md" ? "size-5 rounded-[4px]" : "size-3.5 rounded-[3px]"} />
    </span>
  );
}

const getMetricTextTone = (row: ModelPromptCachingRow, barMetric: BarMetric, thresholdPct: number): string => {
  if (barMetric !== "hitRate") return "text-foreground";
  if (row.hitRate < thresholdPct) return "text-destructive";
  if (row.isRegression) return "text-amber-600";
  return "text-foreground";
};

export function ModelBarChart({
  rows,
  barMetric,
  thresholdPct,
  onThresholdChange,
  onInspect,
}: {
  rows: readonly ModelPromptCachingRow[];
  barMetric: BarMetric;
  thresholdPct: number;
  onThresholdChange: (next: number) => void;
  onInspect: (modelName: string) => void;
}) {
  const { t } = useTranslation();
  const trackContainerRef = useRef<HTMLDivElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  const maxMetricValue = useMemo(() => {
    if (barMetric === "hitRate") return 100;
    return Math.max(...rows.map((r) => Number(r[barMetric] ?? 0)), 1);
  }, [rows, barMetric]);

  const updateThresholdFromClientX = useCallback(
    (clientX: number) => {
      const el = trackContainerRef.current;
      if (!el) return;
      const rect = el.getBoundingClientRect();
      if (rect.width <= 0) return;
      const ratio = (clientX - rect.left) / rect.width;
      const next = Math.round(Math.min(MAX_THRESHOLD, Math.max(MIN_THRESHOLD, ratio * 100)));
      onThresholdChange(next);
    },
    [onThresholdChange],
  );

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.currentTarget.setPointerCapture(e.pointerId);
    setIsDragging(true);
    updateThresholdFromClientX(e.clientX);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!isDragging) return;
    updateThresholdFromClientX(e.clientX);
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!isDragging) return;
    e.currentTarget.releasePointerCapture(e.pointerId);
    setIsDragging(false);
  };

  const handleSliderKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (e.key === "ArrowLeft" || e.key === "ArrowDown") {
      e.preventDefault();
      onThresholdChange(Math.max(MIN_THRESHOLD, thresholdPct - 5));
    } else if (e.key === "ArrowRight" || e.key === "ArrowUp") {
      e.preventDefault();
      onThresholdChange(Math.min(MAX_THRESHOLD, thresholdPct + 5));
    }
  };

  const barColorFor = (row: ModelPromptCachingRow): string => {
    if (barMetric !== "hitRate") {
      return row.isFlagged ? ALERT_RED : BRAND;
    }
    if (row.hitRate < thresholdPct) return ALERT_RED;
    if (row.isRegression) return ALERT_AMBER;
    return BRAND;
  };

  const formatMetric = (row: ModelPromptCachingRow): string => {
    if (barMetric === "hitRate") return formatPct(row.hitRate);
    if (barMetric === "uncachedTokens") return formatCompactTokens(row.uncachedTokens);
    return formatUsd(row.estMissedSavings);
  };

  const getMetricColumnLabel = (): string => {
    if (barMetric === "hitRate") return t("usage.pageView.promptCaching.columnHitRate");
    if (barMetric === "uncachedTokens") return t("usage.pageView.promptCaching.columnUncached");
    return t("usage.pageView.promptCaching.columnMissed");
  };

  return (
    <div className="flex flex-col gap-1 pt-2 select-none">
      <div className="flex items-center gap-3 pb-1">
        <div className="w-[176px] shrink-0 text-[11px] font-medium text-muted-foreground">
          {t("usage.pageView.promptCaching.columnModel")}
        </div>
        <div ref={trackContainerRef} className="relative h-6 flex-1">
          {barMetric === "hitRate" ? (
            <div
              role="slider"
              tabIndex={0}
              aria-label={t("usage.pageView.promptCaching.dragThresholdAria")}
              aria-valuemin={MIN_THRESHOLD}
              aria-valuemax={MAX_THRESHOLD}
              aria-valuenow={thresholdPct}
              onPointerDown={handlePointerDown}
              onPointerMove={handlePointerMove}
              onPointerUp={handlePointerUp}
              onKeyDown={handleSliderKeyDown}
              style={{ left: `${thresholdPct}%` }}
              className={cn(
                "absolute top-0 z-raised inline-flex -translate-x-1/2 cursor-ew-resize items-center gap-0.5 rounded-full border border-destructive/40 bg-background px-2 py-0.5 text-[11px] font-semibold text-destructive shadow-xs transition-shadow hover:border-destructive hover:shadow-sm focus-visible:ring-2 focus-visible:ring-destructive/40 focus-visible:outline-none",
                isDragging && "border-destructive bg-destructive text-destructive-foreground shadow-md",
              )}
              title={t("usage.pageView.promptCaching.dragThresholdTitle")}
            >
              <GripVertical className="size-3 opacity-75" />
              <span className="tabular-nums">
                {t("usage.pageView.promptCaching.thresholdOption", { threshold: thresholdPct })}
              </span>
            </div>
          ) : (
            <div className="flex h-full items-center justify-between text-[11px] text-muted-foreground tabular-nums">
              <span>{0}</span>
              <span>
                {barMetric === "uncachedTokens"
                  ? formatCompactTokens(maxMetricValue / 2)
                  : formatUsd(maxMetricValue / 2)}
              </span>
              <span>
                {barMetric === "uncachedTokens" ? formatCompactTokens(maxMetricValue) : formatUsd(maxMetricValue)}
              </span>
            </div>
          )}
        </div>
        <div className="w-14 shrink-0 text-right text-[11px] font-medium text-muted-foreground">
          {getMetricColumnLabel()}
        </div>
      </div>

      <div className="relative">
        <div className="pointer-events-none absolute inset-y-0 right-[68px] left-[188px]">
          {barMetric === "hitRate" && (
            <>
              <div
                className="absolute inset-y-0 left-0 rounded-l-md bg-destructive/[0.045] transition-[width] duration-75"
                style={{ width: `${thresholdPct}%` }}
              />
              {AXIS_TICKS.map((tick) => (
                <div
                  key={tick}
                  className="absolute inset-y-0 border-l border-border/50"
                  style={{ left: `${tick}%` }}
                />
              ))}
              <div
                className="absolute inset-y-0 z-raised border-l-2 border-dashed border-destructive/80 transition-[left] duration-75"
                style={{ left: `${thresholdPct}%` }}
              />
            </>
          )}
        </div>

        <div className="relative flex flex-col gap-1">
          {rows.map((row) => {
            const rawVal = Number(row[barMetric] ?? 0);
            const widthPct =
              maxMetricValue > 0 ? Math.min(100, Math.max((rawVal / maxMetricValue) * 100, rawVal > 0 ? 1.5 : 0)) : 0;
            const fill = barColorFor(row);

            return (
              <button
                key={row.model}
                type="button"
                onClick={() => onInspect(row.model)}
                className="group flex w-full items-center gap-3 rounded-lg py-1 text-left transition-colors hover:bg-muted/50 focus-visible:ring-2 focus-visible:ring-ring/50 focus-visible:outline-none"
              >
                <div className="flex w-[176px] shrink-0 items-center gap-2 overflow-hidden">
                  <ProviderBadgeTile provider={row.provider} />
                  <span
                    className="truncate font-mono text-xs font-medium text-foreground group-hover:text-primary"
                    title={row.model}
                  >
                    {row.model}
                  </span>
                </div>
                <div className="relative flex h-5 flex-1 items-center">
                  <div className="h-4 w-full overflow-hidden rounded-md bg-muted/40">
                    <div
                      className="h-full rounded-r-md transition-[width,background-color] duration-150"
                      style={{ width: `${widthPct}%`, backgroundColor: fill }}
                    />
                  </div>
                </div>
                <div
                  className={cn(
                    "w-14 shrink-0 text-right text-xs font-semibold tabular-nums",
                    getMetricTextTone(row, barMetric, thresholdPct),
                  )}
                >
                  {formatMetric(row)}
                </div>
              </button>
            );
          })}
        </div>
      </div>

      {barMetric === "hitRate" && (
        <div className="flex items-center gap-3 pt-1">
          <div className="w-[176px] shrink-0" />
          <div className="relative flex flex-1 justify-between text-[11px] text-muted-foreground tabular-nums">
            {AXIS_TICKS.map((tick) => (
              <span key={tick}>{`${tick}%`}</span>
            ))}
          </div>
          <div className="w-14 shrink-0" />
        </div>
      )}
    </div>
  );
}
