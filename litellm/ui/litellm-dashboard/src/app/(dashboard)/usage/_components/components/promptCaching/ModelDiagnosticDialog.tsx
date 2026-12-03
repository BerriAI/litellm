"use client";

import React from "react";
import { useTranslation } from "react-i18next";

import { ProviderLogo } from "@/components/molecules/models/ProviderLogo";
import { Badge } from "@/components/ui/badge";
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { cn } from "@/lib/cva.config";
import { formatCompact, formatCompactUsd } from "../overview/overviewData";
import type { ModelPromptCachingRow } from "./promptCachingData";

const getHitRateTone = (model: ModelPromptCachingRow): string => {
  if (model.isLow) return "text-destructive";
  if (model.isRegression) return "text-amber-600";
  return "text-foreground";
};

export function ModelDiagnosticDialog({
  model,
  thresholdPct,
  onClose,
}: {
  model: ModelPromptCachingRow | null;
  thresholdPct: number;
  onClose: () => void;
}) {
  const { t } = useTranslation();

  return (
    <Dialog
      open={Boolean(model)}
      onOpenChange={(open) => {
        if (!open) {
          onClose();
        }
      }}
    >
      <DialogContent className="max-h-[85vh] overflow-y-auto sm:max-w-2xl">
        {model && (
          <>
            <DialogHeader>
              <div className="flex items-start gap-3 pr-8">
                <ProviderLogo
                  provider={model.provider}
                  className="size-9 shrink-0 rounded-lg border bg-background p-2"
                />
                <div className="min-w-0 space-y-1">
                  <DialogTitle className="flex flex-wrap items-center gap-2 font-mono text-base">
                    <span>{model.model}</span>
                    <Badge variant="outline" className="font-sans text-xs font-normal">
                      {model.providerLabel}
                    </Badge>
                    {model.isNew && (
                      <Badge variant="secondary" className="font-sans text-xs">
                        {t("usage.pageView.promptCaching.badgeNew")}
                      </Badge>
                    )}
                    {model.isFlagged ? (
                      <Badge variant="destructive" className="font-sans text-xs">
                        {t("usage.pageView.promptCaching.badgeFlaggedWithRate", {
                          rate: `${model.hitRate.toFixed(1)}%`,
                        })}
                      </Badge>
                    ) : (
                      <Badge
                        variant="outline"
                        className="border-emerald-500/40 bg-emerald-500/10 font-sans text-xs text-emerald-700 dark:text-emerald-400"
                      >
                        {t("usage.pageView.promptCaching.badgeHealthyWithRate", {
                          rate: `${model.hitRate.toFixed(1)}%`,
                        })}
                      </Badge>
                    )}
                  </DialogTitle>
                  <DialogDescription className="text-xs leading-relaxed">
                    {t("usage.pageView.promptCaching.dialogDescription")}
                  </DialogDescription>
                </div>
              </div>
            </DialogHeader>

            <div className="grid gap-4">
              <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-3">
                <div className="rounded-lg border bg-muted/30 p-3">
                  <div className="text-xs text-muted-foreground">
                    {t("usage.pageView.promptCaching.dialogCacheReadShare")}
                  </div>
                  <div className={cn("mt-1 text-xl font-semibold tabular-nums", getHitRateTone(model))}>
                    {`${model.hitRate.toFixed(1)}%`}
                  </div>
                  <div className="mt-0.5 text-[11px] text-muted-foreground">
                    {t("usage.pageView.promptCaching.dialogInputShareHint", {
                      read: formatCompact(model.cacheReadTokens),
                      total: formatCompact(model.promptTokens),
                    })}
                  </div>
                </div>
                <div className="rounded-lg border bg-muted/30 p-3">
                  <div className="text-xs text-muted-foreground">
                    {t("usage.pageView.promptCaching.dialogCacheWriteTokens")}
                  </div>
                  <div className="mt-1 text-xl font-semibold tabular-nums">{formatCompact(model.cacheWriteTokens)}</div>
                  <div className="mt-0.5 text-[11px] text-muted-foreground">
                    {t("usage.pageView.promptCaching.dialogRequestsHint", {
                      requests: model.requests.toLocaleString(),
                      days: model.activeDays,
                    })}
                  </div>
                </div>
                <div className="rounded-lg border bg-muted/30 p-3">
                  <div className="text-xs text-muted-foreground">
                    {t("usage.pageView.promptCaching.kpiEstMissedSavings")}
                  </div>
                  <div className="mt-1 text-xl font-semibold text-amber-600 tabular-nums">
                    {model.estMissedSavings === null ? "—" : formatCompactUsd(model.estMissedSavings)}
                  </div>
                  <div className="mt-0.5 text-[11px] text-muted-foreground">
                    {t("usage.pageView.promptCaching.kpiEstMissedSavingsHint", {
                      realized: formatCompactUsd(model.realizedSavings),
                    })}
                  </div>
                </div>
              </div>

              <div className="space-y-2">
                <h4 className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
                  {t("usage.pageView.promptCaching.dialogTopKeysHeading", { model: model.model })}
                </h4>
                <p className="text-xs text-muted-foreground">
                  {t("usage.pageView.promptCaching.dialogKeysCoverageHint")}
                </p>
                {model.topKeys.length > 0 ? (
                  <div className="overflow-hidden rounded-lg border">
                    <Table>
                      <TableHeader>
                        <TableRow>
                          <TableHead>{t("usage.pageView.promptCaching.columnKeyAlias")}</TableHead>
                          <TableHead className="text-right">
                            {t("usage.pageView.promptCaching.columnHitRate")}
                          </TableHead>
                          <TableHead className="text-right">
                            {t("usage.pageView.promptCaching.columnUncached")}
                          </TableHead>
                        </TableRow>
                      </TableHeader>
                      <TableBody>
                        {model.topKeys.map((k) => (
                          <TableRow key={k.apiKey}>
                            <TableCell className="font-mono text-xs">{k.keyAlias}</TableCell>
                            <TableCell
                              className={cn(
                                "text-right text-xs font-medium tabular-nums",
                                k.hitRate < thresholdPct ? "text-destructive" : "text-foreground",
                              )}
                            >
                              {`${k.hitRate.toFixed(1)}%`}
                            </TableCell>
                            <TableCell className="text-right text-xs tabular-nums">
                              {formatCompact(k.uncachedTokens)}
                            </TableCell>
                          </TableRow>
                        ))}
                      </TableBody>
                    </Table>
                  </div>
                ) : (
                  <p className="rounded-lg border border-dashed p-4 text-xs text-muted-foreground">
                    {t("usage.pageView.promptCaching.dialogNoKeysHint")}
                  </p>
                )}
              </div>

              <div className="space-y-2">
                <h4 className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
                  {t("usage.pageView.promptCaching.dialogSetupHeading")}
                </h4>
                <p className="text-xs leading-relaxed text-muted-foreground">
                  {t("usage.pageView.promptCaching.dialogSetupHint")}
                </p>
                <a
                  href="https://docs.litellm.ai/docs/completion/prompt_caching"
                  target="_blank"
                  rel="noopener noreferrer"
                  className="text-xs font-medium text-primary underline underline-offset-4"
                >
                  {t("usage.pageView.promptCaching.dialogSetupLink")}
                </a>
              </div>
            </div>
          </>
        )}
      </DialogContent>
    </Dialog>
  );
}
