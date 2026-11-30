"use client";

import React, { useState } from "react";
import { Check, Copy, Sparkles } from "lucide-react";
import { useTranslation } from "react-i18next";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { cn } from "@/lib/cva.config";
import { formatCompactTokens, formatPct, formatUsd, ProviderBadgeTile } from "./ModelBarChart";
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
  const [copiedSnippet, setCopiedSnippet] = useState(false);

  const handleCopySnippet = async (snippet: string) => {
    try {
      await navigator.clipboard.writeText(snippet);
      setCopiedSnippet(true);
      window.setTimeout(() => setCopiedSnippet(false), 1800);
    } catch {
      // clipboard API may be unavailable in restricted contexts
    }
  };

  return (
    <Dialog
      open={Boolean(model)}
      onOpenChange={(open) => {
        if (!open) {
          setCopiedSnippet(false);
          onClose();
        }
      }}
    >
      <DialogContent className="max-h-[85vh] overflow-y-auto sm:max-w-2xl">
        {model && (
          <>
            <DialogHeader>
              <div className="flex items-start gap-3 pr-8">
                <ProviderBadgeTile provider={model.provider} size="md" />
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
                          rate: formatPct(model.hitRate),
                        })}
                      </Badge>
                    ) : (
                      <Badge
                        variant="outline"
                        className="border-emerald-500/40 bg-emerald-500/10 font-sans text-xs text-emerald-700 dark:text-emerald-400"
                      >
                        {t("usage.pageView.promptCaching.badgeHealthyWithRate", {
                          rate: formatPct(model.hitRate),
                        })}
                      </Badge>
                    )}
                  </DialogTitle>
                  <DialogDescription className="text-xs leading-relaxed">{model.diagnosis}</DialogDescription>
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
                    {formatPct(model.hitRate)}
                  </div>
                  <div className="mt-0.5 text-[11px] text-muted-foreground">
                    {t("usage.pageView.promptCaching.dialogInputShareHint", {
                      read: formatCompactTokens(model.cacheReadTokens),
                      total: formatCompactTokens(model.promptTokens),
                    })}
                  </div>
                </div>
                <div className="rounded-lg border bg-muted/30 p-3">
                  <div className="text-xs text-muted-foreground">
                    {t("usage.pageView.promptCaching.dialogCacheWriteTokens")}
                  </div>
                  <div className="mt-1 text-xl font-semibold tabular-nums">
                    {formatCompactTokens(model.cacheWriteTokens)}
                  </div>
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
                    {formatUsd(model.estMissedSavings)}
                  </div>
                  <div className="mt-0.5 text-[11px] text-muted-foreground">
                    {t("usage.pageView.promptCaching.kpiEstMissedSavingsHint", {
                      realized: formatUsd(model.realizedSavings),
                    })}
                  </div>
                </div>
              </div>

              <div className="space-y-2">
                <h4 className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
                  {t("usage.pageView.promptCaching.dialogTopKeysHeading", { model: model.model })}
                </h4>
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
                              {formatPct(k.hitRate)}
                            </TableCell>
                            <TableCell className="text-right text-xs tabular-nums">
                              {formatCompactTokens(k.uncachedTokens)}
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
                <div className="flex items-center justify-between gap-2">
                  <h4 className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide text-muted-foreground">
                    <Sparkles className="size-3.5 text-[#2b3fd6]" />
                    <span>{t("usage.pageView.promptCaching.dialogRecommendedFix")}</span>
                  </h4>
                  <Button
                    size="sm"
                    variant="ghost"
                    className="h-7 gap-1.5 px-2 text-xs"
                    onClick={() => void handleCopySnippet(model.configSnippet)}
                  >
                    {copiedSnippet ? <Check className="size-3.5 text-emerald-600" /> : <Copy className="size-3.5" />}
                    <span>
                      {copiedSnippet
                        ? t("usage.pageView.promptCaching.copied")
                        : t("usage.pageView.promptCaching.copyYaml")}
                    </span>
                  </Button>
                </div>
                <p className="text-xs leading-relaxed text-muted-foreground">{model.recommendation}</p>
                <pre className="overflow-x-auto rounded-lg border bg-muted/40 p-3 font-mono text-xs leading-relaxed text-foreground">
                  {model.configSnippet}
                </pre>
              </div>
            </div>
          </>
        )}
      </DialogContent>
    </Dialog>
  );
}
