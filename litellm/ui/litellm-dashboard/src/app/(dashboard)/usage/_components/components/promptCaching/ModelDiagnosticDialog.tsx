"use client";

import React from "react";
import Link from "next/link";
import { useQuery } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";

import { useModelCostMap } from "@/app/(dashboard)/hooks/models/useModelCostMap";
import { apiClient, getGeneralSettingsCall } from "@/components/networking";
import { ProviderLogo } from "@/components/molecules/models/ProviderLogo";
import { Badge } from "@/components/ui/badge";
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { cn } from "@/lib/cva.config";
import { uiHref } from "@/utils/uiHref";
import { formatCompact, formatCompactUsd } from "../overview/overviewData";
import type { ModelPromptCachingRow, PromptCachingDimension } from "./promptCachingData";

interface CacheModelInfo {
  litellm_provider?: string;
  supports_prompt_caching?: unknown;
  supports_bedrock_converse_cache_point?: boolean;
}

interface CacheDeployment {
  litellm_params?: { model?: string; custom_llm_provider?: string | null };
  model_info?: CacheModelInfo;
}

interface CacheDeployments {
  data: CacheDeployment[];
  total_count: number;
  total_pages: number;
}

async function fetchCacheDeployments(accessToken: string, model: string): Promise<CacheDeployments> {
  const fetchPage = (page: number) =>
    apiClient.get<CacheDeployments>("/v2/model/info", {
      accessToken,
      query: { model, include_team_models: true, page },
    });
  const firstPage = await fetchPage(1);
  const totalPages = firstPage.total_pages ?? 1;
  if (totalPages <= 1) return firstPage;
  const remainingPages = await Promise.all(Array.from({ length: totalPages - 1 }, (_, index) => fetchPage(index + 2)));
  return { ...firstPage, data: [firstPage, ...remainingPages].flatMap((page) => page.data) };
}

const claudeCacheProviders = new Set(["anthropic", "bedrock", "vertex_ai", "azure_ai"]);
const claudeCacheCatalogProviders = new Map([
  ["anthropic", "anthropic"],
  ["bedrock", "bedrock"],
  ["bedrock_converse", "bedrock"],
  ["vertex_ai", "vertex_ai"],
  ["vertex_ai-anthropic_models", "vertex_ai"],
  ["azure_ai", "azure_ai"],
]);

const supportsClaudeCache = (model: string, provider: string, info: CacheModelInfo | undefined): boolean => {
  const capability = info?.supports_prompt_caching;
  const supported =
    typeof capability === "string"
      ? /^(1|on|t|true|y|yes)$/i.test(capability.trim())
      : capability === true || capability === 1;
  if (provider === "bedrock" && info?.supports_bedrock_converse_cache_point === false) {
    const route = model.replace(/^bedrock\//, "").split("/")[0];
    if (route !== "invoke" && route !== "claude_platform") return false;
  }
  return supported && claudeCacheProviders.has(provider) && model.toLowerCase().includes("claude");
};

const deploymentSupportsClaudeCache = ({ litellm_params, model_info }: CacheDeployment): boolean => {
  const model = litellm_params?.model;
  if (!model || model.includes("*")) return false;
  const [prefix] = model.split("/");
  const catalogProvider = claudeCacheCatalogProviders.get(model_info?.litellm_provider ?? "");
  const provider = litellm_params?.custom_llm_provider ?? (model.includes("/") ? prefix : catalogProvider);
  return supportsClaudeCache(model, provider ?? "", model_info);
};

const catalogSupportsClaudeCache = (model: string, catalog: Record<string, CacheModelInfo>): boolean => {
  if (model.includes("*")) return false;
  const [prefix] = model.split("/");
  const hasPrefix = model.includes("/");
  const name = hasPrefix ? model.slice(model.lastIndexOf("/") + 1) : model;
  const key = Object.hasOwn(catalog, model) ? model : name;
  const info = Object.hasOwn(catalog, key) ? catalog[key] : undefined;
  const provider = claudeCacheCatalogProviders.get(info?.litellm_provider ?? "");
  if (!provider || (hasPrefix && provider !== prefix)) return false;
  return supportsClaudeCache(model, provider, info);
};

function ClaudeCachingSettings({
  accessToken,
  dimension,
  model,
}: {
  accessToken: string;
  dimension: PromptCachingDimension;
  model: string;
}) {
  const { t } = useTranslation();
  const deploymentQuery = {
    queryKey: ["claude-caching-deployments", model],
    queryFn: () => fetchCacheDeployments(accessToken, model),
    enabled: dimension === "model_groups",
    retry: false,
  };
  const deployments = useQuery(deploymentQuery);
  const catalog = useModelCostMap(dimension === "models", true);
  const rows = deployments.isSuccess ? deployments.data.data : [];
  const hasAllRows = rows.length > 0 && rows.length === deployments.data?.total_count;
  const eligible =
    dimension === "models"
      ? catalog.isSuccess && catalogSupportsClaudeCache(model, catalog.data)
      : hasAllRows && rows.every(deploymentSupportsClaudeCache);
  const settingsQuery = {
    queryKey: ["claude-caching-settings"],
    queryFn: async (): Promise<{ field_name: string; field_value: unknown }[]> => getGeneralSettingsCall(accessToken),
    enabled: eligible,
    retry: false,
  };
  const settings = useQuery(settingsQuery);
  if (!eligible) return null;
  const flag =
    settings.isSuccess && !settings.isFetching
      ? settings.data.find((row) => row.field_name === "enable_anthropic_prompt_caching")?.field_value
      : undefined;
  const enabled = flag === true || flag === "true";
  const disabled = flag === false || flag === "false";

  return (
    <div className="space-y-2">
      <Link
        href={uiHref("cost-optimization?tab=caching")}
        className="text-sm font-medium text-primary underline underline-offset-4"
      >
        {t("usage.pageView.promptCaching.dialogClaudeSettingsLink")}
      </Link>
      {(enabled || disabled) && (
        <p className="text-xs text-muted-foreground">
          {enabled
            ? t("usage.pageView.promptCaching.dialogClaudeAutoInjectionOn")
            : t("usage.pageView.promptCaching.dialogClaudeAutoInjectionOff")}
        </p>
      )}
    </div>
  );
}

const getHitRateTone = (model: ModelPromptCachingRow): string => {
  if (model.isLow) return "text-destructive";
  if (model.isRegression) return "text-amber-600";
  return "text-foreground";
};

export function ModelDiagnosticDialog({
  model,
  dimension,
  claudeSettingsAccessToken,
  thresholdPct,
  onClose,
}: {
  model: ModelPromptCachingRow | null;
  dimension: PromptCachingDimension;
  claudeSettingsAccessToken?: string | null;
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
                    {model.isFlagged && (
                      <Badge variant="destructive" className="font-sans text-xs">
                        {t("usage.pageView.promptCaching.badgeFlaggedWithRate", {
                          rate: `${model.hitRate.toFixed(1)}%`,
                        })}
                      </Badge>
                    )}
                    {!model.isFlagged && model.hitRate >= 60 && (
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
                {claudeSettingsAccessToken && (
                  <ClaudeCachingSettings
                    accessToken={claudeSettingsAccessToken}
                    dimension={dimension}
                    model={model.model}
                  />
                )}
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
