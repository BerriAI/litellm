"use client";

import React, { useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { AlertCircle, ChevronDown, ChevronRight, RefreshCw, Search } from "lucide-react";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { $api } from "@/lib/http/api";
import { cn } from "@/lib/cva.config";
import { proxyAdminTierRoles } from "@/utils/roles";
import { ChartSkeleton, Panel, Segmented, Stat } from "../overview/Primitives";
import {
  filterModelGroups,
  formatPct,
  formatTpm,
  isGroupOverAllocated,
  keyStatusBadge,
  parseQuotaInput,
  UNDERUTILIZED_THRESHOLD_OPTIONS,
  type TpmAllocationFilter,
  type TpmAllocationModelGroup,
} from "./tpmAllocationData";

interface TpmAllocationTabProps {
  startDate?: string;
  endDate?: string;
}

const KEY_STATUS_I18N = {
  Throttled: "usage.pageView.tpmAllocation.statusThrottled",
  Underutilized: "usage.pageView.tpmAllocation.statusUnderutilized",
  Healthy: "usage.pageView.tpmAllocation.statusHealthy",
} as const;

function UtilizationBar({ pct, isOver }: { pct: number | null | undefined; isOver?: boolean }) {
  const clamped = pct === null || pct === undefined ? 0 : Math.min(100, Math.max(pct, pct > 0 ? 2 : 0));
  return (
    <div className="flex items-center gap-2">
      <div className="h-1.5 w-20 overflow-hidden rounded-full bg-muted" aria-hidden="true">
        <div
          className={cn("h-full rounded-full", isOver ? "bg-destructive" : "bg-primary")}
          style={{ width: `${clamped}%` }}
        />
      </div>
      <span className="tabular-nums">{formatPct(pct)}</span>
    </div>
  );
}

function QuotaEditor({
  modelGroup,
  currentQuota,
  canEdit,
  onSaved,
}: {
  modelGroup: string;
  currentQuota: number | null | undefined;
  canEdit: boolean;
  onSaved: () => void;
}) {
  const { t } = useTranslation();
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState(currentQuota ? String(currentQuota) : "");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const mutation = $api.useMutation("put", "/tpm-allocation/provider-quota");

  const handleStartEdit = (event: React.MouseEvent<HTMLButtonElement>) => {
    event.stopPropagation();
    setDraft(currentQuota ? String(currentQuota) : "");
    setErrorMsg(null);
    setEditing(true);
  };

  if (!editing) {
    return (
      <div className="flex items-center gap-2">
        <span className="tabular-nums">
          {currentQuota
            ? t("usage.pageView.tpmAllocation.quotaWithUnit", { value: formatTpm(currentQuota) })
            : t("usage.pageView.tpmAllocation.quotaNotSet")}
        </span>
        {canEdit && (
          <Button type="button" variant="ghost" size="sm" className="h-6 px-2 text-xs" onClick={handleStartEdit}>
            {currentQuota ? t("usage.pageView.tpmAllocation.edit") : t("usage.pageView.tpmAllocation.set")}
          </Button>
        )}
      </div>
    );
  }

  const handleSave = async (event: React.FormEvent) => {
    event.preventDefault();
    event.stopPropagation();
    const parsed = parseQuotaInput(draft);
    if (!parsed.valid) {
      setErrorMsg(t("usage.pageView.tpmAllocation.quotaInvalid"));
      return;
    }
    setErrorMsg(null);
    try {
      await mutation.mutateAsync({
        body: {
          model_group: modelGroup,
          provider_tpm_quota: parsed.value,
        },
      });
      setEditing(false);
      onSaved();
    } catch {
      setErrorMsg(t("usage.pageView.tpmAllocation.quotaSaveFailed"));
    }
  };

  return (
    <form className="flex flex-col gap-1" onClick={(event) => event.stopPropagation()} onSubmit={handleSave}>
      <div className="flex items-center gap-1.5">
        <Input
          aria-label={t("usage.pageView.tpmAllocation.quotaInputLabel", { group: modelGroup })}
          type="number"
          min={1}
          step={1}
          placeholder={t("usage.pageView.tpmAllocation.quotaInputPlaceholder")}
          className="h-7 w-28 text-xs"
          value={draft}
          onChange={(event) => setDraft(event.target.value)}
        />
        <Button type="submit" size="sm" className="h-7 px-2 text-xs" disabled={mutation.isPending}>
          {t("usage.pageView.tpmAllocation.save")}
        </Button>
        <Button type="button" variant="ghost" size="sm" className="h-7 px-2 text-xs" onClick={() => setEditing(false)}>
          {t("usage.pageView.tpmAllocation.cancel")}
        </Button>
      </div>
      {errorMsg && <span className="text-xs text-destructive">{errorMsg}</span>}
    </form>
  );
}

function ModelGroupDetail({ group }: { group: TpmAllocationModelGroup }) {
  const { t } = useTranslation();
  const hasTopology = group.deployments.length > 0 || group.aliases.length > 0 || group.fallbacks.length > 0;

  return (
    <div className="space-y-4 bg-muted/30 p-4">
      {hasTopology && (
        <div className="grid gap-3 md:grid-cols-3">
          <div className="rounded-lg border bg-card p-3">
            <p className="text-xs font-medium text-muted-foreground">
              {t("usage.pageView.tpmAllocation.deploymentsHeading", { count: group.deployments.length })}
            </p>
            {group.deployments.length === 0 ? (
              <p className="mt-1 text-xs text-muted-foreground">{t("usage.pageView.tpmAllocation.noDeployments")}</p>
            ) : (
              <ul className="mt-1.5 space-y-1 text-xs">
                {group.deployments.map((dep) => (
                  <li key={dep.model_id} className="flex items-center justify-between gap-2">
                    <span className="truncate font-mono">{dep.litellm_model || dep.model_name}</span>
                    {dep.provider && (
                      <Badge variant="outline" className="text-[10px]">
                        {dep.provider}
                      </Badge>
                    )}
                  </li>
                ))}
              </ul>
            )}
          </div>
          <div className="rounded-lg border bg-card p-3">
            <p className="text-xs font-medium text-muted-foreground">
              {t("usage.pageView.tpmAllocation.aliasesHeading", { count: group.aliases.length })}
            </p>
            {group.aliases.length === 0 ? (
              <p className="mt-1 text-xs text-muted-foreground">{t("usage.pageView.tpmAllocation.noAliases")}</p>
            ) : (
              <ul className="mt-1.5 space-y-1 text-xs">
                {group.aliases.map((alias) => (
                  <li key={alias.alias}>
                    <span className="font-mono font-medium">{alias.alias}</span>
                    <p className="text-muted-foreground">{alias.note}</p>
                  </li>
                ))}
              </ul>
            )}
          </div>
          <div className="rounded-lg border bg-card p-3">
            <p className="text-xs font-medium text-muted-foreground">
              {t("usage.pageView.tpmAllocation.fallbacksHeading", { count: group.fallbacks.length })}
            </p>
            {group.fallbacks.length === 0 ? (
              <p className="mt-1 text-xs text-muted-foreground">{t("usage.pageView.tpmAllocation.noFallbacks")}</p>
            ) : (
              <ul className="mt-1.5 space-y-1 text-xs">
                {group.fallbacks.map((fb, idx) => (
                  <li key={`${fb.target_model_group}-${fb.fallback_type}-${idx}`}>
                    <span className="font-mono font-medium">{fb.target_model_group}</span>{" "}
                    <Badge variant="outline" className="text-[10px]">
                      {fb.fallback_type}
                    </Badge>
                    <p className="text-muted-foreground">{fb.note}</p>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </div>
      )}

      <div>
        <h4 className="mb-2 text-xs font-semibold tracking-wide text-muted-foreground uppercase">
          {t("usage.pageView.tpmAllocation.perKeyHeading", { count: group.keys.length })}
        </h4>
        {group.keys.length === 0 ? (
          <p className="rounded-lg border bg-card p-3 text-xs text-muted-foreground">
            {t("usage.pageView.tpmAllocation.noPerKeyLimits")}
          </p>
        ) : (
          <div className="overflow-x-auto rounded-lg border bg-card">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>{t("usage.pageView.tpmAllocation.colKey")}</TableHead>
                  <TableHead>{t("usage.pageView.tpmAllocation.colTeam")}</TableHead>
                  <TableHead className="text-right">{t("usage.pageView.tpmAllocation.colGrantedTpm")}</TableHead>
                  <TableHead className="text-right">{t("usage.pageView.tpmAllocation.colPeakTpm")}</TableHead>
                  <TableHead className="text-right">{t("usage.pageView.tpmAllocation.colMedianTpm")}</TableHead>
                  <TableHead>{t("usage.pageView.tpmAllocation.colPeakUtilization")}</TableHead>
                  <TableHead className="text-right">{t("usage.pageView.tpmAllocation.col429s")}</TableHead>
                  <TableHead>{t("usage.pageView.tpmAllocation.colStatus")}</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {group.keys.map((entry) => {
                  const badge = keyStatusBadge(entry);
                  return (
                    <TableRow key={`${entry.api_key}-${entry.limit_key}`}>
                      <TableCell>
                        <div className="font-medium">
                          {entry.key_alias || entry.key_name || entry.api_key.slice(0, 12)}
                        </div>
                        {entry.bucket_note && <p className="text-xs text-muted-foreground">{entry.bucket_note}</p>}
                      </TableCell>
                      <TableCell className="text-muted-foreground">
                        {entry.team_alias || entry.team_id || "—"}
                      </TableCell>
                      <TableCell className="text-right tabular-nums">{formatTpm(entry.tpm_limit)}</TableCell>
                      <TableCell className="text-right tabular-nums">{formatTpm(entry.peak_tpm)}</TableCell>
                      <TableCell className="text-right tabular-nums">{formatTpm(entry.median_tpm)}</TableCell>
                      <TableCell>
                        <UtilizationBar
                          pct={entry.peak_utilization_pct}
                          isOver={entry.peak_utilization_pct >= 90 || entry.rate_limit_429_count > 0}
                        />
                      </TableCell>
                      <TableCell className="text-right tabular-nums">
                        {entry.rate_limit_429_count > 0 ? (
                          <span className="font-semibold text-destructive">
                            {entry.rate_limit_429_count.toLocaleString()}
                          </span>
                        ) : (
                          0
                        )}
                      </TableCell>
                      <TableCell>
                        <Badge variant={badge.variant}>{t(KEY_STATUS_I18N[badge.label])}</Badge>
                      </TableCell>
                    </TableRow>
                  );
                })}
              </TableBody>
            </Table>
          </div>
        )}
      </div>

      {group.teams.length > 0 && (
        <div>
          <h4 className="mb-2 text-xs font-semibold tracking-wide text-muted-foreground uppercase">
            {t("usage.pageView.tpmAllocation.teamLimitsHeading", { count: group.teams.length })}
          </h4>
          <div className="overflow-x-auto rounded-lg border bg-card">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>{t("usage.pageView.tpmAllocation.colTeam")}</TableHead>
                  <TableHead>{t("usage.pageView.tpmAllocation.colConfiguredKey")}</TableHead>
                  <TableHead className="text-right">{t("usage.pageView.tpmAllocation.colGrantedTeamTpm")}</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {group.teams.map((team) => (
                  <TableRow key={`${team.team_id}-${team.limit_key}`}>
                    <TableCell className="font-medium">{team.team_alias || team.team_id}</TableCell>
                    <TableCell className="font-mono text-xs text-muted-foreground">{team.limit_key}</TableCell>
                    <TableCell className="text-right tabular-nums">{formatTpm(team.tpm_limit)}</TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </div>
        </div>
      )}
    </div>
  );
}

interface TpmAllocationSummary {
  total_model_groups: number;
  total_granted_tpm: number;
  total_provider_quota: number;
  over_allocated_groups: number;
  total_429_count: number;
  underutilized_key_count: number;
}

function TpmAllocationSummaryStrip({
  summary,
  thresholdPct,
}: {
  summary: TpmAllocationSummary | undefined;
  thresholdPct: number;
}) {
  const { t } = useTranslation();
  const quotaHint =
    summary && summary.over_allocated_groups > 0
      ? t("usage.pageView.tpmAllocation.overAllocatedCount", { count: summary.over_allocated_groups })
      : undefined;
  const providerQuotaValue =
    summary && summary.total_provider_quota > 0 ? formatTpm(summary.total_provider_quota) : "—";

  return (
    <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
      <div className="rounded-xl border bg-card p-4">
        <Stat
          label={t("usage.pageView.tpmAllocation.statModelGroups")}
          value={summary ? summary.total_model_groups.toLocaleString() : "—"}
        />
      </div>
      <div className="rounded-xl border bg-card p-4">
        <Stat
          label={t("usage.pageView.tpmAllocation.statTotalGranted")}
          value={summary ? formatTpm(summary.total_granted_tpm) : "—"}
        />
      </div>
      <div className="rounded-xl border bg-card p-4">
        <Stat label={t("usage.pageView.tpmAllocation.statProviderQuota")} value={providerQuotaValue} hint={quotaHint} />
      </div>
      <div className="rounded-xl border bg-card p-4">
        <Stat
          label={t("usage.pageView.tpmAllocation.stat429Hits")}
          value={summary ? summary.total_429_count.toLocaleString() : "—"}
        />
      </div>
      <div className="rounded-xl border bg-card p-4">
        <Stat
          label={t("usage.pageView.tpmAllocation.statUnderutilizedKeys")}
          value={summary ? summary.underutilized_key_count.toLocaleString() : "—"}
          hint={t("usage.pageView.tpmAllocation.peakThresholdNote", { threshold: thresholdPct })}
        />
      </div>
    </div>
  );
}

export function TpmAllocationTab({ startDate, endDate }: TpmAllocationTabProps) {
  const { t } = useTranslation();
  const { accessToken, userRole } = useAuthorized();
  const [thresholdPct, setThresholdPct] = useState<number>(20);
  const [searchQuery, setSearchQuery] = useState("");
  const [filter, setFilter] = useState<TpmAllocationFilter>("all");
  const [expandedGroups, setExpandedGroups] = useState<Record<string, boolean>>({});

  const isAdmin = proxyAdminTierRoles.includes(userRole || "");
  const canEditQuota = userRole === "Admin" || userRole === "proxy_admin";

  const { data, isLoading, isError, refetch, isFetching } = $api.useQuery(
    "get",
    "/tpm-allocation/activity",
    {
      params: {
        query: {
          start_date: startDate,
          end_date: endDate,
          underutilized_threshold_pct: thresholdPct,
        },
      },
    },
    {
      enabled: Boolean(accessToken) && isAdmin,
      retry: false,
    },
  );

  const visibleGroups = useMemo(
    () => filterModelGroups(data?.model_groups ?? [], searchQuery, filter),
    [data?.model_groups, searchQuery, filter],
  );

  const toggleGroup = (name: string) => {
    setExpandedGroups((prev) => ({ ...prev, [name]: !prev[name] }));
  };

  if (!isAdmin) {
    return (
      <Alert className="mt-4">
        <AlertCircle className="size-4" />
        <AlertTitle>{t("usage.pageView.tpmAllocation.adminOnlyTitle")}</AlertTitle>
        <AlertDescription>{t("usage.pageView.tpmAllocation.adminOnlyDescription")}</AlertDescription>
      </Alert>
    );
  }

  return (
    <div className="mt-2 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          <div className="relative w-64">
            <Search className="pointer-events-none absolute top-2.5 left-2.5 size-4 text-muted-foreground" />
            <Input
              aria-label={t("usage.pageView.tpmAllocation.searchLabel")}
              placeholder={t("usage.pageView.tpmAllocation.searchPlaceholder")}
              className="pl-8"
              value={searchQuery}
              onChange={(event) => setSearchQuery(event.target.value)}
            />
          </div>
          <Segmented
            label={t("usage.pageView.tpmAllocation.filterLabel")}
            value={filter}
            options={[
              { value: "all", label: t("usage.pageView.tpmAllocation.filterAll") },
              { value: "throttled", label: t("usage.pageView.tpmAllocation.filterThrottled") },
              { value: "over-allocated", label: t("usage.pageView.tpmAllocation.filterOverAllocated") },
              { value: "underutilized", label: t("usage.pageView.tpmAllocation.filterUnderutilized") },
            ]}
            onChange={(value) => setFilter(value as TpmAllocationFilter)}
          />
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs font-medium text-muted-foreground">
            {t("usage.pageView.tpmAllocation.underutilizedPrefix")}
          </span>
          <Segmented
            label={t("usage.pageView.tpmAllocation.thresholdLabel")}
            value={String(thresholdPct)}
            options={UNDERUTILIZED_THRESHOLD_OPTIONS.map((pct) => ({
              value: String(pct),
              label: `${pct}%`,
            }))}
            onChange={(value) => setThresholdPct(Number(value))}
          />
          <Button type="button" variant="outline" size="sm" onClick={() => refetch()} disabled={isFetching}>
            <RefreshCw className={cn("mr-1.5 size-3.5", isFetching && "animate-spin")} />
            {t("usage.pageView.tpmAllocation.refresh")}
          </Button>
        </div>
      </div>

      {isError && (
        <Alert variant="destructive">
          <AlertCircle className="size-4" />
          <AlertTitle>{t("usage.pageView.tpmAllocation.loadErrorTitle")}</AlertTitle>
          <AlertDescription>{t("usage.pageView.tpmAllocation.loadErrorDescription")}</AlertDescription>
        </Alert>
      )}

      <TpmAllocationSummaryStrip summary={data?.summary} thresholdPct={thresholdPct} />

      <Panel
        title={t("usage.pageView.tpmAllocation.panelTitle")}
        subtitle={t("usage.pageView.tpmAllocation.panelSubtitle")}
      >
        {isLoading && (
          <div className="p-4">
            <ChartSkeleton className="h-56" />
          </div>
        )}
        {!isLoading && visibleGroups.length === 0 && (
          <div className="p-8 text-center text-sm text-muted-foreground">
            {t("usage.pageView.tpmAllocation.emptyMatch")}
          </div>
        )}
        {!isLoading && visibleGroups.length > 0 && (
          <div className="overflow-x-auto">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead className="w-8" />
                  <TableHead>{t("usage.pageView.tpmAllocation.colModelGroup")}</TableHead>
                  <TableHead className="text-right">{t("usage.pageView.tpmAllocation.colGrantedTpm")}</TableHead>
                  <TableHead>{t("usage.pageView.tpmAllocation.colProviderQuota")}</TableHead>
                  <TableHead>{t("usage.pageView.tpmAllocation.colGrantedVsQuota")}</TableHead>
                  <TableHead className="text-right">{t("usage.pageView.tpmAllocation.colPeakMedianTpm")}</TableHead>
                  <TableHead>{t("usage.pageView.tpmAllocation.colUsedVsQuota")}</TableHead>
                  <TableHead className="text-right">{t("usage.pageView.tpmAllocation.col429s")}</TableHead>
                  <TableHead className="text-right">{t("usage.pageView.tpmAllocation.colUnderutilized")}</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {visibleGroups.map((group) => {
                  const isExpanded = Boolean(expandedGroups[group.model_group]);
                  const overAllocated = isGroupOverAllocated(group);
                  return (
                    <React.Fragment key={group.model_group}>
                      <TableRow
                        className="cursor-pointer hover:bg-muted/50"
                        onClick={() => toggleGroup(group.model_group)}
                      >
                        <TableCell>
                          <Button
                            type="button"
                            variant="ghost"
                            size="icon"
                            className="size-6"
                            aria-label={
                              isExpanded
                                ? t("usage.pageView.tpmAllocation.collapseGroup", { group: group.model_group })
                                : t("usage.pageView.tpmAllocation.expandGroup", { group: group.model_group })
                            }
                            aria-expanded={isExpanded}
                          >
                            {isExpanded ? <ChevronDown className="size-4" /> : <ChevronRight className="size-4" />}
                          </Button>
                        </TableCell>
                        <TableCell>
                          <div className="flex flex-wrap items-center gap-1.5">
                            <span className="font-mono text-sm font-medium">{group.model_group}</span>
                            {group.deployments.length > 1 && (
                              <Badge variant="outline" className="text-[10px]">
                                {t("usage.pageView.tpmAllocation.deploymentsBadge", {
                                  count: group.deployments.length,
                                })}
                              </Badge>
                            )}
                            {group.aliases.length > 0 && (
                              <Badge variant="secondary" className="text-[10px]">
                                {t("usage.pageView.tpmAllocation.aliasesBadge", { count: group.aliases.length })}
                              </Badge>
                            )}
                            {group.fallbacks.length > 0 && (
                              <Badge variant="outline" className="text-[10px]">
                                {t("usage.pageView.tpmAllocation.fallbacksBadge", { count: group.fallbacks.length })}
                              </Badge>
                            )}
                            {overAllocated && (
                              <Badge variant="destructive" className="text-[10px]">
                                {t("usage.pageView.tpmAllocation.overAllocatedBadge")}
                              </Badge>
                            )}
                          </div>
                        </TableCell>
                        <TableCell className="text-right tabular-nums">
                          <div className="font-medium">{formatTpm(group.total_granted_tpm)}</div>
                          <div className="text-xs text-muted-foreground">
                            {t("usage.pageView.tpmAllocation.keysTeamsRatio", {
                              keys: group.keys.length,
                              teams: group.teams.length,
                            })}
                          </div>
                        </TableCell>
                        <TableCell>
                          <QuotaEditor
                            modelGroup={group.model_group}
                            currentQuota={group.provider_tpm_quota}
                            canEdit={canEditQuota}
                            onSaved={() => {
                              void refetch();
                            }}
                          />
                        </TableCell>
                        <TableCell>
                          <UtilizationBar pct={group.granted_vs_quota_pct} isOver={overAllocated} />
                        </TableCell>
                        <TableCell className="text-right tabular-nums">
                          <div className="font-medium">{formatTpm(group.peak_tpm)}</div>
                          <div className="text-xs text-muted-foreground">
                            {t("usage.pageView.tpmAllocation.medianShort", { value: formatTpm(group.median_tpm) })}
                          </div>
                        </TableCell>
                        <TableCell>
                          <UtilizationBar pct={group.used_vs_quota_pct} isOver={(group.used_vs_quota_pct ?? 0) >= 90} />
                        </TableCell>
                        <TableCell className="text-right tabular-nums">
                          {group.total_429_count > 0 ? (
                            <span className="font-semibold text-destructive">
                              {group.total_429_count.toLocaleString()}
                            </span>
                          ) : (
                            0
                          )}
                        </TableCell>
                        <TableCell className="text-right tabular-nums">
                          {group.underutilized_key_count > 0 ? (
                            <Badge variant="secondary">{group.underutilized_key_count}</Badge>
                          ) : (
                            0
                          )}
                        </TableCell>
                      </TableRow>
                      {isExpanded && (
                        <TableRow>
                          <TableCell colSpan={9} className="p-0">
                            <ModelGroupDetail group={group} />
                          </TableCell>
                        </TableRow>
                      )}
                    </React.Fragment>
                  );
                })}
              </TableBody>
            </Table>
          </div>
        )}
      </Panel>
    </div>
  );
}
