"use client";

import React, { useEffect, useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { Info, RefreshCw } from "lucide-react";

import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";

import {
  fetchAgentPolicyFleetStatus,
  type AgentPolicyScopeType,
  type FleetItemStatus,
  type FleetStatusResponse,
  type FleetSyncStatus,
} from "./agentPolicyApi";

type StatusFilter = "all" | FleetSyncStatus;

const STATUS_FILTERS: readonly StatusFilter[] = ["all", "on_latest", "stale", "never_fetched"];

export interface FleetStatusPanelProps {
  accessToken: string | null;
  scopeType: AgentPolicyScopeType;
  scopeId: string;
  reloadNonce: number;
  onRefresh: () => void;
}

function shortChecksum(value?: string | null): string {
  if (!value) return "—";
  return value.length > 14 ? `${value.slice(0, 14)}…` : value;
}

function formatTimestamp(iso?: string | null): string {
  if (!iso) return "—";
  const parsed = new Date(iso);
  return Number.isNaN(parsed.getTime()) ? iso : parsed.toLocaleString();
}

function matchesSearch(item: FleetItemStatus, needle: string): boolean {
  if (!needle) return true;
  const haystacks = [item.key_alias, item.key_hash, item.user_id, item.team_id, item.fetched_checksum];
  return haystacks.some((field) => Boolean(field && field.toLowerCase().includes(needle)));
}

function StatusBadge({ status }: { status: FleetSyncStatus }) {
  const { t } = useTranslation();
  if (status === "on_latest") {
    return <Badge variant="secondary">{t("agentPolicies.fleet.statusOnLatest")}</Badge>;
  }
  if (status === "stale") {
    return <Badge variant="destructive">{t("agentPolicies.fleet.statusStale")}</Badge>;
  }
  return <Badge variant="outline">{t("agentPolicies.fleet.statusNeverFetched")}</Badge>;
}

export default function FleetStatusPanel({
  accessToken,
  scopeType,
  scopeId,
  reloadNonce,
  onRefresh,
}: FleetStatusPanelProps) {
  const { t } = useTranslation();
  const [fleet, setFleet] = useState<FleetStatusResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [statusFilter, setStatusFilter] = useState<StatusFilter>("all");
  const [search, setSearch] = useState<string>("");

  const canFetch = Boolean(accessToken) && (scopeType === "global" || Boolean(scopeId));

  useEffect(() => {
    if (!accessToken || !canFetch) return;
    let cancelled = false;
    fetchAgentPolicyFleetStatus(accessToken, {
      scope_type: scopeType,
      scope_id: scopeId,
      harness: "claude_code",
    })
      .then((res) => {
        if (cancelled) return;
        setFleet(res);
        setError(null);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setFleet(null);
        setError(err instanceof Error ? err.message : t("agentPolicies.fleet.loadErrorFallback"));
      });
    return () => {
      cancelled = true;
    };
  }, [accessToken, canFetch, scopeType, scopeId, reloadNonce, t]);

  const visibleFleet = canFetch ? fleet : null;
  const visibleError = canFetch ? error : null;

  const filteredItems = useMemo(() => {
    const items = visibleFleet?.items ?? [];
    const needle = search.trim().toLowerCase();
    return items.filter(
      (item) => (statusFilter === "all" || item.status === statusFilter) && matchesSearch(item, needle),
    );
  }, [visibleFleet, statusFilter, search]);

  return (
    <Card>
      <CardHeader>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <CardTitle className="text-base">{t("agentPolicies.fleet.title")}</CardTitle>
            <CardDescription>{t("agentPolicies.fleet.description")}</CardDescription>
          </div>
          <Button type="button" variant="outline" size="sm" onClick={onRefresh}>
            <RefreshCw className="mr-1.5 h-3.5 w-3.5" />
            {t("agentPolicies.refresh")}
          </Button>
        </div>
      </CardHeader>
      <CardContent className="space-y-4">
        <Alert>
          <Info className="h-4 w-4" />
          <AlertTitle>{t("agentPolicies.fleet.semanticsTitle")}</AlertTitle>
          <AlertDescription>{t("agentPolicies.fleet.semanticsBody")}</AlertDescription>
        </Alert>

        {!canFetch && (
          <p className="text-xs text-muted-foreground">
            {t("agentPolicies.fleet.selectScopeHint", { scope: scopeType })}
          </p>
        )}

        {visibleError && (
          <Alert variant="destructive">
            <AlertTitle>{t("agentPolicies.fleet.loadErrorTitle")}</AlertTitle>
            <AlertDescription>{visibleError}</AlertDescription>
          </Alert>
        )}

        {visibleFleet && (
          <>
            <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
              <div className="rounded-md border p-3">
                <p className="text-xs text-muted-foreground">{t("agentPolicies.fleet.targeted")}</p>
                <p className="mt-1 text-2xl font-semibold">{visibleFleet.targeted}</p>
              </div>
              <div className="rounded-md border p-3">
                <p className="text-xs text-muted-foreground">{t("agentPolicies.fleet.onLatest")}</p>
                <p className="mt-1 text-2xl font-semibold">{visibleFleet.on_latest}</p>
              </div>
              <div className="rounded-md border p-3">
                <p className="text-xs text-muted-foreground">{t("agentPolicies.fleet.stale")}</p>
                <p className="mt-1 text-2xl font-semibold">{visibleFleet.stale}</p>
              </div>
              <div className="rounded-md border p-3">
                <p className="text-xs text-muted-foreground">{t("agentPolicies.fleet.neverFetched")}</p>
                <p className="mt-1 text-2xl font-semibold">{visibleFleet.never_fetched}</p>
              </div>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-1.5">
                {STATUS_FILTERS.map((filterKey) => (
                  <Button
                    key={filterKey}
                    type="button"
                    size="sm"
                    variant={statusFilter === filterKey ? "default" : "outline"}
                    onClick={() => setStatusFilter(filterKey)}
                  >
                    {filterKey === "all" && t("agentPolicies.fleet.filterAll")}
                    {filterKey === "on_latest" && t("agentPolicies.fleet.onLatest")}
                    {filterKey === "stale" && t("agentPolicies.fleet.stale")}
                    {filterKey === "never_fetched" && t("agentPolicies.fleet.neverFetched")}
                  </Button>
                ))}
              </div>
              <div className="flex items-center gap-3">
                {visibleFleet.current_checksum && (
                  <span className="font-mono text-xs text-muted-foreground">
                    {t("agentPolicies.fleet.currentChecksum", {
                      checksum: shortChecksum(visibleFleet.current_checksum),
                    })}
                  </span>
                )}
                <Input
                  aria-label={t("agentPolicies.fleet.searchPlaceholder")}
                  placeholder={t("agentPolicies.fleet.searchPlaceholder")}
                  value={search}
                  onChange={(e) => setSearch(e.target.value)}
                  className="h-8 w-56 text-xs"
                />
              </div>
            </div>

            {filteredItems.length === 0 ? (
              <p className="text-xs text-muted-foreground">{t("agentPolicies.fleet.emptyState")}</p>
            ) : (
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>{t("agentPolicies.fleet.colKey")}</TableHead>
                    <TableHead>{t("agentPolicies.fleet.colUser")}</TableHead>
                    <TableHead>{t("agentPolicies.fleet.colTeam")}</TableHead>
                    <TableHead>{t("agentPolicies.fleet.colChecksum")}</TableHead>
                    <TableHead>{t("agentPolicies.fleet.colLastFetched")}</TableHead>
                    <TableHead>{t("agentPolicies.fleet.colStatus")}</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {filteredItems.map((item) => (
                    <TableRow key={item.key_hash}>
                      <TableCell className="font-mono text-xs">
                        {item.key_alias ?? shortChecksum(item.key_hash)}
                      </TableCell>
                      <TableCell className="text-xs">{item.user_id ?? "—"}</TableCell>
                      <TableCell className="text-xs">{item.team_id ?? "—"}</TableCell>
                      <TableCell className="font-mono text-xs">{shortChecksum(item.fetched_checksum)}</TableCell>
                      <TableCell className="text-xs">{formatTimestamp(item.last_fetched_at)}</TableCell>
                      <TableCell>
                        <StatusBadge status={item.status} />
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            )}
          </>
        )}
      </CardContent>
    </Card>
  );
}
