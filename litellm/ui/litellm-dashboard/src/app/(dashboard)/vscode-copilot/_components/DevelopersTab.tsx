"use client";

import type { ParseKeys, TFunction } from "i18next";
import { parseAsStringLiteral, useQueryState } from "nuqs";
import { useState } from "react";
import { useTranslation } from "react-i18next";

import { useVSCodeCopilotDevelopers } from "@/app/(dashboard)/hooks/vscodeCopilot/useVSCodeCopilotDevelopers";
import { ErrorState } from "@/components/shared/ErrorState";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { extractProxyErrorMessage } from "@/lib/http/client";
import {
  type Developer,
  developerName,
  developerReason,
  developerStats,
  developerSubtitle,
  developerTeams,
  type DeveloperStatus,
  lastRequest,
  STATUS_FILTERS,
  type StatusFilter,
  statusCounts,
  visibleDevelopers,
} from "./developerRows";
import PeriodLabel from "./PeriodLabel";
import StatCard from "./StatCard";
import { formatUtcDay } from "./utcDay";

const STATUS_FILTER = parseAsStringLiteral(STATUS_FILTERS).withDefault("all");

const STATUS_LABEL: Record<DeveloperStatus, ParseKeys> = {
  connected: "vscodeCopilot.developers.status.connected",
  seat_not_connected: "vscodeCopilot.developers.status.seatNotConnected",
  failing: "vscodeCopilot.developers.status.failing",
};

const FILTER_LABEL: Record<StatusFilter, ParseKeys> = {
  all: "vscodeCopilot.developers.filters.all",
  ...STATUS_LABEL,
};

const STATUS_BADGE: Record<DeveloperStatus, string> = {
  connected: "bg-emerald-500/10 text-emerald-700 dark:text-emerald-400",
  seat_not_connected: "bg-amber-500/10 text-amber-700 dark:text-amber-400",
  failing: "bg-destructive/10 text-destructive",
};

const COLUMN_COUNT = 6;

const reasonText = (developer: Developer, t: TFunction): string => {
  const reason = developerReason(developer);
  if (reason === null) return "";
  if (reason.kind === "seat_not_connected") return t("vscodeCopilot.developers.reason.seatNotConnected");
  return t("vscodeCopilot.developers.reason.failing", {
    count: reason.failedRequests,
    date: formatUtcDay(t, reason.day),
  });
};

const lastRequestText = (developer: Developer, t: TFunction): string => {
  const last = lastRequest(developer);
  return last.kind === "time"
    ? t("format.date", { val: new Date(last.at), hour: "numeric", minute: "2-digit" })
    : formatUtcDay(t, last.day);
};

function DevelopersSkeleton() {
  return (
    <div className="flex flex-col gap-6" aria-busy="true">
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        {Array.from({ length: 4 }, (_, index) => (
          <Skeleton key={index} className="h-[86px] rounded-xl" />
        ))}
      </div>
      <Skeleton className="h-72 rounded-xl" />
    </div>
  );
}

const CONNECTED_SHARE_FORMAT = { style: "percent", maximumFractionDigits: 0, roundingMode: "floor" } as const;

export default function DevelopersTab({ onSeeSpend }: { onSeeSpend: () => void }) {
  const { t } = useTranslation();
  const developersQuery = useVSCodeCopilotDevelopers();
  const [filter, setFilter] = useQueryState("status", STATUS_FILTER);
  const [search, setSearch] = useState("");

  if (developersQuery.isError) {
    return (
      <ErrorState
        title={t("vscodeCopilot.developers.loadError")}
        message={extractProxyErrorMessage(developersQuery.error)}
        onRetry={() => void developersQuery.refetch()}
      />
    );
  }
  if (developersQuery.isPending) return <DevelopersSkeleton />;

  const { developers, start_date, end_date } = developersQuery.data;
  const stats = developerStats(developers);
  const counts = statusCounts(developers);
  const rows = visibleDevelopers(developers, filter, search);
  const percent = (value: number) => t("format.number", { val: value, ...CONNECTED_SHARE_FORMAT });
  const integer = (value: number) => t("format.number", { val: value });

  return (
    <div className="flex flex-col gap-6">
      <PeriodLabel start={start_date} end={end_date} />
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard value={integer(stats.developers)} label={t("vscodeCopilot.developers.stats.developers")} />
        <StatCard
          value={integer(stats.connected)}
          label={t("vscodeCopilot.developers.stats.connected")}
          aside={
            <span className="text-sm font-medium text-emerald-600 dark:text-emerald-400">
              {percent(stats.connectedShare)}
            </span>
          }
        />
        <StatCard value={integer(stats.needAttention)} label={t("vscodeCopilot.developers.stats.needAttention")} />
        <StatCard value={integer(stats.requests)} label={t("vscodeCopilot.developers.stats.requests")} />
      </div>
      <Card>
        <CardContent className="flex min-w-0 flex-col gap-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <ToggleGroup
              className="max-w-full flex-wrap"
              variant="outline"
              size="sm"
              value={[filter]}
              onValueChange={(next) => void setFilter(STATUS_FILTERS.find((value) => value === next[0]) ?? filter)}
            >
              {STATUS_FILTERS.map((value) => (
                <ToggleGroupItem key={value} value={value}>
                  {t(FILTER_LABEL[value])}
                  <span className="tabular-nums text-muted-foreground">{integer(counts[value])}</span>
                </ToggleGroupItem>
              ))}
            </ToggleGroup>
            <Input
              aria-label={t("vscodeCopilot.developers.search")}
              placeholder={t("vscodeCopilot.developers.search")}
              className="w-64 max-w-full"
              value={search}
              onChange={(event) => setSearch(event.target.value)}
            />
          </div>
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>{t("vscodeCopilot.developers.columns.developer")}</TableHead>
                <TableHead>{t("vscodeCopilot.developers.columns.team")}</TableHead>
                <TableHead>{t("vscodeCopilot.developers.columns.extension")}</TableHead>
                <TableHead>{t("vscodeCopilot.developers.columns.status")}</TableHead>
                <TableHead>{t("vscodeCopilot.developers.columns.reason")}</TableHead>
                <TableHead>{t("vscodeCopilot.developers.columns.lastRequest")}</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {rows.length === 0 && (
                <TableRow>
                  <TableCell colSpan={COLUMN_COUNT} className="h-24 text-center text-muted-foreground">
                    {t(developers.length === 0 ? "vscodeCopilot.developers.empty" : "vscodeCopilot.developers.noMatch")}
                  </TableCell>
                </TableRow>
              )}
              {rows.map((developer) => (
                <TableRow key={developer.user_id}>
                  <TableCell>
                    <div className="font-medium text-foreground">{developerName(developer)}</div>
                    {developerSubtitle(developer) && (
                      <div className="text-xs text-muted-foreground">{developerSubtitle(developer)}</div>
                    )}
                  </TableCell>
                  <TableCell className="whitespace-normal">{developerTeams(developer)}</TableCell>
                  <TableCell className="tabular-nums">{developer.extension_version ?? "-"}</TableCell>
                  <TableCell>
                    <Badge className={STATUS_BADGE[developer.status]}>{t(STATUS_LABEL[developer.status])}</Badge>
                  </TableCell>
                  <TableCell className="whitespace-normal text-muted-foreground">{reasonText(developer, t)}</TableCell>
                  <TableCell className="tabular-nums">{lastRequestText(developer, t)}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
          <div className="flex items-center justify-between text-sm text-muted-foreground">
            <span>{t("vscodeCopilot.developers.showing", { shown: rows.length, total: counts[filter] })}</span>
            <Button variant="link" size="sm" onClick={onSeeSpend}>
              {t("vscodeCopilot.developers.seeSpend")}
            </Button>
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
