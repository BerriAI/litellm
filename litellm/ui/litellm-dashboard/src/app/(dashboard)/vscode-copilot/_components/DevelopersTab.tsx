"use client";

import { useState } from "react";
import { useTranslation } from "react-i18next";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { DEVELOPERS, type DeveloperStatus, ROLLOUT, STATUS_COUNTS } from "./mockData";
import StatCard from "./StatCard";

const percent = new Intl.NumberFormat("en-US", { style: "percent", maximumFractionDigits: 0 });

type Filter = "all" | DeveloperStatus;

const FILTERS: readonly Filter[] = ["all", "connected", "notSignedIn", "seatNotConnected", "failing"];

const STATUS_BADGE: Record<DeveloperStatus, string> = {
  connected: "bg-emerald-500/10 text-emerald-700 dark:text-emerald-400",
  notSignedIn: "bg-muted text-muted-foreground",
  seatNotConnected: "bg-amber-500/10 text-amber-700 dark:text-amber-400",
  failing: "bg-destructive/10 text-destructive",
};

export default function DevelopersTab({ onSeeSpend }: { onSeeSpend: () => void }) {
  const { t } = useTranslation();
  const [filter, setFilter] = useState<Filter>("failing");
  const [search, setSearch] = useState("");

  const total = ROLLOUT.developersInScope;
  const connected = STATUS_COUNTS.connected;
  const count = (value: Filter) => (value === "all" ? total : STATUS_COUNTS[value]);
  const query = search.trim().toLowerCase();
  const matchesSearch = (developer: (typeof DEVELOPERS)[number]) =>
    query === "" || `${developer.name} ${developer.email} ${developer.team}`.toLowerCase().includes(query);
  const rows = DEVELOPERS.filter(
    (developer) => (filter === "all" || developer.status === filter) && matchesSearch(developer),
  );

  return (
    <div className="flex flex-col gap-6">
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard value={total} label={t("vscodeCopilot.developers.stats.inRollout")} />
        <StatCard
          value={connected}
          label={t("vscodeCopilot.developers.stats.connected")}
          aside={
            <span className="text-sm font-medium text-emerald-600 dark:text-emerald-400">
              {percent.format(connected / total)}
            </span>
          }
        />
        <StatCard value={total - connected} label={t("vscodeCopilot.developers.stats.needAttention")} />
        <StatCard value={ROLLOUT.bypassedRequests} label={t("vscodeCopilot.developers.stats.bypassed")} />
      </div>
      <Card>
        <CardContent className="flex min-w-0 flex-col gap-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <ToggleGroup
              className="max-w-full flex-wrap"
              variant="outline"
              size="sm"
              value={[filter]}
              onValueChange={(next) => setFilter(FILTERS.find((value) => value === next[0]) ?? filter)}
            >
              {FILTERS.map((value) => (
                <ToggleGroupItem key={value} value={value}>
                  {t(`vscodeCopilot.developers.filters.${value}`)}
                  <span className="tabular-nums text-muted-foreground">{count(value)}</span>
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
                <TableHead className="text-right">{t("vscodeCopilot.developers.columns.action")}</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {rows.length === 0 && (
                <TableRow>
                  <TableCell colSpan={7} className="h-24 text-center text-muted-foreground">
                    {t("vscodeCopilot.developers.empty")}
                  </TableCell>
                </TableRow>
              )}
              {rows.map((developer) => (
                <TableRow key={developer.email}>
                  <TableCell>
                    <div className="font-medium text-foreground">{developer.name}</div>
                    <div className="text-xs text-muted-foreground">{developer.email}</div>
                  </TableCell>
                  <TableCell>{developer.team}</TableCell>
                  <TableCell className="tabular-nums">{developer.extension}</TableCell>
                  <TableCell>
                    <Badge className={STATUS_BADGE[developer.status]}>
                      {t(`vscodeCopilot.developers.status.${developer.status}`)}
                    </Badge>
                  </TableCell>
                  <TableCell className="whitespace-normal text-muted-foreground">{developer.reason}</TableCell>
                  <TableCell className="tabular-nums">{developer.lastRequest}</TableCell>
                  <TableCell className="text-right">
                    {developer.action && (
                      <Button variant="outline" size="sm">
                        {developer.action}
                      </Button>
                    )}
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
          <div className="flex items-center justify-between text-sm text-muted-foreground">
            <span>
              {t("vscodeCopilot.developers.showing", {
                shown: rows.length,
                total: query === "" ? count(filter) : rows.length,
              })}
            </span>
            <Button variant="link" size="sm" onClick={onSeeSpend}>
              {t("vscodeCopilot.developers.seeSpend")}
            </Button>
          </div>
        </CardContent>
      </Card>
      <p className="text-xs text-muted-foreground">
        {t("vscodeCopilot.developers.updated", { time: ROLLOUT.updatedAt })}
      </p>
    </div>
  );
}
