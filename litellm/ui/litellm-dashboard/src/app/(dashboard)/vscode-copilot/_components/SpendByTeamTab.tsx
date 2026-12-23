"use client";

import { Download } from "lucide-react";
import { useTranslation } from "react-i18next";

import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import {
  NUMERIC_CELL_CLASS,
  Table,
  TableBody,
  TableCell,
  TableFooter,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { ROLLOUT, STATUS_COUNTS, TEAM_SPEND } from "./mockData";
import StatCard from "./StatCard";

const usd = new Intl.NumberFormat("en-US", { style: "currency", currency: "USD" });
const integer = new Intl.NumberFormat("en-US");
const percent = new Intl.NumberFormat("en-US", { style: "percent", maximumFractionDigits: 1 });

const downloadCsv = () => {
  const lines = [
    "team,connected_developers,requests,spend_usd,spend_per_developer_usd",
    ...TEAM_SPEND.map((row) =>
      [row.team, row.developers, row.requests, row.spend.toFixed(2), (row.spend / row.developers).toFixed(2)].join(","),
    ),
  ];
  const url = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/csv" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = "vscode-copilot-spend-by-team.csv";
  link.click();
  URL.revokeObjectURL(url);
};

export default function SpendByTeamTab() {
  const { t } = useTranslation();
  const spend = TEAM_SPEND.reduce((sum, row) => sum + row.spend, 0);
  const requests = TEAM_SPEND.reduce((sum, row) => sum + row.requests, 0);
  const developers = TEAM_SPEND.reduce((sum, row) => sum + row.developers, 0);

  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <p className="text-sm text-muted-foreground">
          {t("vscodeCopilot.spend.period", { range: `${ROLLOUT.period} · ${ROLLOUT.organization}` })}
        </p>
        <Button size="sm" onClick={downloadCsv}>
          <Download />
          {t("vscodeCopilot.spend.export")}
        </Button>
      </div>
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard value={usd.format(spend)} label={t("vscodeCopilot.spend.stats.spend")} />
        <StatCard value={integer.format(requests)} label={t("vscodeCopilot.spend.stats.requests")} />
        <StatCard
          value={t("vscodeCopilot.spend.routedValue", {
            connected: STATUS_COUNTS.connected,
            total: ROLLOUT.developersInScope,
          })}
          label={t("vscodeCopilot.spend.stats.routed")}
          aside={
            <span className="text-sm font-medium text-emerald-600 dark:text-emerald-400">
              {percent.format(Math.round((STATUS_COUNTS.connected / ROLLOUT.developersInScope) * 100) / 100)}
            </span>
          }
        />
        <StatCard value={usd.format(spend / developers)} label={t("vscodeCopilot.spend.stats.avg")} />
      </div>
      <Card>
        <CardContent className="flex flex-col gap-4">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>{t("vscodeCopilot.spend.columns.team")}</TableHead>
                <TableHead className={NUMERIC_CELL_CLASS}>{t("vscodeCopilot.spend.columns.developers")}</TableHead>
                <TableHead className={NUMERIC_CELL_CLASS}>{t("vscodeCopilot.spend.columns.requests")}</TableHead>
                <TableHead className={NUMERIC_CELL_CLASS}>{t("vscodeCopilot.spend.columns.spend")}</TableHead>
                <TableHead className={NUMERIC_CELL_CLASS}>{t("vscodeCopilot.spend.columns.perDeveloper")}</TableHead>
                <TableHead className="w-56">{t("vscodeCopilot.spend.columns.share")}</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {TEAM_SPEND.map((row) => (
                <TableRow key={row.team}>
                  <TableCell className="font-medium text-foreground">{row.team}</TableCell>
                  <TableCell className={NUMERIC_CELL_CLASS}>{integer.format(row.developers)}</TableCell>
                  <TableCell className={NUMERIC_CELL_CLASS}>{integer.format(row.requests)}</TableCell>
                  <TableCell className={NUMERIC_CELL_CLASS}>{usd.format(row.spend)}</TableCell>
                  <TableCell className={NUMERIC_CELL_CLASS}>{usd.format(row.spend / row.developers)}</TableCell>
                  <TableCell>
                    <div className="flex items-center gap-3">
                      <div
                        role="meter"
                        aria-label={row.team}
                        aria-valuemin={0}
                        aria-valuemax={100}
                        aria-valuenow={Math.round((row.spend / spend) * 100)}
                        className="h-1.5 flex-1 overflow-hidden rounded-full bg-muted"
                      >
                        <div
                          className="h-full rounded-full bg-primary"
                          style={{ width: `${(row.spend / spend) * 100}%` }}
                        />
                      </div>
                      <span className="w-12 text-right tabular-nums text-muted-foreground">
                        {percent.format(row.spend / spend)}
                      </span>
                    </div>
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
            <TableFooter>
              <TableRow>
                <TableCell className="font-semibold">{t("vscodeCopilot.spend.total")}</TableCell>
                <TableCell className={NUMERIC_CELL_CLASS}>{integer.format(developers)}</TableCell>
                <TableCell className={NUMERIC_CELL_CLASS}>{integer.format(requests)}</TableCell>
                <TableCell className={NUMERIC_CELL_CLASS}>{usd.format(spend)}</TableCell>
                <TableCell className={NUMERIC_CELL_CLASS}>{usd.format(spend / developers)}</TableCell>
                <TableCell className="tabular-nums text-muted-foreground">{percent.format(1)}</TableCell>
              </TableRow>
            </TableFooter>
          </Table>
          <p className="text-sm text-muted-foreground">{t("vscodeCopilot.spend.note")}</p>
        </CardContent>
      </Card>
    </div>
  );
}
