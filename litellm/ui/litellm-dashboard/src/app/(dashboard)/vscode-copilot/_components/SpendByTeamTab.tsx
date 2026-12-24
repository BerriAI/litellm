"use client";

import { Download } from "lucide-react";
import { useTranslation } from "react-i18next";

import { useVSCodeCopilotTeamSpend } from "@/app/(dashboard)/hooks/vscodeCopilot/useVSCodeCopilotTeamSpend";
import { downloadBlob } from "@/components/EntityUsageExport/utils";
import { ErrorState } from "@/components/shared/ErrorState";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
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
import { extractProxyErrorMessage } from "@/lib/http/client";
import PeriodLabel from "./PeriodLabel";
import StatCard from "./StatCard";
import { shareOfSpend, type TeamSpend, teamName, teamSpendCsv, teamSpendTotals } from "./teamSpendRows";

const COLUMN_COUNT = 5;

const downloadCsv = (rows: readonly TeamSpend[], start: string, end: string) =>
  downloadBlob(
    new Blob([teamSpendCsv(rows)], { type: "text/csv;charset=utf-8;" }),
    `vscode-copilot-spend-by-team_${start}_${end}.csv`,
  );

function SpendSkeleton() {
  return (
    <div className="flex flex-col gap-6" aria-busy="true">
      <div className="grid gap-4 sm:grid-cols-3">
        {Array.from({ length: 3 }, (_, index) => (
          <Skeleton key={index} className="h-[86px] rounded-xl" />
        ))}
      </div>
      <Skeleton className="h-72 rounded-xl" />
    </div>
  );
}

export default function SpendByTeamTab() {
  const { t } = useTranslation();
  const spendQuery = useVSCodeCopilotTeamSpend();

  if (spendQuery.isError) {
    return (
      <ErrorState
        title={t("vscodeCopilot.spend.loadError")}
        message={extractProxyErrorMessage(spendQuery.error)}
        onRetry={() => void spendQuery.refetch()}
      />
    );
  }
  if (spendQuery.isPending) return <SpendSkeleton />;

  const { teams, start_date, end_date } = spendQuery.data;
  const totals = teamSpendTotals(teams);
  const usd = (value: number) => t("format.usd", { val: value, minimumFractionDigits: 2, maximumFractionDigits: 4 });
  const integer = (value: number) => t("format.number", { val: value });
  const percent = (value: number) => t("format.number", { val: value, style: "percent", maximumFractionDigits: 1 });

  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <PeriodLabel start={start_date} end={end_date} />
        <Button size="sm" disabled={teams.length === 0} onClick={() => downloadCsv(teams, start_date, end_date)}>
          <Download />
          {t("vscodeCopilot.spend.export")}
        </Button>
      </div>
      <div className="grid gap-4 sm:grid-cols-3">
        <StatCard value={usd(totals.spend)} label={t("vscodeCopilot.spend.stats.spend")} />
        <StatCard value={integer(totals.requests)} label={t("vscodeCopilot.spend.stats.requests")} />
        <StatCard value={integer(totals.teams)} label={t("vscodeCopilot.spend.stats.teams")} />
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
                <TableHead className="w-56">{t("vscodeCopilot.spend.columns.share")}</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {teams.length === 0 && (
                <TableRow>
                  <TableCell colSpan={COLUMN_COUNT} className="h-24 text-center text-muted-foreground">
                    {t("vscodeCopilot.spend.empty")}
                  </TableCell>
                </TableRow>
              )}
              {teams.map((row) => {
                const name = teamName(row) ?? t("vscodeCopilot.spend.noTeam");
                const share = shareOfSpend(row.spend, totals.spend);
                return (
                  <TableRow key={row.team_id ?? ""}>
                    <TableCell className="font-medium text-foreground">{name}</TableCell>
                    <TableCell className={NUMERIC_CELL_CLASS}>{integer(row.developers)}</TableCell>
                    <TableCell className={NUMERIC_CELL_CLASS}>{integer(row.requests)}</TableCell>
                    <TableCell className={NUMERIC_CELL_CLASS}>{usd(row.spend)}</TableCell>
                    <TableCell>
                      <div className="flex items-center gap-3">
                        <div
                          role="meter"
                          aria-label={name}
                          aria-valuemin={0}
                          aria-valuemax={100}
                          aria-valuenow={Math.round(share * 100)}
                          className="h-1.5 flex-1 overflow-hidden rounded-full bg-muted"
                        >
                          <div className="h-full rounded-full bg-primary" style={{ width: `${share * 100}%` }} />
                        </div>
                        <span className="w-12 text-right tabular-nums text-muted-foreground">{percent(share)}</span>
                      </div>
                    </TableCell>
                  </TableRow>
                );
              })}
            </TableBody>
            {teams.length > 0 && (
              <TableFooter>
                <TableRow>
                  <TableCell className="font-semibold">{t("vscodeCopilot.spend.total")}</TableCell>
                  <TableCell />
                  <TableCell className={NUMERIC_CELL_CLASS}>{integer(totals.requests)}</TableCell>
                  <TableCell className={NUMERIC_CELL_CLASS}>{usd(totals.spend)}</TableCell>
                  <TableCell className="tabular-nums text-muted-foreground">
                    {percent(shareOfSpend(totals.spend, totals.spend))}
                  </TableCell>
                </TableRow>
              </TableFooter>
            )}
          </Table>
        </CardContent>
      </Card>
    </div>
  );
}
