"use client";

import type { ParseKeys } from "i18next";
import { ChevronDown, ChevronRight, Clock } from "lucide-react";
import { parseAsFloat, parseAsInteger, parseAsString, useQueryStates } from "nuqs";
import { Fragment, useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Spinner } from "@/components/ui/spinner";
import {
  NUMERIC_CELL_CLASS,
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { cn } from "@/lib/cva.config";
import { proxyAdminTierRoles } from "@/utils/roles";
import {
  CAPTURE_RATE_PROVIDERS,
  CAPTURE_RATE_PROVIDER_NAMES,
  DEFAULT_SETTLE_DAYS,
  DEFAULT_THRESHOLD,
  DEFAULT_UPPER_THRESHOLD,
  WINDOW_PRESETS,
  dailyChartRows,
  dayStatus,
  defaultWindow,
  finalTotals,
  formatRate,
  formatSignedUsd,
  formatUsd,
  gapDirection,
  lastFinalDay,
  overallTotals,
  pendingDays,
  toCaptureRateQuery,
  type CaptureRateProvider,
  type CaptureRateReport,
  type CaptureRateStatus,
  type ProviderOutcome,
  type ReconciledTotals,
} from "./captureRate";
import { ReconciliationChart } from "./ReconciliationChart";
import { useSpendCaptureRate } from "./useSpendCaptureRate";

const FILTERS = {
  start: parseAsString,
  end: parseAsString,
  threshold: parseAsFloat.withDefault(DEFAULT_THRESHOLD),
  upper: parseAsFloat.withDefault(DEFAULT_UPPER_THRESHOLD),
  settle: parseAsInteger.withDefault(DEFAULT_SETTLE_DAYS),
};

const STATUS_LABELS: Record<CaptureRateStatus, ParseKeys> = {
  healthy: "spendCaptureRate.status.healthy",
  below: "spendCaptureRate.status.below",
  above: "spendCaptureRate.status.above",
  no_bill: "spendCaptureRate.status.noBill",
};

const errorText = (error: unknown): string => (error instanceof Error ? error.message : String(error));
const GAP_CLASSES = { billedMore: "text-destructive", trackedMore: "text-success", none: "" } as const;
const GAP_NOTES = {
  billedMore: "spendCaptureRate.summary.gapUnder",
  trackedMore: "spendCaptureRate.summary.gapOver",
  none: "spendCaptureRate.summary.gapNone",
} as const;

const differenceClass = (difference: number): string => GAP_CLASSES[gapDirection(difference)];

interface ProviderState extends ProviderOutcome {
  loading: boolean;
  error: string | null;
  totals: ReconciledTotals | null;
}

function NoBill({ loading }: { loading: boolean }) {
  const { t } = useTranslation();
  if (!loading)
    return <span className="italic text-muted-foreground">{t("spendCaptureRate.summary.notConnected")}</span>;
  return (
    <span className="inline-flex items-center gap-1.5 italic text-muted-foreground">
      <Spinner role="presentation" aria-label={undefined} className="size-3" />
      {t("spendCaptureRate.summary.loading")}
    </span>
  );
}

function StatusBadge({ status }: { status: CaptureRateStatus }) {
  const { t } = useTranslation();
  const flagged = status === "below" || status === "above";
  return <Badge variant={flagged ? "destructive" : "secondary"}>{t(STATUS_LABELS[status])}</Badge>;
}

function SummaryCard({
  label,
  total,
  note,
  tone,
  states,
  value,
}: {
  label: string;
  total: string;
  note: string;
  tone?: string;
  states: readonly ProviderState[];
  value: (totals: ReconciledTotals) => { text: string; className?: string };
}) {
  const { t } = useTranslation();
  return (
    <Card aria-label={label}>
      <CardHeader>
        <CardDescription className="text-xs uppercase tracking-wide">{label}</CardDescription>
        <CardTitle className={cn("flex items-center gap-2 text-2xl tabular-nums", tone)}>
          {total}
          {states.some((state) => state.loading) && (
            <Spinner role="presentation" aria-label={undefined} className="text-muted-foreground" />
          )}
        </CardTitle>
        <p className={cn("text-xs text-muted-foreground", tone)}>{note}</p>
      </CardHeader>
      <CardContent>
        <ul className="space-y-1 border-t pt-2 text-xs">
          {states.map(({ provider, totals, loading }) => {
            const cell = totals === null ? null : value(totals);
            return (
              <li key={provider} className="flex items-center justify-between gap-3">
                <span className={cn(cell === null && "text-muted-foreground")}>
                  {CAPTURE_RATE_PROVIDER_NAMES[provider]}
                </span>
                {cell === null ? (
                  <NoBill loading={loading} />
                ) : (
                  <span className={cn("font-medium tabular-nums", cell.className)}>{cell.text}</span>
                )}
              </li>
            );
          })}
        </ul>
      </CardContent>
    </Card>
  );
}

function ProviderRows({
  state,
  report,
  totals,
  finalDay,
}: {
  state: ProviderState;
  report: CaptureRateReport;
  totals: ReconciledTotals;
  finalDay: string;
}) {
  const { t } = useTranslation();
  const [open, setOpen] = useState(false);
  const name = CAPTURE_RATE_PROVIDER_NAMES[state.provider];
  const Chevron = open ? ChevronDown : ChevronRight;
  return (
    <>
      <TableRow className="font-medium">
        <TableCell>
          <button
            type="button"
            className="flex items-center gap-1"
            aria-expanded={open}
            aria-label={t("spendCaptureRate.table.toggleDays", { provider: name })}
            onClick={() => setOpen(!open)}
          >
            <Chevron className="size-4" />
            {name}
          </button>
        </TableCell>
        <TableCell className={NUMERIC_CELL_CLASS}>{formatUsd(totals.tracked)}</TableCell>
        <TableCell className={NUMERIC_CELL_CLASS}>{formatUsd(totals.billed)}</TableCell>
        <TableCell className={cn(NUMERIC_CELL_CLASS, differenceClass(totals.difference))}>
          {formatSignedUsd(totals.difference)}
        </TableCell>
        <TableCell className={NUMERIC_CELL_CLASS}>{formatRate(totals.rate)}</TableCell>
        <TableCell>
          <StatusBadge status={dayStatus(totals.rate, report.threshold, report.upper_threshold)} />
        </TableCell>
      </TableRow>
      {open &&
        [...report.days].reverse().map((day) => {
          const pending = day.date > finalDay;
          const difference = day.provider_spend - day.captured_spend;
          return (
            <TableRow key={day.date} className={cn(pending && "text-muted-foreground")}>
              <TableCell className="pl-10">
                {day.date}
                {pending && <span className="ml-2 text-xs italic">{t("spendCaptureRate.table.notFinal")}</span>}
              </TableCell>
              <TableCell className={NUMERIC_CELL_CLASS}>{formatUsd(day.captured_spend)}</TableCell>
              <TableCell className={NUMERIC_CELL_CLASS}>{formatUsd(day.provider_spend)}</TableCell>
              {pending ? (
                <TableCell colSpan={3} className="text-right italic">
                  {t("spendCaptureRate.table.pending")}
                </TableCell>
              ) : (
                <>
                  <TableCell className={cn(NUMERIC_CELL_CLASS, differenceClass(difference))}>
                    {formatSignedUsd(difference)}
                  </TableCell>
                  <TableCell className={NUMERIC_CELL_CLASS}>{formatRate(day.capture_rate)}</TableCell>
                  <TableCell>
                    <StatusBadge status={dayStatus(day.capture_rate, report.threshold, report.upper_threshold)} />
                  </TableCell>
                </>
              )}
            </TableRow>
          );
        })}
    </>
  );
}

export default function ProviderCostReconciliation() {
  const { t } = useTranslation();
  const { userRole } = useAuthorized();
  const now = useMemo(() => new Date(), []);
  const initial = useMemo(() => defaultWindow(now), [now]);
  const [filters, setFilters] = useQueryStates(FILTERS);
  const start = filters.start ?? initial.start;
  const end = filters.end ?? initial.end;
  const settleDays = Math.max(0, filters.settle);
  const finalDay = lastFinalDay(now, settleDays);
  const query = toCaptureRateQuery({ ...filters, start, end });
  const openai = useSpendCaptureRate("openai", query);
  const bedrock = useSpendCaptureRate("bedrock", query);
  const azure = useSpendCaptureRate("azure", query);
  const vertexAI = useSpendCaptureRate("vertex_ai", query);
  const anthropic = useSpendCaptureRate("anthropic", query);
  const results: Record<CaptureRateProvider, typeof openai> = {
    openai,
    bedrock,
    azure,
    vertex_ai: vertexAI,
    anthropic,
  };
  const numberOrNull = (value: string) => (value === "" ? null : Number(value));

  if (!proxyAdminTierRoles.includes(userRole || ""))
    return <p className="text-sm text-muted-foreground">{t("spendCaptureRate.page.adminOnly")}</p>;

  const states: ProviderState[] = CAPTURE_RATE_PROVIDERS.map((provider) => {
    const { data: report, error, isLoading } = results[provider];
    return {
      provider,
      report,
      loading: isLoading,
      error: error === null ? null : errorText(error),
      totals: report === undefined ? null : finalTotals(report, finalDay),
    };
  });
  const waitingOn = states.filter((state) => state.loading).map((state) => CAPTURE_RATE_PROVIDER_NAMES[state.provider]);
  const connected = states.filter((state) => state.report !== undefined);
  const overall = overallTotals(connected, finalDay);
  const pending = pendingDays(start, end, finalDay);
  const preset = WINDOW_PRESETS.find((days) => {
    const window = defaultWindow(now, days);
    return window.start === start && window.end === end;
  });
  const presetItems = WINDOW_PRESETS.map((days) => ({
    value: String(days),
    label: t("spendCaptureRate.filters.lastDays", { count: days }),
  }));
  const through = t("spendCaptureRate.summary.through", { day: end < finalDay ? end : finalDay });

  return (
    <div className="space-y-4 text-sm">
      <p className="text-muted-foreground">{t("spendCaptureRate.page.description")}</p>
      <div className="flex flex-wrap items-end gap-4">
        <div className="space-y-1">
          <Label htmlFor="capture-rate-window">{t("spendCaptureRate.filters.window")}</Label>
          <Select
            items={presetItems}
            value={preset === undefined ? null : String(preset)}
            onValueChange={(value) => {
              if (value !== null) void setFilters(defaultWindow(now, Number(value)));
            }}
          >
            <SelectTrigger id="capture-rate-window" className="w-40">
              <SelectValue placeholder={t("spendCaptureRate.filters.customWindow")} />
            </SelectTrigger>
            <SelectContent>
              {presetItems.map((item) => (
                <SelectItem key={item.value} value={item.value}>
                  {item.label}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>
        <div className="space-y-1">
          <Label htmlFor="capture-rate-start">{t("spendCaptureRate.filters.start")}</Label>
          <Input
            id="capture-rate-start"
            type="date"
            value={start}
            max={end}
            onChange={(event) => void setFilters({ start: event.target.value || null })}
          />
        </div>
        <div className="space-y-1">
          <Label htmlFor="capture-rate-end">{t("spendCaptureRate.filters.end")}</Label>
          <Input
            id="capture-rate-end"
            type="date"
            value={end}
            min={start}
            onChange={(event) => void setFilters({ end: event.target.value || null })}
          />
        </div>
        <div className="space-y-1">
          <Label htmlFor="capture-rate-settle">{t("spendCaptureRate.filters.settle")}</Label>
          <Input
            id="capture-rate-settle"
            type="number"
            min={0}
            max={30}
            step={1}
            className="w-28"
            value={filters.settle}
            onChange={(event) => void setFilters({ settle: numberOrNull(event.target.value) })}
          />
        </div>
        <div className="space-y-1">
          <Label htmlFor="capture-rate-threshold">{t("spendCaptureRate.filters.threshold")}</Label>
          <Input
            id="capture-rate-threshold"
            type="number"
            min={0.01}
            max={1}
            step={0.01}
            className="w-28"
            value={filters.threshold}
            onChange={(event) => void setFilters({ threshold: numberOrNull(event.target.value) })}
          />
        </div>
        <div className="space-y-1">
          <Label htmlFor="capture-rate-upper">{t("spendCaptureRate.filters.upper")}</Label>
          <Input
            id="capture-rate-upper"
            type="number"
            min={1.01}
            step={0.01}
            className="w-28"
            value={filters.upper}
            onChange={(event) => void setFilters({ upper: numberOrNull(event.target.value) })}
          />
        </div>
      </div>
      {query === null && <p className="text-destructive">{t("spendCaptureRate.page.invalidFilters")}</p>}
      {pending !== null && (
        <p role="status" className="flex items-start gap-2 rounded-lg border border-warning/40 bg-warning/10 px-4 py-3">
          <Clock className="mt-0.5 size-4 shrink-0" />
          <span>
            <strong>{t("spendCaptureRate.page.pendingTitle", pending)}</strong>{" "}
            {t("spendCaptureRate.page.pendingNote", { count: settleDays, day: finalDay })}
          </span>
        </p>
      )}
      {waitingOn.length > 0 && (
        <p role="status" className="flex items-center gap-2">
          <Spinner role="presentation" aria-label={undefined} />
          {t("spendCaptureRate.page.loading", { providers: waitingOn.join(", ") })}
        </p>
      )}
      {query !== null && (
        <>
          <div className="grid gap-4 lg:grid-cols-3">
            <SummaryCard
              label={t("spendCaptureRate.summary.billed")}
              total={formatUsd(overall.billed)}
              note={through}
              states={states}
              value={(totals) => ({ text: formatUsd(totals.billed) })}
            />
            <SummaryCard
              label={t("spendCaptureRate.summary.captured")}
              total={formatUsd(overall.tracked)}
              note={through}
              states={states}
              value={(totals) => ({ text: formatUsd(totals.tracked) })}
            />
            <SummaryCard
              label={t("spendCaptureRate.summary.difference")}
              total={formatSignedUsd(overall.difference)}
              note={t(GAP_NOTES[gapDirection(overall.difference)])}
              tone={differenceClass(overall.difference)}
              states={states}
              value={(totals) => ({
                text: formatSignedUsd(totals.difference),
                className: differenceClass(totals.difference),
              })}
            />
          </div>
          {connected.length > 0 && (
            <Card>
              <CardHeader>
                <CardTitle>{t("spendCaptureRate.chart.title")}</CardTitle>
                <CardDescription>{t("spendCaptureRate.chart.description")}</CardDescription>
              </CardHeader>
              <CardContent>
                <ReconciliationChart
                  rows={dailyChartRows(connected, finalDay)}
                  providers={connected.map((state) => state.provider)}
                />
              </CardContent>
            </Card>
          )}
          <Card>
            <CardHeader>
              <CardTitle>{t("spendCaptureRate.table.title")}</CardTitle>
              <CardDescription>{t("spendCaptureRate.table.description")}</CardDescription>
            </CardHeader>
            <CardContent>
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>{t("spendCaptureRate.table.provider")}</TableHead>
                    <TableHead className={NUMERIC_CELL_CLASS}>{t("spendCaptureRate.summary.captured")}</TableHead>
                    <TableHead className={NUMERIC_CELL_CLASS}>{t("spendCaptureRate.summary.billed")}</TableHead>
                    <TableHead className={NUMERIC_CELL_CLASS}>{t("spendCaptureRate.summary.difference")}</TableHead>
                    <TableHead className={NUMERIC_CELL_CLASS}>{t("spendCaptureRate.summary.captureRate")}</TableHead>
                    <TableHead>{t("spendCaptureRate.table.status")}</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {states.map((state) => (
                    <Fragment key={state.provider}>
                      {state.report !== undefined && state.totals !== null ? (
                        <ProviderRows state={state} report={state.report} totals={state.totals} finalDay={finalDay} />
                      ) : (
                        <TableRow>
                          <TableCell className="font-medium text-muted-foreground">
                            {CAPTURE_RATE_PROVIDER_NAMES[state.provider]}
                          </TableCell>
                          <TableCell colSpan={5} className="text-muted-foreground">
                            <NoBill loading={state.loading} />
                            {state.error !== null && <span role="alert">{`: ${state.error}`}</span>}
                          </TableCell>
                        </TableRow>
                      )}
                    </Fragment>
                  ))}
                </TableBody>
              </Table>
            </CardContent>
          </Card>
        </>
      )}
    </div>
  );
}
