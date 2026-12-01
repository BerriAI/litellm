"use client";

import type { ParseKeys } from "i18next";
import { Scale } from "lucide-react";
import { parseAsFloat, parseAsString, parseAsStringLiteral, useQueryStates } from "nuqs";
import { useMemo } from "react";
import { useTranslation } from "react-i18next";
import { PageHeader, PageHeaderDescription, PageHeaderTitle } from "@/components/shared/PageHeader";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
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
import { proxyAdminTierRoles } from "@/utils/roles";
import {
  CAPTURE_RATE_PROVIDERS,
  CAPTURE_RATE_PROVIDER_NAMES,
  DEFAULT_THRESHOLD,
  captureRateStatus,
  dayStatus,
  defaultWindow,
  formatRate,
  formatUsd,
  spendGap,
  toCaptureRateQuery,
  type CaptureRateProvider,
  type CaptureRateReport,
  type CaptureRateStatus,
} from "./captureRate";
import { useSpendCaptureRate } from "./useSpendCaptureRate";

const FILTERS = {
  provider: parseAsStringLiteral(CAPTURE_RATE_PROVIDERS).withDefault("openai"),
  start: parseAsString,
  end: parseAsString,
  threshold: parseAsFloat.withDefault(DEFAULT_THRESHOLD),
  upper: parseAsFloat,
};

const PROVIDER_ITEMS = CAPTURE_RATE_PROVIDERS.map((provider) => ({
  value: provider,
  label: CAPTURE_RATE_PROVIDER_NAMES[provider],
}));

const STATUS_LABELS: Record<CaptureRateStatus, ParseKeys> = {
  healthy: "spendCaptureRate.status.healthy",
  below: "spendCaptureRate.status.below",
  above: "spendCaptureRate.status.above",
  no_bill: "spendCaptureRate.status.noBill",
};

const GAP_LABELS: Record<"under" | "over", ParseKeys> = {
  under: "spendCaptureRate.summary.gapUnder",
  over: "spendCaptureRate.summary.gapOver",
};

function StatusBadge({ status }: { status: CaptureRateStatus }) {
  const { t } = useTranslation();
  const flagged = status === "below" || status === "above";
  return <Badge variant={flagged ? "destructive" : "secondary"}>{t(STATUS_LABELS[status])}</Badge>;
}

function Summary({ report }: { report: CaptureRateReport }) {
  const { t } = useTranslation();
  const gap = spendGap(report);
  const cards = [
    { label: t("spendCaptureRate.summary.captureRate"), value: formatRate(report.capture_rate) },
    { label: t("spendCaptureRate.summary.captured"), value: formatUsd(report.captured_spend) },
    { label: t("spendCaptureRate.summary.billed"), value: formatUsd(report.provider_spend) },
    { label: t(GAP_LABELS[gap.direction]), value: gap.amount },
  ];
  return (
    <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
      {cards.map((card, index) => (
        <Card key={card.label}>
          <CardHeader>
            <CardDescription>{card.label}</CardDescription>
            <CardTitle className="text-2xl tabular-nums">{card.value}</CardTitle>
          </CardHeader>
          {index === 0 && (
            <CardContent>
              <StatusBadge status={captureRateStatus(report)} />
            </CardContent>
          )}
        </Card>
      ))}
    </div>
  );
}

function DailyTable({ report }: { report: CaptureRateReport }) {
  const { t } = useTranslation();
  return (
    <Table>
      <TableHeader>
        <TableRow>
          <TableHead>{t("spendCaptureRate.table.date")}</TableHead>
          <TableHead className={NUMERIC_CELL_CLASS}>{t("spendCaptureRate.summary.captured")}</TableHead>
          <TableHead className={NUMERIC_CELL_CLASS}>{t("spendCaptureRate.summary.billed")}</TableHead>
          <TableHead className={NUMERIC_CELL_CLASS}>{t("spendCaptureRate.summary.captureRate")}</TableHead>
          <TableHead>{t("spendCaptureRate.table.status")}</TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        {report.days.map((day) => (
          <TableRow key={day.date}>
            <TableCell>{day.date}</TableCell>
            <TableCell className={NUMERIC_CELL_CLASS}>{formatUsd(day.captured_spend)}</TableCell>
            <TableCell className={NUMERIC_CELL_CLASS}>{formatUsd(day.provider_spend)}</TableCell>
            <TableCell className={NUMERIC_CELL_CLASS}>{formatRate(day.capture_rate)}</TableCell>
            <TableCell>
              <StatusBadge status={dayStatus(day.capture_rate, report.threshold, report.upper_threshold)} />
            </TableCell>
          </TableRow>
        ))}
      </TableBody>
    </Table>
  );
}

export default function SpendCaptureRatePage() {
  const { t } = useTranslation();
  const { userRole } = useAuthorized();
  const initial = useMemo(() => defaultWindow(new Date()), []);
  const [filters, setFilters] = useQueryStates(FILTERS);
  const start = filters.start ?? initial.start;
  const end = filters.end ?? initial.end;
  const query = toCaptureRateQuery({ ...filters, start, end });
  const providerName = CAPTURE_RATE_PROVIDER_NAMES[filters.provider];
  const { data: report, isLoading, error } = useSpendCaptureRate(query);
  const numberOrNull = (value: string) => (value === "" ? null : Number(value));

  if (!proxyAdminTierRoles.includes(userRole || ""))
    return <p className="text-sm text-muted-foreground">{t("spendCaptureRate.page.adminOnly")}</p>;

  return (
    <div className="contents text-sm">
      <PageHeader>
        <PageHeaderTitle>
          <Scale />
          {t("spendCaptureRate.page.title")}
        </PageHeaderTitle>
        <PageHeaderDescription>
          {t("spendCaptureRate.page.description", { provider: providerName })}
        </PageHeaderDescription>
      </PageHeader>
      <div className="flex flex-wrap items-end gap-4">
        <div className="space-y-1">
          <Label htmlFor="capture-rate-provider">{t("spendCaptureRate.filters.provider")}</Label>
          <Select
            items={PROVIDER_ITEMS}
            value={filters.provider}
            onValueChange={(value: CaptureRateProvider | null) => void setFilters({ provider: value })}
          >
            <SelectTrigger id="capture-rate-provider" className="w-44">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {PROVIDER_ITEMS.map((item) => (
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
            onChange={(event) => void setFilters({ start: event.target.value || null })}
          />
        </div>
        <div className="space-y-1">
          <Label htmlFor="capture-rate-end">{t("spendCaptureRate.filters.end")}</Label>
          <Input
            id="capture-rate-end"
            type="date"
            value={end}
            onChange={(event) => void setFilters({ end: event.target.value || null })}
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
            placeholder={t("spendCaptureRate.filters.upperPlaceholder")}
            value={filters.upper ?? ""}
            onChange={(event) => void setFilters({ upper: numberOrNull(event.target.value) })}
          />
        </div>
      </div>
      <p className="text-xs text-muted-foreground">{t("spendCaptureRate.page.lagNote")}</p>
      {query === null && <p className="text-destructive">{t("spendCaptureRate.page.invalidFilters")}</p>}
      {isLoading && <p>{t("spendCaptureRate.page.loading")}</p>}
      {error !== null && (
        <p role="alert" className="text-destructive">
          {t("spendCaptureRate.page.loadFailed")}
          {error instanceof Error ? error.message : String(error)}
        </p>
      )}
      {query !== null && report !== undefined && (
        <>
          <Summary report={report} />
          <DailyTable report={report} />
        </>
      )}
    </div>
  );
}
