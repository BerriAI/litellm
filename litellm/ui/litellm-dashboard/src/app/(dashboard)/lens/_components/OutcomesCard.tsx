"use client";

import type { ReactNode } from "react";
import { useTranslation } from "react-i18next";
import { formatUsd } from "@/app/(dashboard)/usage/_components/components/overview/overviewData";
import { BarLineChart } from "@/components/shared/charts";
import {
  CacheFooter,
  CardColumns,
  ChartTable,
  InsightsCard,
  KpiStrip,
  NotAvailable,
  SectionTitle,
  TaskBars,
} from "./CardParts";
import { exactUsd, formatCount, formatPercent, formatTokens, wholeUsd } from "./insightsFormat";
import type { InsightsReport, Measure, OutcomesReport, Period } from "./insightsTypes";
import { monthLabels, periodLabel } from "./periods";

const sourcesOf = ({ cycleHours, subscriptionSpend }: OutcomesReport) => {
  if (cycleHours.kind === "unavailable") return "gateway";
  return subscriptionSpend === null ? "deliveryAndGateway" : "all";
};

export function OutcomesCard({
  report,
  selectedTask,
  onSelectTask,
}: {
  report: InsightsReport;
  selectedTask: string | null;
  onSelectTask: (task: string) => void;
}) {
  const { t, i18n } = useTranslation();
  const { outcomes, period, previousPeriod } = report;
  const current = periodLabel(period, i18n.language);
  const dates = previousPeriod
    ? t("lensSpendInsights.outcomes.compared", {
        current,
        previous: periodLabel(
          previousPeriod,
          i18n.language,
          period.start.slice(0, 4) !== previousPeriod.start.slice(0, 4),
        ),
      })
    : current;
  const sources = outcomes && t(`lensSpendInsights.outcomes.sources.${sourcesOf(outcomes)}`);
  return (
    <InsightsCard title={t("lensSpendInsights.outcomes.title")} subtitle={[dates, sources].filter(Boolean).join(" · ")}>
      {outcomes ? (
        <>
          <OutcomeKpis outcomes={outcomes} />
          <CardColumns
            main={<UsageAndDelivery outcomes={outcomes} period={period} />}
            side={
              <>
                <SectionTitle>{t("lensSpendInsights.outcomes.spendByTask")}</SectionTitle>
                <TaskBars tasks={outcomes.tasks} selected={selectedTask} onSelect={onSelectTask} />
                <p className="mt-1.5 text-sm leading-5 text-muted-foreground">
                  {outcomes.subscriptionSpend === null
                    ? t("lensSpendInsights.outcomes.classified", { spend: wholeUsd(outcomes.classifiedSpend) })
                    : t("lensSpendInsights.outcomes.classifiedAndSubscriptions", {
                        spend: wholeUsd(outcomes.classifiedSpend),
                        subscriptions: wholeUsd(outcomes.subscriptionSpend),
                      })}
                </p>
                <Delivery delivery={outcomes.delivery} />
              </>
            }
          />
          <CacheFooter cache={outcomes.cache} />
        </>
      ) : (
        <p className="border-t px-5 py-10 text-center text-sm text-muted-foreground">
          {t("lensSpendInsights.outcomes.noDelivery")}
        </p>
      )}
    </InsightsCard>
  );
}

function OutcomeKpis({ outcomes }: { outcomes: OutcomesReport }) {
  const { t } = useTranslation();
  const hours = (value: number) => t("lensSpendInsights.units.hours", { value: Number(value.toFixed(1)) });
  return (
    <KpiStrip
      items={[
        { label: t("lensSpendInsights.kpis.aiSpend"), measure: outcomes.spend, format: wholeUsd },
        { label: t("lensSpendInsights.kpis.aiTokens"), measure: outcomes.tokens, format: formatTokens },
        {
          label: t("lensSpendInsights.kpis.costPerMillionTokens"),
          measure: outcomes.costPerMillionTokens,
          format: exactUsd,
          hint: t("lensSpendInsights.kpis.gatewayOnly"),
        },
        {
          label: t("lensSpendInsights.kpis.mergedPrs"),
          measure: outcomes.mergedPrs,
          format: formatCount,
          tinted: true,
        },
        { label: t("lensSpendInsights.kpis.cycleTime"), measure: outcomes.cycleHours, format: hours },
        { label: t("lensSpendInsights.kpis.defects"), measure: outcomes.defects, format: formatCount },
        { label: t("lensSpendInsights.kpis.costPerPr"), measure: outcomes.costPerPr, format: exactUsd },
      ]}
      note={
        outcomes.unlinkedPrs > 0
          ? t("lensSpendInsights.outcomes.unlinkedPrs", { count: outcomes.unlinkedPrs })
          : undefined
      }
    />
  );
}

function UsageAndDelivery({ outcomes, period }: { outcomes: OutcomesReport; period: Period }) {
  const { t, i18n } = useTranslation();
  const { mergedPrs, usageUnit } = outcomes;
  const labels = monthLabels(
    outcomes.months.map(({ month }) => month),
    i18n.language,
  );
  const months = outcomes.months.map((row, i) => ({ ...row, label: labels[i] }));
  const usageLabel = t(usageUnit === "tokens" ? "lensSpendInsights.kpis.aiTokens" : "lensSpendInsights.kpis.aiSpend");
  const formatUsage = usageUnit === "tokens" ? formatTokens : wholeUsd;
  const prsLabel = t("lensSpendInsights.kpis.mergedPrs");
  const prsLine = {
    key: "mergedPrs",
    label: prsLabel,
    color: "var(--insight-outcome)",
    format: formatCount,
  };
  const dayRange = { from: Number(period.start.slice(8)), to: Number(period.end.slice(8)) };
  return (
    <>
      <SectionTitle>{t("lensSpendInsights.outcomes.chartTitle")}</SectionTitle>
      <div className="mt-2" aria-hidden="true">
        <BarLineChart
          data={months}
          xKey="label"
          bar={{ key: "usage", label: usageLabel, color: "var(--insight-tokens)", format: formatUsage }}
          line={mergedPrs.kind === "value" ? prsLine : undefined}
          note={outcomes.sameDaysEachMonth ? t("lensSpendInsights.outcomes.sameDays", dayRange) : undefined}
        />
      </div>
      <ChartTable
        caption={t("lensSpendInsights.outcomes.chartTitle")}
        columns={[t("lensSpendInsights.outcomes.month"), usageLabel, prsLabel]}
        rows={months.map((row) => [
          row.label,
          formatUsage(row.usage),
          row.mergedPrs === null ? t("lensSpendInsights.unavailable.title") : formatCount(row.mergedPrs),
        ])}
      />
      <Takeaway outcomes={outcomes} />
    </>
  );
}

const difference = (measure: Measure): number | null =>
  measure.kind === "value" && measure.previous !== null ? measure.value - measure.previous : null;

const direction = (value: number) => (value > 0 ? "up" : "down");

function Takeaway({ outcomes }: { outcomes: OutcomesReport }) {
  const { t } = useTranslation();
  const { mergedPrs, cycleHours, costPerPr, spend, scopeName } = outcomes;
  if (mergedPrs.kind === "unavailable") {
    return (
      <p className="mt-4 text-sm leading-5 text-muted-foreground">
        {t("lensSpendInsights.takeaway.noPrs", { reason: t(`lensSpendInsights.unavailable.${mergedPrs.reason}`) })}
      </p>
    );
  }
  const prs = difference(mergedPrs);
  const cycle = difference(cycleHours);
  const perPr = difference(costPerPr);
  const spendChange = difference(spend);
  const name =
    scopeName ?? t(`lensSpendInsights.takeaway.${outcomes.isNarrowed ? "selectionInSentence" : "selection"}`);
  const spendAndOutputRose = (spendChange ?? 0) > 0 && (prs ?? 0) > 0;
  const costDirection = (change: number) => (change > 0 && spendAndOutputRose ? "outpaced" : direction(change));
  const sentences = [
    prs !== null && prs !== 0 && t(`lensSpendInsights.takeaway.prs.${direction(prs)}`, { name, count: Math.abs(prs) }),
    cycle !== null &&
      cycle !== 0 &&
      t(`lensSpendInsights.takeaway.cycle.${direction(cycle)}`, { count: Number(Math.abs(cycle).toFixed(1)) }),
    perPr !== null &&
      Math.abs(perPr) >= 0.005 &&
      t(`lensSpendInsights.takeaway.cost.${costDirection(perPr)}`, {
        amount: formatUsd(Math.abs(perPr)),
      }),
  ].filter(Boolean);
  if (sentences.length === 0) return null;
  return (
    <div className="mt-4">
      <p className="text-[0.95rem] leading-6 text-pretty">
        {outcomes.isNarrowed
          ? t("lensSpendInsights.takeaway.narrowed", { takeaway: sentences.join(" ") })
          : sentences.join(" ")}
      </p>
      <p className="mt-1 text-sm leading-5 text-muted-foreground">
        {t(
          outcomes.subscriptionSpend === null
            ? "lensSpendInsights.takeaway.caveatGateway"
            : "lensSpendInsights.takeaway.caveat",
        )}
      </p>
    </div>
  );
}

function Delivery({ delivery }: { delivery: OutcomesReport["delivery"] }) {
  const { t } = useTranslation();
  const show = (measure: Measure, format: (value: number) => string): ReactNode =>
    measure.kind === "value" ? format(measure.value) : <NotAvailable reason={measure.reason} />;
  const tidy = (value: number) => Number(value.toFixed(1));
  const rows = [
    [
      "deployments",
      show(delivery.deploymentsPerDay, (value) => t("lensSpendInsights.units.perDay", { value: tidy(value) })),
    ],
    ["changeFailureRate", show(delivery.changeFailureRate, (value) => formatPercent(value, 0))],
    ["leadTime", show(delivery.leadTimeHours, (value) => t("lensSpendInsights.units.hours", { value: tidy(value) }))],
    [
      "recoveryTime",
      show(delivery.recoveryMinutes, (value) => t("lensSpendInsights.units.minutes", { value: tidy(value) })),
    ],
  ] as const;
  const reason = delivery.deploymentsPerDay.kind === "unavailable" ? delivery.deploymentsPerDay.reason : null;
  return (
    <div className="mt-4 border-t pt-4">
      <SectionTitle>{t("lensSpendInsights.delivery.title")}</SectionTitle>
      <dl className="mt-1.5 grid gap-1 text-sm leading-6">
        {rows.map(([key, value]) => (
          <div key={key} className="flex items-baseline justify-between gap-4">
            <dt className="text-muted-foreground">{t(`lensSpendInsights.delivery.${key}`)}</dt>
            <dd className="font-bold">{value}</dd>
          </div>
        ))}
      </dl>
      {reason && (
        <p className="mt-1.5 text-xs leading-4 text-muted-foreground">{t(`lensSpendInsights.unavailable.${reason}`)}</p>
      )}
    </div>
  );
}
