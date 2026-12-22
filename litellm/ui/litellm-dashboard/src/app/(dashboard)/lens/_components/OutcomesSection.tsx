"use client";

import { useTranslation } from "react-i18next";
import { formatCompact, formatUsd } from "@/app/(dashboard)/usage/_components/components/overview/overviewData";
import { BarLineChart } from "@/components/shared/charts";
import { Button } from "@/components/ui/button";
import { uiHref } from "@/utils/uiHref";
import { InsightLink, InsightsFrame, Kpi, KpiStrip, SectionTitle, SplitBody, TaskBars } from "./InsightsFrame";
import type { EngineeringOutcomes, InsightsPeriod, SpendInsights } from "./spendInsightsApi";
import {
  exactUsd,
  foldTasks,
  formatTokens,
  formatWholeUsd,
  headlineUsd,
  monthLabel,
  outcomesModel,
  type OutcomesModel,
  signedPercent,
  spendUsd,
  takeaway,
} from "./spendInsightsData";

const VISIBLE_TASKS = 5;

export function OutcomesSection({
  data,
  period,
  onOpenTask,
  onViewWork,
  onViewTeams,
}: {
  data: SpendInsights;
  period: InsightsPeriod;
  onOpenTask: (task: string) => void;
  onViewWork: () => void;
  onViewTeams: () => void;
}) {
  const { t } = useTranslation();
  const model = outcomesModel(data);
  const team = data.by_team.find(({ team_id }) => team_id === model.teamId);
  return (
    <InsightsFrame
      title={t("lensSpendInsights.outcomes.title")}
      scope={
        model.teamId
          ? t("lensSpendInsights.outcomes.teamOnly", { name: team?.team_alias ?? model.teamId })
          : t("lensSpendInsights.teams.allTeams")
      }
      subtitle={t("lensSpendInsights.outcomes.description")}
    >
      <OutcomeKpis model={model} />
      <SplitBody
        main={<UsageAndDelivery model={model} period={period} outcomes={data.outcomes} />}
        side={
          <>
            <SectionTitle>{t("lensSpendInsights.outcomes.spendByTask")}</SectionTitle>
            <TaskBars tasks={foldTasks(model.tasks, VISIBLE_TASKS)} onOpen={onOpenTask} />
            <TaskFootnote model={model} labeled={data.labeled_spend} />
            {model.delivery && <DeliveryHealth delivery={model.delivery} />}
            <div className="mt-4 flex flex-wrap items-center gap-4">
              <Button variant="outline" size="sm" onClick={onViewWork}>
                {t("lensSpendInsights.actions.viewWork")}
              </Button>
              <InsightLink onClick={onViewTeams}>{t("lensSpendInsights.actions.allTeams")}</InsightLink>
            </div>
          </>
        }
      />
    </InsightsFrame>
  );
}

function OutcomeKpis({ model }: { model: OutcomesModel }) {
  const { t } = useTranslation();
  const { deltas } = model;
  const delta = (key: keyof NonNullable<OutcomesModel["deltas"]>) => deltas && signedPercent(deltas[key]);
  return (
    <KpiStrip>
      <Kpi
        label={t("lensSpendInsights.kpis.aiSpend")}
        value={headlineUsd(model.spend)}
        exact={exactUsd(model.spend)}
        hint={delta("spend")}
      />
      <Kpi label={t("lensSpendInsights.kpis.aiTokens")} value={formatTokens(model.tokens)} hint={delta("tokens")} />
      {model.costPerMillionTokens !== null && (
        <Kpi
          label={t("lensSpendInsights.kpis.costPerMillionTokens")}
          value={spendUsd(model.costPerMillionTokens)}
          hint={model.gatewaySpend !== null && t("lensSpendInsights.kpis.gatewayOnly")}
        />
      )}
      {model.mergedPrs !== null && (
        <Kpi
          label={t("lensSpendInsights.kpis.mergedPrs")}
          value={model.mergedPrs.toLocaleString("en-US")}
          hint={delta("mergedPrs")}
          charted
        />
      )}
      {model.cycleHours !== null && (
        <Kpi
          label={t("lensSpendInsights.kpis.cycleTime")}
          value={t("lensSpendInsights.units.hours", { value: model.cycleHours })}
          hint={delta("cycleHours")}
        />
      )}
      {model.defects !== null && (
        <Kpi label={t("lensSpendInsights.kpis.defects")} value={String(model.defects)} hint={delta("defects")} />
      )}
      {model.costPerPr !== null && (
        <Kpi
          label={t("lensSpendInsights.kpis.costPerPr")}
          value={formatUsd(model.costPerPr)}
          hint={delta("costPerPr")}
        />
      )}
    </KpiStrip>
  );
}

function UsageAndDelivery({
  model,
  period,
  outcomes,
}: {
  model: OutcomesModel;
  period: InsightsPeriod;
  outcomes: EngineeringOutcomes | undefined;
}) {
  const { t, i18n } = useTranslation();
  const months = model.months.map((row) => ({ ...row, label: monthLabel(row.month, i18n.language) }));
  const tokens = model.usageUnit === "tokens";
  const tracked = model.mergedPrs !== null;
  const note =
    outcomes &&
    t("lensSpendInsights.outcomes.sameDays", {
      from: Number(period.start.slice(-2)),
      to: Number(period.end.slice(-2)),
    });
  return (
    <>
      <SectionTitle>{t("lensSpendInsights.outcomes.chartTitle")}</SectionTitle>
      <div className="mt-2">
        <BarLineChart
          data={months}
          xKey="label"
          bar={{
            key: "usage",
            label: t(tokens ? "lensSpendInsights.kpis.aiTokens" : "lensSpendInsights.kpis.aiSpend"),
            color: "color-mix(in oklab, var(--insight-1) 28%, var(--card))",
            format: tokens ? formatTokens : spendUsd,
          }}
          line={
            tracked
              ? {
                  key: "mergedPrs",
                  label: t("lensSpendInsights.kpis.mergedPrs"),
                  color: "var(--insight-outcome)",
                  format: formatCompact,
                }
              : undefined
          }
          note={note}
        />
      </div>
      {outcomes ? (
        <OutcomeTakeaway outcomes={outcomes} />
      ) : (
        !tracked && (
          <a
            className="mt-3 inline-block text-sm text-primary hover:underline"
            href={`${uiHref("lens")}?section=traces`}
          >
            {t("lensSpendInsights.outcomes.connectGithub")}
          </a>
        )
      )}
    </>
  );
}

function OutcomeTakeaway({ outcomes }: { outcomes: EngineeringOutcomes }) {
  const { t } = useTranslation();
  const { prs, hours, costPerPr } = takeaway(outcomes);
  const more = (value: number) => (value > 0 ? "up" : "down");
  return (
    <div className="mt-4">
      <p className="text-sm leading-6 text-pretty">
        {[
          prs !== 0 && t(`lensSpendInsights.takeaway.prs.${more(prs)}`, { count: Math.abs(prs) }),
          hours !== 0 && t(`lensSpendInsights.takeaway.cycle.${more(hours)}`, { count: Math.abs(hours) }),
          costPerPr !== 0 &&
            t(`lensSpendInsights.takeaway.cost.${more(costPerPr)}`, { amount: formatUsd(Math.abs(costPerPr)) }),
        ]
          .filter(Boolean)
          .join(" ")}
      </p>
      <p className="mt-1 text-xs leading-5 text-muted-foreground">{t("lensSpendInsights.takeaway.caveat")}</p>
    </div>
  );
}

function TaskFootnote({ model, labeled }: { model: OutcomesModel; labeled: number }) {
  const { t } = useTranslation();
  const text =
    model.gatewaySpend === null
      ? t("lensSpendInsights.outcomes.classified", { spend: formatWholeUsd(labeled) })
      : t("lensSpendInsights.outcomes.classifiedAndSubscriptions", {
          spend: formatWholeUsd(model.gatewaySpend),
          subscriptions: formatWholeUsd(model.spend - model.gatewaySpend),
        });
  return <p className="mt-2 text-xs leading-5 text-muted-foreground">{text}</p>;
}

function DeliveryHealth({ delivery }: { delivery: EngineeringOutcomes["delivery"] }) {
  const { t } = useTranslation();
  const rows = [
    ["deployments", t("lensSpendInsights.units.perDay", { value: delivery.deployments_per_day })],
    ["changeFailureRate", `${Math.round(delivery.change_failure_rate * 100)}%`],
    ["leadTime", t("lensSpendInsights.units.hours", { value: delivery.lead_time_hours })],
    ["recoveryTime", t("lensSpendInsights.units.minutes", { value: delivery.recovery_minutes })],
  ] as const;
  return (
    <div className="mt-5 border-t pt-5">
      <SectionTitle>{t("lensSpendInsights.delivery.title")}</SectionTitle>
      <dl className="mt-2 grid gap-1.5 text-sm">
        {rows.map(([key, value]) => (
          <div key={key} className="flex items-baseline justify-between gap-4">
            <dt className="text-muted-foreground">{t(`lensSpendInsights.delivery.${key}`)}</dt>
            <dd className="font-medium tabular-nums">{value}</dd>
          </div>
        ))}
      </dl>
    </div>
  );
}
