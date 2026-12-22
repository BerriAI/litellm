"use client";

import { type RefObject, useRef } from "react";
import { useTranslation } from "react-i18next";
import { ChartSkeleton } from "@/app/(dashboard)/usage/_components/components/overview/Primitives";
import { isAdminRole } from "@/utils/roles";
import { ExportButton, ReviewBudgetButton, SavingsStrip } from "./InsightsFrame";
import { ALL_TEAMS, type InsightScope, useInsightScope } from "./insightsRoute";
import { OutcomesSection } from "./OutcomesSection";
import { SavingsPanel } from "./SavingsPanel";
import type { InsightsPeriod, InsightsRange, SpendInsights as Insights } from "./spendInsightsApi";
import { outcomesModel, periodLabel } from "./spendInsightsData";
import { downloadReport, insightsReport } from "./spendInsightsExport";
import { TeamsSection } from "./TeamsSection";
import { type ResolvedScope, useResolvedScope } from "./useResolvedScope";
import { WorkSection } from "./WorkSection";

interface InsightsProps {
  data: Insights;
  range: InsightsRange;
  userRole: string;
  isDemo: boolean;
}

export function SpendInsights({
  data,
  loading,
  ...rest
}: Omit<InsightsProps, "data"> & { data: Insights | undefined; loading: boolean }) {
  if (loading || !data) return <ChartSkeleton className="h-[36rem] rounded-xl" />;
  return <InsightsReport data={data} {...rest} />;
}

const scrollToSection = ({ current }: RefObject<HTMLElement | null>) => {
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  current?.scrollIntoView({ behavior: reducedMotion ? "auto" : "smooth", block: "start" });
  current?.focus({ preventScroll: true });
};

function InsightsReport({ data, range, userRole, isDemo }: InsightsProps) {
  const [location, select] = useInsightScope();
  const teamsRef = useRef<HTMLElement>(null);
  const workRef = useRef<HTMLElement>(null);
  const scope = useResolvedScope({ data, range, isDemo }, location);
  const period = data.period ?? { start: range.start_date, end: range.end_date };
  const outcomesTeam = outcomesModel(data).teamId ?? ALL_TEAMS;

  const viewWork = (next: Partial<InsightScope> & { teamId: string }) => {
    select(next);
    scrollToSection(workRef);
  };
  const viewSelectedWork = (task?: string) =>
    viewWork({ teamId: scope.team?.id ?? ALL_TEAMS, personId: scope.person?.id, task });

  return (
    <div className="grid gap-5">
      <ReportToolbar data={data} period={period} scope={scope} userRole={userRole} isDemo={isDemo} />
      <OutcomesSection
        data={data}
        period={period}
        onOpenTask={(task) => viewWork({ teamId: outcomesTeam, task })}
        onViewWork={() => viewWork({ teamId: outcomesTeam })}
        onViewTeams={() => scrollToSection(teamsRef)}
      />
      <TeamsSection data={data} scope={scope} sectionRef={teamsRef} onSelect={select} onViewWork={viewSelectedWork} />
      <WorkSection scope={scope} task={location.task} isDemo={isDemo} sectionRef={workRef} onSelect={select} />
      <SavingsStrip cache={data.cache ?? null} />
      <SavingsPanel items={data.optimize ?? []} />
    </div>
  );
}

function ReportToolbar({
  data,
  period,
  scope,
  userRole,
  isDemo,
}: {
  data: Insights;
  period: InsightsPeriod;
  scope: ResolvedScope;
  userRole: string;
  isDemo: boolean;
}) {
  const { t, i18n } = useTranslation();
  const current = periodLabel(period.start, period.end, i18n.language);
  const { previous_start: from, previous_end: to } = period;
  const compared =
    from && to
      ? t("lensSpendInsights.period.compared", { current, previous: periodLabel(from, to, i18n.language, false) })
      : current;
  return (
    <div className="flex flex-wrap items-center justify-between gap-x-6 gap-y-3">
      <p className="text-sm font-medium">
        {compared}
        <span className="ml-2 font-normal text-muted-foreground">
          {t(data.outcomes ? "lensSpendInsights.period.sources" : "lensSpendInsights.period.gateway")}
        </span>
      </p>
      <div className="flex flex-wrap items-center gap-2">
        {isAdminRole(userRole) && <ReviewBudgetButton />}
        <ExportButton
          onExport={() => downloadReport(insightsReport(data, [scope.company, ...scope.teams], t), isDemo)}
        />
      </div>
    </div>
  );
}
