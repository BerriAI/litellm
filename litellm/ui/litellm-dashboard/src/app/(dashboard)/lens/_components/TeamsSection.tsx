"use client";

import { Fragment, type ReactNode, type Ref, useState } from "react";
import { ChevronRight } from "lucide-react";
import { useTranslation } from "react-i18next";
import { formatUsd } from "@/app/(dashboard)/usage/_components/components/overview/overviewData";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/cva.config";
import { InsightsFrame, SectionTitle, SplitBody, TaskBars } from "./InsightsFrame";
import type { SelectScope } from "./insightsRoute";
import type { SpendInsights } from "./spendInsightsApi";
import {
  costPerPr,
  exactUsd,
  foldTasks,
  formatTokens,
  formatWholeUsd,
  heatWeight,
  spendKpis,
  spendUsd,
  type Subject,
} from "./spendInsightsData";
import { sessionCount } from "./sessionCount";
import type { ResolvedScope } from "./useResolvedScope";

const VISIBLE_TASKS = 6;
const DARK_CELL = 72;

export function TeamsSection({
  data,
  scope,
  sectionRef,
  onSelect,
  onViewWork,
}: {
  data: SpendInsights;
  scope: ResolvedScope;
  sectionRef: Ref<HTMLElement>;
  onSelect: SelectScope;
  onViewWork: (task?: string) => void;
}) {
  const { t } = useTranslation();
  const kpis = spendKpis(data);
  const ratios = [
    [t("lensSpendInsights.kpis.aiTokens"), formatTokens(kpis.tokens)] as const,
    ...(kpis.costPerSession === null
      ? []
      : [[t("lensSpendInsights.kpis.costPerSession"), spendUsd(kpis.costPerSession)] as const]),
    ...(kpis.costPerMillionTokens === null
      ? []
      : [[t("lensSpendInsights.kpis.costPerMillionTokens"), spendUsd(kpis.costPerMillionTokens)] as const]),
  ];
  return (
    <InsightsFrame
      sectionRef={sectionRef}
      title={t("lensSpendInsights.teams.title")}
      scope={t("lensSpendInsights.teams.allTeams")}
      subtitle={t(
        data.gateway_spend == null ? "lensSpendInsights.teams.subtitleGateway" : "lensSpendInsights.teams.subtitle",
      )}
    >
      <dl className="flex flex-wrap gap-x-6 gap-y-1 border-y bg-muted/20 px-5 py-2.5 text-xs text-muted-foreground">
        {ratios.map(([label, value]) => (
          <div key={label} className="flex gap-1.5">
            <dt>{label}</dt>
            <dd className="font-medium text-foreground tabular-nums">{value}</dd>
          </div>
        ))}
        {data.gateway_spend != null && <div className="lg:ml-auto">{t("lensSpendInsights.kpis.costsGatewayOnly")}</div>}
      </dl>
      {scope.openTeam ? (
        <SplitBody
          main={<TeamTable scope={scope} openTeam={scope.openTeam} onSelect={onSelect} />}
          side={<SubjectDetail subject={scope.subject} onViewWork={onViewWork} />}
        />
      ) : (
        <p className="px-5 py-10 text-center text-sm text-muted-foreground">{t("lensSpendInsights.teams.empty")}</p>
      )}
    </InsightsFrame>
  );
}

function TeamTable({ scope, openTeam, onSelect }: { scope: ResolvedScope; openTeam: Subject; onSelect: SelectScope }) {
  const { t } = useTranslation();
  const [collapsed, setCollapsed] = useState(false);
  const { company, teams, members, membersMessage: message, subject } = scope;
  const maxSpend = Math.max(...teams.map((team) => team.spend));
  const maxPrs = Math.max(0, ...teams.map((team) => team.mergedPrs ?? 0));
  const showSessions = teams.some((team) => team.sessions !== null);
  const selectTeam = (team: Subject) => {
    setCollapsed(!collapsed && team.id === subject.id);
    onSelect({ teamId: team.id });
  };
  const cells = (row: Subject) => (
    <SubjectCells subject={row} maxSpend={maxSpend} maxPrs={maxPrs} showSessions={showSessions} />
  );
  return (
    <>
      <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <SectionTitle>{t("lensSpendInsights.teams.tableTitle")}</SectionTitle>
        <p className="text-xs text-muted-foreground">{t("lensSpendInsights.teams.heatHint")}</p>
      </div>
      <div className="-mx-2 mt-2 overflow-x-auto">
        <table className="w-full min-w-[36rem] table-fixed border-separate border-spacing-x-0 border-spacing-y-1 text-sm">
          <thead>
            <tr className="text-xs text-muted-foreground">
              <th scope="col" className="h-8 px-2 text-left font-normal">
                {t("lensSpendInsights.teams.teamOrPerson")}
              </th>
              <th scope="col" className="w-28 px-3 text-right font-normal">
                {t("lensSpendInsights.kpis.aiSpend")}
              </th>
              <th scope="col" className="w-28 px-3 text-right font-normal">
                {t("lensSpendInsights.kpis.mergedPrs")}
              </th>
              <th scope="col" className="w-20 px-3 text-right font-normal">
                {t("lensSpendInsights.teams.costPerPr")}
              </th>
              {showSessions && (
                <th scope="col" className="w-20 px-3 text-right font-normal">
                  {t("lensSpendInsights.teams.sessions")}
                </th>
              )}
            </tr>
          </thead>
          <tbody>
            <SubjectRow
              selected={company.id === subject.id}
              onSelect={() => onSelect({ teamId: company.id })}
              name={
                <button
                  type="button"
                  aria-pressed={company.id === subject.id}
                  className={cn(NAME_BUTTON, "pl-5.5 font-medium")}
                >
                  <span className="truncate">{company.name}</span>
                </button>
              }
            >
              <TotalCells subject={company} showSessions={showSessions} />
            </SubjectRow>
            {teams.map((team) => {
              const isOpen = team.id === openTeam.id && !collapsed;
              return (
                <Fragment key={team.id}>
                  <SubjectRow
                    selected={team.id === subject.id}
                    onSelect={() => selectTeam(team)}
                    name={
                      <button type="button" aria-expanded={isOpen} className={cn(NAME_BUTTON, "font-medium")}>
                        <ChevronRight
                          aria-hidden="true"
                          className={cn(
                            "size-4 shrink-0 text-muted-foreground transition-transform motion-reduce:transition-none",
                            isOpen && "rotate-90",
                          )}
                        />
                        <span className="truncate" title={team.name}>
                          {team.name}
                        </span>
                      </button>
                    }
                  >
                    {cells(team)}
                  </SubjectRow>
                  {isOpen &&
                    members.map((member) => (
                      <SubjectRow
                        key={member.id}
                        selected={member.id === subject.id}
                        onSelect={() => onSelect({ teamId: team.id, personId: member.id })}
                        name={
                          <button
                            type="button"
                            aria-pressed={member.id === subject.id}
                            className={cn(NAME_BUTTON, "pl-9")}
                          >
                            <span className="truncate" title={member.name}>
                              {member.name}
                            </span>
                          </button>
                        }
                      >
                        {cells(member)}
                      </SubjectRow>
                    ))}
                  {isOpen && message && (
                    <tr>
                      <td colSpan={showSessions ? 5 : 4} className="py-2 pl-8 text-xs text-muted-foreground">
                        {t(`lensSpendInsights.teams.${message}`)}
                      </td>
                    </tr>
                  )}
                </Fragment>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="mt-3 max-w-prose text-xs leading-5 text-muted-foreground">
        {t("lensSpendInsights.teams.footnote")}
      </p>
    </>
  );
}

const NAME_BUTTON =
  "flex w-full items-center gap-1.5 rounded-sm text-left outline-none focus-visible:ring-2 focus-visible:ring-ring";

function SubjectRow({
  name,
  selected,
  onSelect,
  children,
}: {
  name: ReactNode;
  selected: boolean;
  onSelect: () => void;
  children: ReactNode;
}) {
  return (
    <tr
      onClick={onSelect}
      className={cn(
        "group/row cursor-pointer [&>td]:h-9 [&>td]:first:rounded-l-md [&>td]:last:rounded-r-md",
        selected ? "text-insight-spend [&>td]:bg-muted" : "[&>td]:bg-card hover:[&>td]:bg-muted/60",
      )}
    >
      <td className="sticky left-0 z-raised px-2">{name}</td>
      {children}
    </tr>
  );
}

function HeatCell({ value, max, color, children }: { value: number; max: number; color: string; children: ReactNode }) {
  const weight = heatWeight(value, max);
  return (
    <td className="px-0.5 py-0">
      <div
        className={cn(
          "flex h-9 items-center justify-end rounded-md px-3 font-medium tabular-nums",
          weight >= DARK_CELL ? "text-white dark:text-background" : "text-foreground",
        )}
        style={{ backgroundColor: `color-mix(in oklab, ${color} ${weight}%, var(--card))` }}
      >
        {children}
      </div>
    </td>
  );
}

function TotalCells({ subject, showSessions }: { subject: Subject; showSessions: boolean }) {
  const total = "px-3.5 text-right font-medium text-foreground tabular-nums";
  return (
    <>
      <td className={total}>{exactUsd(subject.spend)}</td>
      <td className={total}>{subject.mergedPrs === null ? "—" : subject.mergedPrs.toLocaleString("en-US")}</td>
      <td className={total}>—</td>
      {showSessions && (
        <td className="px-3 text-right font-medium text-foreground tabular-nums">
          {subject.sessions?.toLocaleString("en-US")}
        </td>
      )}
    </>
  );
}

function SubjectCells({
  subject,
  maxSpend,
  maxPrs,
  showSessions,
}: {
  subject: Subject;
  maxSpend: number;
  maxPrs: number;
  showSessions: boolean;
}) {
  const { t } = useTranslation();
  const perPr = costPerPr(subject);
  return (
    <>
      <HeatCell value={subject.spend} max={maxSpend} color="var(--insight-1)">
        {exactUsd(subject.spend)}
      </HeatCell>
      {subject.mergedPrs === null ? (
        <td className="px-0.5 py-0">
          <div className="flex h-9 items-center justify-end rounded-md bg-muted/60 px-3 text-xs text-muted-foreground">
            {t("lensSpendInsights.teams.noPrData")}
          </div>
        </td>
      ) : (
        <HeatCell value={subject.mergedPrs} max={maxPrs} color="var(--insight-outcome)">
          {subject.mergedPrs.toLocaleString("en-US")}
        </HeatCell>
      )}
      <td className="px-3 text-right text-foreground tabular-nums">{perPr === null ? "—" : formatUsd(perPr)}</td>
      {showSessions && (
        <td className="px-3 text-right text-foreground tabular-nums">
          {subject.sessions === null ? "—" : subject.sessions.toLocaleString("en-US")}
        </td>
      )}
    </>
  );
}

function SubjectDetail({ subject, onViewWork }: { subject: Subject; onViewWork: (task?: string) => void }) {
  const { t } = useTranslation();
  const facts = [
    t("lensSpendInsights.teams.spent", { spend: exactUsd(subject.spend) }),
    subject.sessions !== null && sessionCount(subject.sessions, t),
    subject.mergedPrs !== null && t("lensSpendInsights.teams.prCount", { count: subject.mergedPrs }),
  ].filter(Boolean);
  const { gatewaySpend } = subject;
  return (
    <section aria-label={subject.name} aria-live="polite">
      <h3 className="text-base leading-6 font-semibold tracking-tight">{subject.name}</h3>
      <p className="mt-0.5 text-xs leading-5 text-muted-foreground tabular-nums">{facts.join(" · ")}</p>
      <h4 className="mt-5 text-sm leading-5 font-medium">{t("lensSpendInsights.teams.gatewayByTask")}</h4>
      <TaskBars tasks={foldTasks(subject.tasks, VISIBLE_TASKS)} onOpen={onViewWork} />
      {gatewaySpend !== null && (
        <p className="mt-2 text-xs leading-5 text-muted-foreground tabular-nums">
          {t("lensSpendInsights.teams.sources", {
            gateway: exactUsd(gatewaySpend),
            subscriptions: formatWholeUsd(subject.spend - gatewaySpend),
          })}
        </p>
      )}
      <Button variant="outline" size="sm" className="mt-5" onClick={() => onViewWork()}>
        {t("lensSpendInsights.actions.viewWork")}
      </Button>
    </section>
  );
}
