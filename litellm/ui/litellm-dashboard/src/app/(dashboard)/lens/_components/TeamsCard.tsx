"use client";

import { Fragment, type ReactNode, useState } from "react";
import { ChevronRight } from "lucide-react";
import { useTranslation } from "react-i18next";
import { formatUsd } from "@/app/(dashboard)/usage/_components/components/overview/overviewData";
import { cn } from "@/lib/cva.config";
import { CacheFooter, CardColumns, InsightsCard, KpiStrip, NotAvailable, SectionTitle, TaskBars } from "./CardParts";
import { exactUsd, formatCount, formatTokens, wholeUsd } from "./insightsFormat";
import type { InsightsReport, RowSelection, SpendRow, TeamRow } from "./insightsTypes";
import { periodLabel } from "./periods";

export interface ResolvedRow {
  team: TeamRow;
  person: SpendRow | null;
}

export function TeamsCard({
  report,
  isDemo,
  row,
  selectedTask,
  onSelectRow,
  onSelectTask,
}: {
  report: InsightsReport;
  isDemo: boolean;
  row: ResolvedRow | null;
  selectedTask: string | null;
  onSelectRow: (row: RowSelection) => void;
  onSelectTask: (task: string) => void;
}) {
  const { t, i18n } = useTranslation();
  const { company, period } = report;
  const { gatewaySpend } = company;
  const dates = periodLabel(period, i18n.language);
  const sources = t(
    gatewaySpend === null ? "lensSpendInsights.outcomes.sources.gateway" : "lensSpendInsights.teams.sources",
  );
  const gatewayOnly = t("lensSpendInsights.kpis.gatewayOnly");
  return (
    <InsightsCard title={t("lensSpendInsights.teams.title")} subtitle={`${dates} · ${sources}`}>
      <KpiStrip
        items={[
          {
            label: t("lensSpendInsights.kpis.aiSpend"),
            measure: { kind: "value", value: company.spend, previous: null },
            format: wholeUsd,
            hint:
              gatewaySpend === null ? null : t("lensSpendInsights.kpis.viaGateway", { spend: wholeUsd(gatewaySpend) }),
          },
          {
            label: t("lensSpendInsights.kpis.aiTokens"),
            measure: { kind: "value", value: company.tokens, previous: null },
            format: formatTokens,
            hint: t("lensSpendInsights.teams.sessionCount", {
              count: company.sessions,
              total: formatCount(company.sessions),
            }),
          },
          {
            label: t("lensSpendInsights.kpis.costPerSession"),
            measure: company.costPerSession,
            format: exactUsd,
            hint: gatewayOnly,
          },
          {
            label: t("lensSpendInsights.kpis.costPerMillionTokens"),
            measure: company.costPerMillionTokens,
            format: exactUsd,
            hint: gatewayOnly,
          },
        ]}
      />
      {row && (
        <CardColumns
          main={<TeamTable teams={report.teams} isDemo={isDemo} row={row} onSelectRow={onSelectRow} />}
          side={<RowDetail row={row.person ?? row.team} selectedTask={selectedTask} onSelectTask={onSelectTask} />}
        />
      )}
      <CacheFooter cache={company.cache} />
    </InsightsCard>
  );
}

const peopleNoteKey = (status: TeamRow["people"]["status"]) =>
  `lensSpendInsights.teams.people.${status === "ready" ? "empty" : status}` as const;

const NAME_BUTTON =
  "flex w-full items-center gap-1.5 rounded-sm text-left outline-none focus-visible:ring-2 focus-visible:ring-ring";

function TeamTable({
  teams,
  isDemo,
  row,
  onSelectRow,
}: {
  teams: readonly TeamRow[];
  isDemo: boolean;
  row: ResolvedRow;
  onSelectRow: (row: RowSelection) => void;
}) {
  const { t } = useTranslation();
  const [collapsedTeam, setCollapsedTeam] = useState<string | null>(null);
  const maxSpend = Math.max(...teams.map(({ spend }) => spend));
  const maxPrs = Math.max(0, ...teams.map(({ mergedPrs }) => (mergedPrs.kind === "value" ? mergedPrs.value : 0)));
  const splitByModel = teams.some(
    ({ mergedPrs }) => mergedPrs.kind === "unavailable" && mergedPrs.reason === "notByModel",
  );
  const liveFootnote = isDemo ? "demo" : "live";
  const footnote = splitByModel ? "byModel" : liveFootnote;
  const selectTeam = (team: TeamRow) => {
    const closes = team.id === row.team.id && row.person === null && collapsedTeam !== team.id;
    setCollapsedTeam(closes ? team.id : null);
    onSelectRow({ teamId: team.id, personId: null });
  };
  const cells = (spendRow: SpendRow) => <RowCells row={spendRow} maxSpend={maxSpend} maxPrs={maxPrs} />;
  return (
    <>
      <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <SectionTitle>{t("lensSpendInsights.teams.tableTitle")}</SectionTitle>
        <p className="text-sm text-muted-foreground">
          <span className="dark:hidden">{t("lensSpendInsights.teams.darkerHint")}</span>
          <span className="hidden dark:inline">{t("lensSpendInsights.teams.brighterHint")}</span>
        </p>
      </div>
      <div className="-mx-2 mt-1 overflow-x-auto">
        <table className="w-full min-w-[37rem] table-fixed border-separate border-spacing-x-0 border-spacing-y-1 text-sm">
          <thead>
            <tr className="text-muted-foreground">
              <th scope="col" className="h-9 px-2 text-left font-normal">
                {t("lensSpendInsights.teams.teamOrPerson")}
              </th>
              <th scope="col" className="w-28 px-3.5 text-right font-normal xl:w-32">
                {t("lensSpendInsights.kpis.aiSpend")}
              </th>
              <th scope="col" className="w-28 px-3.5 text-right font-normal xl:w-32">
                {t("lensSpendInsights.kpis.mergedPrs")}
              </th>
              <th scope="col" className="w-22 px-3 text-right font-normal whitespace-nowrap">
                {t("lensSpendInsights.teams.costPerPr")}
              </th>
              <th scope="col" className="w-22 px-3 text-right font-normal whitespace-nowrap">
                {t("lensSpendInsights.teams.sessions")}
              </th>
            </tr>
          </thead>
          <tbody>
            {teams.map((team) => {
              const isOpen = team.id === row.team.id && collapsedTeam !== team.id;
              const { status, rows } = team.people;
              const showsPeopleNote = isOpen && rows.length === 0;
              return (
                <Fragment key={team.id}>
                  <TableRow
                    selected={team.id === row.team.id && row.person === null}
                    onSelect={() => selectTeam(team)}
                    name={
                      <button type="button" aria-expanded={isOpen} className={NAME_BUTTON}>
                        <ChevronRight
                          aria-hidden="true"
                          className={cn(
                            "size-4 shrink-0 transition-transform motion-reduce:transition-none",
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
                  </TableRow>
                  {isOpen &&
                    rows.map((person) => (
                      <TableRow
                        key={person.id}
                        selected={person.id === row.person?.id}
                        onSelect={() => onSelectRow({ teamId: team.id, personId: person.id })}
                        name={
                          <button
                            type="button"
                            aria-pressed={person.id === row.person?.id}
                            className={cn(NAME_BUTTON, "pl-9")}
                          >
                            <span className="truncate" title={person.name}>
                              {person.name}
                            </span>
                          </button>
                        }
                      >
                        {cells(person)}
                      </TableRow>
                    ))}
                  {showsPeopleNote && (
                    <tr>
                      <td colSpan={5} className="py-2 pl-9 text-sm text-muted-foreground">
                        {t(peopleNoteKey(status))}
                      </td>
                    </tr>
                  )}
                </Fragment>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="mt-2 max-w-prose text-sm leading-5 text-muted-foreground">
        {t(`lensSpendInsights.teams.footnote.${footnote}`)}
      </p>
    </>
  );
}

function TableRow({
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
        "cursor-pointer [&>td]:h-9 [&>td]:first:rounded-l-md [&>td]:last:rounded-r-md",
        selected
          ? "[&>td]:bg-muted [&>td]:first:font-bold [&>td]:first:text-(--insight-accent)"
          : "[&>td]:bg-card hover:[&>td]:bg-muted/60",
      )}
    >
      <td className="sticky left-0 z-raised px-2">{name}</td>
      {children}
    </tr>
  );
}

const SPEND_STEPS = [0.1, 0.2, 0.4, 0.75];
const PR_STEPS = [0.2, 0.75];
const heatColor = (scale: "spend" | "prs", step: number): string => `var(--heat-${scale}-${step})`;
const heatStep = (share: number, steps: readonly number[]): number => steps.filter((step) => share > step).length + 1;

function HeatCell({ background, strong, children }: { background: string; strong: boolean; children: ReactNode }) {
  return (
    <td className="px-0.5 py-0">
      <div
        className={cn(
          "flex h-9 items-center justify-end rounded-[4px] px-3 font-bold",
          strong ? "text-white" : "text-foreground",
        )}
        style={{ backgroundColor: background }}
      >
        {children}
      </div>
    </td>
  );
}

function RowCells({ row, maxSpend, maxPrs }: { row: SpendRow; maxSpend: number; maxPrs: number }) {
  const { t } = useTranslation();
  const prs = row.mergedPrs.kind === "value" ? row.mergedPrs.value : null;
  const spendStep = heatStep(row.spend / maxSpend, SPEND_STEPS);
  const prStep = prs === null ? 0 : heatStep(prs / Math.max(1, maxPrs), PR_STEPS);
  return (
    <>
      <HeatCell background={heatColor("spend", spendStep)} strong={spendStep >= 4}>
        <span className={cn(spendStep === 5 && "dark:text-background")}>{exactUsd(row.spend)}</span>
      </HeatCell>
      {prs === null ? (
        <td className="px-0.5 py-0">
          <div className="flex h-9 items-center justify-end rounded-[4px] bg-muted px-3 whitespace-nowrap text-muted-foreground">
            {row.mergedPrs.kind === "unavailable" && row.mergedPrs.reason === "notByModel" ? (
              <NotAvailable reason={row.mergedPrs.reason} />
            ) : (
              t("lensSpendInsights.teams.noPrData")
            )}
          </div>
        </td>
      ) : (
        <HeatCell background={heatColor("prs", prStep)} strong={prStep === 3}>
          <span className={cn(prStep === 3 && "dark:text-background")}>{formatCount(prs)}</span>
        </HeatCell>
      )}
      <td className="px-3 text-right">{prs ? formatUsd(row.spend / prs) : "—"}</td>
      <td className="px-3 text-right">{row.sessions === null ? "—" : formatCount(row.sessions)}</td>
    </>
  );
}

function RowDetail({
  row,
  selectedTask,
  onSelectTask,
}: {
  row: SpendRow;
  selectedTask: string | null;
  onSelectTask: (task: string) => void;
}) {
  const { t } = useTranslation();
  const { gatewaySpend, subscriptionSpend, sessions, mergedPrs } = row;
  const facts = [
    t("lensSpendInsights.teams.spent", { spend: exactUsd(row.spend) }),
    sessions !== null && t("lensSpendInsights.teams.sessionCount", { count: sessions, total: formatCount(sessions) }),
    mergedPrs.kind === "value" &&
      t("lensSpendInsights.teams.prCount", { count: mergedPrs.value, total: formatCount(mergedPrs.value) }),
  ].filter(Boolean);
  return (
    <section aria-label={row.name} aria-live="polite">
      <h3 className="text-lg leading-7 font-bold tracking-tight">{row.name}</h3>
      <p className="text-sm leading-5 text-muted-foreground">{facts.join(" · ")}</p>
      <h4 className="mt-4 text-base leading-6 font-bold">{t("lensSpendInsights.teams.gatewayByTask")}</h4>
      <TaskBars tasks={row.tasks} selected={selectedTask} onSelect={onSelectTask} />
      {gatewaySpend !== null && (
        <p className="mt-1.5 text-sm leading-5 text-muted-foreground">
          {subscriptionSpend === null
            ? t("lensSpendInsights.teams.viaGateway", { gateway: exactUsd(gatewaySpend) })
            : t("lensSpendInsights.teams.viaGatewayAndSubscriptions", {
                gateway: exactUsd(gatewaySpend),
                subscriptions: wholeUsd(subscriptionSpend),
              })}
        </p>
      )}
    </section>
  );
}
