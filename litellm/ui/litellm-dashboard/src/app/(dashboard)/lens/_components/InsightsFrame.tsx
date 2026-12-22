"use client";

import type { ReactNode, Ref } from "react";
import { ArrowUpRight, ChevronRight, Download } from "lucide-react";
import { useTranslation } from "react-i18next";
import { OTHER_COLOR } from "@/app/(dashboard)/usage/_components/components/overview/overviewData";
import { PANEL_INSET_X, Stat } from "@/app/(dashboard)/usage/_components/components/overview/Primitives";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/cva.config";
import { uiHref } from "@/utils/uiHref";
import type { CacheUse } from "./spendInsightsApi";
import { formatWholeUsd, OTHER_TASKS, type TaskShare, UNLABELED } from "./spendInsightsData";
import { useTaskLabel } from "./useTaskLabel";

export function InsightsFrame({
  title,
  scope,
  subtitle,
  actions,
  sectionRef,
  children,
}: {
  title: string;
  scope: string;
  subtitle: ReactNode;
  actions?: ReactNode;
  sectionRef?: Ref<HTMLElement>;
  children: ReactNode;
}) {
  return (
    <section
      ref={sectionRef}
      aria-label={title}
      tabIndex={-1}
      className="min-w-0 scroll-mt-4 overflow-hidden rounded-xl border bg-card outline-none"
    >
      <header className={cn("flex flex-wrap items-start justify-between gap-x-6 gap-y-3 py-5", PANEL_INSET_X)}>
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1">
            <h2 className="text-lg leading-6 font-semibold tracking-tight text-foreground">{title}</h2>
            <Badge variant="secondary">{scope}</Badge>
          </div>
          <p className="mt-0.5 text-xs leading-5 text-muted-foreground">{subtitle}</p>
        </div>
        {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
      </header>
      {children}
    </section>
  );
}

export function KpiStrip({ children }: { children: ReactNode }) {
  return <div className="flex flex-wrap gap-px border-y bg-border">{children}</div>;
}

export function Kpi({
  label,
  value,
  hint,
  exact,
  charted = false,
}: {
  label: string;
  value: string;
  hint?: ReactNode;
  exact?: string;
  charted?: boolean;
}) {
  return (
    <div
      role="group"
      aria-label={label}
      className={cn(
        "min-w-0 flex-[1_1_9rem] py-4 whitespace-nowrap xl:flex-auto",
        PANEL_INSET_X,
        "xl:px-3.5 xl:first:pl-5 xl:last:pr-5 2xl:px-5",
        charted ? "bg-muted" : "bg-card",
      )}
    >
      <Stat
        label={
          charted ? (
            <>
              <span aria-hidden="true" className="h-0.5 w-3 rounded-full bg-insight-outcome" />
              {label}
            </>
          ) : (
            label
          )
        }
        value={value}
        exact={exact}
        hint={hint}
        size="strip"
      />
    </div>
  );
}

export function SplitBody({ main, side }: { main: ReactNode; side: ReactNode }) {
  return (
    <div className="grid min-w-0 lg:grid-cols-[minmax(0,8fr)_minmax(0,5fr)]">
      <div className={cn("min-w-0 py-5", PANEL_INSET_X)}>{main}</div>
      <div className={cn("min-w-0 border-t py-5 lg:border-t-0 lg:border-l", PANEL_INSET_X)}>{side}</div>
    </div>
  );
}

export function SectionTitle({ children }: { children: ReactNode }) {
  return <h3 className="text-sm leading-5 font-medium text-foreground">{children}</h3>;
}

const SPEND_COLOR = "var(--insight-1)";
const TASK_ROW = "grid h-9 w-full grid-cols-[8.5rem_minmax(0,1fr)_3.75rem_1rem] items-center gap-3 px-2 text-sm";
const isNamedTask = (task: string): boolean => task !== UNLABELED && task !== OTHER_TASKS;

export function TaskBars({ tasks, onOpen }: { tasks: readonly TaskShare[]; onOpen?: (task: string) => void }) {
  const { t } = useTranslation();
  const taskLabel = useTaskLabel();
  const max = Math.max(0, ...tasks.map((row) => row.spend));
  if (tasks.length === 0) {
    return <p className="py-6 text-sm text-muted-foreground">{t("lensSpendInsights.tasks.empty")}</p>;
  }
  return (
    <ul className="-mx-2 mt-2">
      {tasks.map((row) => {
        const cells = (
          <>
            <span className="truncate" title={taskLabel(row.task)}>
              {taskLabel(row.task)}
            </span>
            <span aria-hidden="true" className="h-2 rounded-full bg-muted">
              <span
                className="block h-2 min-w-1 rounded-full"
                style={{
                  width: `${(row.spend / max) * 100}%`,
                  backgroundColor: isNamedTask(row.task) ? SPEND_COLOR : OTHER_COLOR,
                }}
              />
            </span>
            <span className="text-right font-medium tabular-nums">{formatWholeUsd(row.spend)}</span>
          </>
        );
        const canOpen = onOpen && isNamedTask(row.task);
        return (
          <li key={row.task}>
            {canOpen ? (
              <button
                type="button"
                onClick={() => onOpen(row.task)}
                className={cn(
                  TASK_ROW,
                  "rounded-md text-left outline-none hover:bg-muted focus-visible:ring-2 focus-visible:ring-ring",
                )}
              >
                {cells}
                <ChevronRight aria-hidden="true" className="size-4 text-muted-foreground" />
              </button>
            ) : (
              <div className={TASK_ROW}>{cells}</div>
            )}
          </li>
        );
      })}
    </ul>
  );
}

export function SavingsStrip({ cache }: { cache: CacheUse | null }) {
  const { t } = useTranslation();
  return (
    <div
      className={cn(
        "flex flex-wrap items-center justify-between gap-x-6 gap-y-3 rounded-xl border bg-card py-4",
        PANEL_INSET_X,
      )}
    >
      <div className="min-w-0">
        <p className="text-sm font-medium">
          {cache
            ? t("lensSpendInsights.cache.share", { share: (cache.read_share * 100).toFixed(1) })
            : t("lensSpendInsights.cache.unknown")}
        </p>
        <p className="mt-0.5 text-xs leading-5 text-muted-foreground">
          {cache
            ? t("lensSpendInsights.cache.detail", { count: cache.improvable_sessions })
            : t("lensSpendInsights.cache.compare")}
        </p>
      </div>
      <Button size="sm" nativeButton={false} role="link" render={<a href={uiHref("cost-optimization")} />}>
        {t("lensSpendInsights.actions.findSavings")}
        <ArrowUpRight aria-hidden="true" />
      </Button>
    </div>
  );
}

export function InsightLink({ onClick, children }: { onClick: () => void; children: ReactNode }) {
  return (
    <Button variant="link" size="sm" className="h-auto gap-0.5 px-0 text-insight-spend" onClick={onClick}>
      {children}
      <ChevronRight aria-hidden="true" />
    </Button>
  );
}

export function ReviewBudgetButton() {
  const { t } = useTranslation();
  return (
    <Button variant="outline" size="sm" nativeButton={false} role="link" render={<a href={uiHref("budgets")} />}>
      {t("lensSpendInsights.actions.reviewBudget")}
    </Button>
  );
}

export function ExportButton({ onExport }: { onExport: () => void }) {
  const { t } = useTranslation();
  return (
    <Button variant="outline" size="sm" onClick={onExport}>
      <Download aria-hidden="true" />
      {t("lensSpendInsights.actions.exportReport")}
    </Button>
  );
}
