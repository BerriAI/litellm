"use client";

import type { ReactNode } from "react";
import { ChevronRight } from "lucide-react";
import { useTranslation } from "react-i18next";
import { OTHER_COLOR } from "@/app/(dashboard)/usage/_components/components/overview/overviewData";
import { cn } from "@/lib/cva.config";
import { UNLABELED } from "./apiReport";
import { groupBy } from "./groupBy";
import { formatPercent, signedChange, wholeUsd } from "./insightsFormat";
import type { CacheUse, Measure, TaskSpend, UnavailableReason } from "./insightsTypes";
import { useTaskLabel } from "./useTaskLabel";

export function InsightsCard({
  title,
  subtitle,
  children,
}: {
  title: string;
  subtitle: ReactNode;
  children: ReactNode;
}) {
  return (
    <section aria-label={title} className="min-w-0 overflow-hidden rounded-xl border bg-card">
      <header className="px-5 pt-5 pb-5">
        <h2 className="text-xl leading-7 font-bold tracking-tight">{title}</h2>
        <p className="mt-0.5 text-sm leading-5 text-muted-foreground">{subtitle}</p>
      </header>
      {children}
    </section>
  );
}

export interface KpiItem {
  label: string;
  measure: Measure;
  format: (value: number) => string;
  hint?: string | null;
  tinted?: boolean;
}

export function KpiStrip({ items, note }: { items: readonly KpiItem[]; note?: string }) {
  const { t, i18n } = useTranslation();
  const missing = groupBy(
    items.filter(({ measure }) => measure.kind === "unavailable"),
    ({ measure }) => (measure.kind === "unavailable" ? measure.reason : "noData"),
  );
  const list = new Intl.ListFormat(i18n.language, { type: "conjunction" });
  const notes = [...missing].map(([reason, group]) =>
    t("lensSpendInsights.unavailable.note", {
      reason: t(`lensSpendInsights.unavailable.${reason}`),
      names: list.format(group.map(({ label }) => label)),
    }),
  );
  return (
    <div className="border-y">
      <div className="flex flex-wrap gap-px bg-border xl:flex-nowrap">
        {items.map((item) => (
          <Kpi key={item.label} {...item} />
        ))}
      </div>
      {(notes.length > 0 || note) && (
        <p className="border-t px-5 py-2.5 text-sm leading-5 text-muted-foreground">
          {[...notes, note].filter(Boolean).join(" ")}
        </p>
      )}
    </div>
  );
}

function Kpi({ label, measure, format, hint, tinted = false }: KpiItem) {
  const change =
    measure.kind === "value" && measure.previous ? signedChange(measure.value, measure.previous) : undefined;
  return (
    <div
      role="group"
      aria-label={label}
      className={cn(
        "min-w-0 flex-[1_1_9rem] px-5 py-4 xl:flex-auto xl:px-3.5 xl:first:pl-5 2xl:px-5",
        tinted ? "bg-muted" : "bg-card",
      )}
    >
      <p
        className={cn("text-sm leading-5 whitespace-nowrap text-muted-foreground", tinted && "text-(--insight-accent)")}
      >
        {label}
      </p>
      <p className="text-[1.65rem] leading-9 font-bold tracking-tight">
        {measure.kind === "value" ? format(measure.value) : <NotAvailable reason={measure.reason} />}
      </p>
      <p className="min-h-5 text-sm leading-5 text-muted-foreground">{measure.kind === "value" && (hint ?? change)}</p>
    </div>
  );
}

export function NotAvailable({ reason }: { reason: UnavailableReason }) {
  const { t } = useTranslation();
  return (
    <span title={t(`lensSpendInsights.unavailable.${reason}`)} className="font-normal text-muted-foreground">
      <span aria-hidden="true">—</span>
      <span className="sr-only">{t("lensSpendInsights.unavailable.title")}</span>
    </span>
  );
}

export function CardColumns({ main, side }: { main: ReactNode; side: ReactNode }) {
  return (
    <div className="grid min-w-0 lg:grid-cols-[minmax(0,8fr)_minmax(0,5fr)]">
      <div className="min-w-0 px-5 py-5">{main}</div>
      <div className="min-w-0 border-t px-5 py-5 lg:border-t-0 lg:border-l">{side}</div>
    </div>
  );
}

export function SectionTitle({ children }: { children: ReactNode }) {
  return <h3 className="text-base leading-6 font-bold">{children}</h3>;
}

const TASK_ROW =
  "grid min-h-9 w-full grid-cols-[8.75rem_minmax(0,1fr)_3.75rem_1rem] items-center gap-3 px-2 text-left text-sm";

export function TaskBars({
  tasks,
  selected,
  onSelect,
}: {
  tasks: readonly TaskSpend[];
  selected: string | null;
  onSelect: (task: string) => void;
}) {
  const { t } = useTranslation();
  const taskLabel = useTaskLabel();
  const max = Math.max(0, ...tasks.map(({ spend }) => spend));
  if (tasks.length === 0) {
    return <p className="py-4 text-sm text-muted-foreground">{t("lensSpendInsights.tasks.empty")}</p>;
  }
  return (
    <ul className="-mx-2 mt-1.5">
      {tasks.map(({ task, spend }) => (
        <li key={task}>
          <button
            type="button"
            aria-pressed={selected === task}
            onClick={() => onSelect(task)}
            className={cn(
              TASK_ROW,
              "rounded-md outline-none hover:bg-muted focus-visible:ring-2 focus-visible:ring-ring",
              selected === task && "bg-muted",
            )}
          >
            <span className="truncate" title={taskLabel(task)}>
              {taskLabel(task)}
            </span>
            <span aria-hidden="true" className="h-2 rounded-full bg-muted-foreground/12">
              <span
                className="block h-2 min-w-1 rounded-full"
                style={{
                  width: `${(spend / max) * 100}%`,
                  backgroundColor: task === UNLABELED ? OTHER_COLOR : "var(--insight-accent)",
                }}
              />
            </span>
            <span className="text-right font-bold">{wholeUsd(spend)}</span>
            <ChevronRight aria-hidden="true" className="size-4 text-foreground" />
          </button>
        </li>
      ))}
    </ul>
  );
}

export function CacheFooter({ cache }: { cache: CacheUse | null }) {
  const { t } = useTranslation();
  return (
    <footer className="border-t px-5 py-4">
      <p className="text-base leading-6 font-bold">
        {cache
          ? t("lensSpendInsights.cache.share", { share: formatPercent(cache.readShare) })
          : t("lensSpendInsights.cache.unavailable")}
      </p>
      <p className="text-sm leading-5 text-muted-foreground">
        {cache
          ? t("lensSpendInsights.cache.improvable", { count: cache.improvableSessions })
          : t("lensSpendInsights.unavailable.notConnected")}
      </p>
    </footer>
  );
}

export function ChartTable({
  caption,
  columns,
  rows,
}: {
  caption: string;
  columns: readonly string[];
  rows: readonly (readonly string[])[];
}) {
  return (
    <div className="sr-only">
      <table>
        <caption>{caption}</caption>
        <thead>
          <tr>
            {columns.map((column) => (
              <th key={column} scope="col">
                {column}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map(([name, ...cells]) => (
            <tr key={name}>
              <th scope="row">{name}</th>
              {cells.map((cell, i) => (
                <td key={columns[i + 1]}>{cell}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
