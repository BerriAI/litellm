"use client";

import { ChevronLeft, ChevronRight, Trash2 } from "lucide-react";
import Link from "next/link";
import { useState } from "react";
import { useTranslation } from "react-i18next";
import { Button, buttonVariants } from "@/components/ui/button";
import type { Workspace, WorkspaceMachine, WorkspaceUsage } from "@/lib/http/workspacesService";
import { productNames } from "@/i18n/untranslated/productNames";
import { cn } from "@/lib/cva.config";
import { uiHref } from "@/utils/uiHref";
import { budgetIsExhausted, budgetShare, formatUsd } from "../utils";

function Spend({ label, spend, budget }: { label: string; spend: number | undefined; budget: number | undefined }) {
  const { t, i18n } = useTranslation();
  const share = budgetShare(spend, budget);
  const spent = formatUsd(spend, i18n.language);
  if (spent === null) return null;
  const limit = formatUsd(budget, i18n.language);
  return (
    <div className="flex flex-col gap-1 text-sm">
      <div className="flex items-baseline justify-between gap-4">
        <span className="text-muted-foreground">{label}</span>
        <span className="font-medium tabular-nums">
          {limit === null ? spent : t("workspaces.panel.spendOfBudget", { spend: spent, budget: limit })}
        </span>
      </div>
      {share !== null && (
        <div
          role="meter"
          aria-label={label}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={Math.round(share * 100)}
          className="h-1.5 w-full overflow-hidden rounded-full bg-muted"
        >
          <div
            className={share >= 0.9 ? "h-full bg-destructive" : "h-full bg-primary"}
            style={{ width: `${share * 100}%` }}
          />
        </div>
      )}
    </div>
  );
}

function Machines({
  machines,
  deleting,
  onDelete,
}: {
  machines: WorkspaceMachine[];
  deleting: boolean;
  onDelete: (name: string) => void;
}) {
  const { t } = useTranslation();
  const [confirming, setConfirming] = useState<string | null>(null);
  return (
    <div className="flex flex-col gap-1 border-t border-border pt-3 text-sm">
      <span className="text-muted-foreground">{t("workspaces.panel.machines.title")}</span>
      {machines.length === 0 && <span className="text-muted-foreground">{t("workspaces.panel.machines.none")}</span>}
      <ul className="flex flex-col">
        {machines.map((machine) => (
          <li key={machine.name} className="flex items-center justify-between gap-2">
            <span className="truncate font-medium">{machine.name}</span>
            {confirming === machine.name ? (
              <Button
                variant="destructive"
                size="sm"
                disabled={deleting}
                onClick={() => {
                  setConfirming(null);
                  onDelete(machine.name);
                }}
              >
                {t("workspaces.panel.machines.confirmDelete")}
              </Button>
            ) : (
              <span className="flex items-center gap-1">
                <span className="text-muted-foreground">{t(`workspaces.panel.machines.state.${machine.state}`)}</span>
                <Button
                  variant="ghost"
                  size="icon-sm"
                  aria-label={t("workspaces.panel.machines.delete", { name: machine.name })}
                  onClick={() => setConfirming(machine.name)}
                >
                  <Trash2 className="size-4" aria-hidden />
                </Button>
              </span>
            )}
          </li>
        ))}
      </ul>
    </div>
  );
}

interface WorkspacePanelProps {
  workspace: Workspace;
  usage: WorkspaceUsage | undefined;
  machines: WorkspaceMachine[] | undefined;
  deletingMachine: boolean;
  onDeleteMachine: (name: string) => void;
  stopping: boolean;
  onStop: () => void;
  onRepositoryAccess: () => void;
  onShowAll?: () => void;
}

export function WorkspacePanel({
  workspace,
  usage,
  machines,
  deletingMachine,
  onDeleteMachine,
  stopping,
  onStop,
  onRepositoryAccess,
  onShowAll,
}: WorkspacePanelProps) {
  const { t } = useTranslation();
  const [open, setOpen] = useState(false);
  const exhausted = budgetIsExhausted(usage);
  const link = cn(buttonVariants({ variant: "ghost", size: "sm" }), "justify-start");

  if (!open)
    return (
      <button
        type="button"
        aria-expanded={false}
        aria-label={t(exhausted ? "workspaces.panel.showBudgetReached" : "workspaces.panel.show")}
        onClick={() => setOpen(true)}
        className={cn(
          "absolute right-0 top-1/2 z-floating flex h-12 w-5 -translate-y-1/2 items-center justify-center rounded-l-md border border-r-0 shadow-sm",
          exhausted
            ? "border-destructive bg-destructive text-white"
            : "border-border bg-background text-muted-foreground hover:text-foreground",
        )}
      >
        <ChevronLeft className="size-4" aria-hidden />
      </button>
    );

  return (
    <aside
      aria-label={productNames.liteLLMWorkspaces}
      className="absolute right-0 top-1/2 z-floating flex w-72 -translate-y-1/2 flex-col gap-3 rounded-l-lg border border-r-0 border-border bg-background p-4 shadow-lg"
    >
      <div className="flex items-center justify-between gap-2">
        <span className="text-sm font-semibold">{productNames.liteLLMWorkspaces}</span>
        <Button
          variant="ghost"
          size="icon-sm"
          aria-expanded
          aria-label={t("workspaces.panel.hide")}
          onClick={() => setOpen(false)}
        >
          <ChevronRight className="size-4" aria-hidden />
        </Button>
      </div>
      {exhausted && (
        <p role="alert" className="rounded-md bg-destructive/10 px-3 py-2 text-sm text-destructive">
          {t("workspaces.panel.budgetReached")}
        </p>
      )}
      {workspace.team_alias && (
        <div className="flex items-baseline justify-between gap-4 text-sm">
          <span className="text-muted-foreground">{t("workspaces.panel.team")}</span>
          <span className="font-medium">{workspace.team_alias}</span>
        </div>
      )}
      <Spend label={t("workspaces.panel.workspaceSpend")} spend={usage?.spend} budget={usage?.budget} />
      <Spend label={t("workspaces.panel.teamSpend")} spend={usage?.teamSpend} budget={usage?.teamBudget} />
      {machines && <Machines machines={machines} deleting={deletingMachine} onDelete={onDeleteMachine} />}
      <div className="-mx-2 flex flex-col border-t border-border pt-2">
        <Link className={link} href={uiHref("usage")}>
          {t("workspaces.panel.usage")}
        </Link>
        <Link className={link} href={uiHref("logs")}>
          {t("workspaces.panel.sessionCosts")}
        </Link>
        <Button variant="ghost" size="sm" className="justify-start" onClick={onRepositoryAccess}>
          {t("workspaces.panel.repositoryAccess")}
        </Button>
        {onShowAll && (
          <Button variant="ghost" size="sm" className="justify-start" onClick={onShowAll}>
            {t("workspaces.tabs.all")}
          </Button>
        )}
      </div>
      <Button variant="outline" size="sm" disabled={stopping} onClick={onStop}>
        {t("workspaces.panel.stop")}
      </Button>
    </aside>
  );
}
