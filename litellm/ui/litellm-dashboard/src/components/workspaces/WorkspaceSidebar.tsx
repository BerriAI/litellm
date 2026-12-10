"use client";

import { Trash2 } from "lucide-react";
import Link from "next/link";
import { createContext, useContext, useState, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import { budgetIsExhausted, budgetShare, formatUsd } from "@/app/(dashboard)/workspaces/utils";
import { Button, buttonVariants } from "@/components/ui/button";
import { productNames } from "@/i18n/untranslated/productNames";
import { cn } from "@/lib/cva.config";
import type { Workspace, WorkspaceMachine, WorkspaceUsage } from "@/lib/http/workspacesService";
import { uiHref } from "@/utils/uiHref";

export interface WorkspaceSidebarModel {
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

const SidebarState = createContext<WorkspaceSidebarModel | null>(null);
const SetSidebarState = createContext<(model: WorkspaceSidebarModel | null) => void>(() => {});

export function WorkspaceSidebarProvider({ children }: { children: ReactNode }) {
  const [model, setModel] = useState<WorkspaceSidebarModel | null>(null);
  return (
    <SetSidebarState.Provider value={setModel}>
      <SidebarState.Provider value={model}>{children}</SidebarState.Provider>
    </SetSidebarState.Provider>
  );
}

export function useSetWorkspaceSidebar() {
  return useContext(SetSidebarState);
}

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
    <div className="flex flex-col gap-1 border-t border-sidebar-border pt-3 text-sm">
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

export function WorkspaceSidebar({ collapsed }: { collapsed: boolean }) {
  const model = useContext(SidebarState);
  const { t } = useTranslation();
  if (!model || collapsed) return null;

  const {
    workspace,
    usage,
    machines,
    deletingMachine,
    onDeleteMachine,
    stopping,
    onStop,
    onRepositoryAccess,
    onShowAll,
  } = model;
  const exhausted = budgetIsExhausted(usage);
  const link = cn(buttonVariants({ variant: "ghost", size: "sm" }), "justify-start");

  return (
    <aside aria-label={productNames.liteLLMWorkspaces} className="flex flex-col gap-3 px-3 pb-3 pt-2">
      {exhausted && (
        <p role="alert" className="rounded-md bg-destructive/10 px-3 py-2 text-sm text-destructive">
          {t("workspaces.panel.budgetReached")}
        </p>
      )}
      {workspace.team_alias && (
        <div className="flex items-baseline justify-between gap-4 text-sm">
          <span className="text-muted-foreground">{t("workspaces.panel.team")}</span>
          <span className="truncate font-medium">{workspace.team_alias}</span>
        </div>
      )}
      <Spend label={t("workspaces.panel.workspaceSpend")} spend={usage?.spend} budget={usage?.budget} />
      <Spend label={t("workspaces.panel.teamSpend")} spend={usage?.teamSpend} budget={usage?.teamBudget} />
      {machines && <Machines machines={machines} deleting={deletingMachine} onDelete={onDeleteMachine} />}
      <div className="-mx-2 flex flex-col border-t border-sidebar-border pt-2">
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
