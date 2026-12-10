"use client";

import Link from "next/link";
import { useTranslation } from "react-i18next";
import { Button, buttonVariants } from "@/components/ui/button";
import type { Workspace, WorkspaceUsage } from "@/lib/http/workspacesService";
import { productNames } from "@/i18n/untranslated/productNames";
import { uiHref } from "@/utils/uiHref";
import { budgetIsExhausted, budgetShare, formatUsd } from "../utils";

function Spend({ label, spend, budget }: { label: string; spend: number | undefined; budget: number | undefined }) {
  const { t, i18n } = useTranslation();
  const share = budgetShare(spend, budget);
  const spent = formatUsd(spend, i18n.language);
  if (spent === null) return null;
  const limit = formatUsd(budget, i18n.language);
  return (
    <div className="flex items-center gap-2 text-sm">
      <span className="text-muted-foreground">{label}</span>
      <span className="font-medium tabular-nums">
        {limit === null ? spent : t("workspaces.bar.spendOfBudget", { spend: spent, budget: limit })}
      </span>
      {share !== null && (
        <div
          role="meter"
          aria-label={label}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={Math.round(share * 100)}
          className="h-1.5 w-20 overflow-hidden rounded-full bg-muted"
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

interface WorkspaceBarProps {
  workspace: Workspace;
  usage: WorkspaceUsage | undefined;
  stopping: boolean;
  onStop: () => void;
  onRepositoryAccess: () => void;
}

export function WorkspaceBar({ workspace, usage, stopping, onStop, onRepositoryAccess }: WorkspaceBarProps) {
  const { t } = useTranslation();
  return (
    <div className="shrink-0 border-b border-border bg-background">
      <div className="flex flex-wrap items-center gap-x-6 gap-y-2 px-4 py-2">
        <span className="text-sm font-semibold">{productNames.liteLLMWorkspaces}</span>
        {workspace.team_alias && (
          <div className="flex items-center gap-2 text-sm">
            <span className="text-muted-foreground">{t("workspaces.bar.team")}</span>
            <span className="font-medium">{workspace.team_alias}</span>
          </div>
        )}
        <Spend label={t("workspaces.bar.workspaceSpend")} spend={usage?.spend} budget={usage?.budget} />
        <Spend label={t("workspaces.bar.teamSpend")} spend={usage?.teamSpend} budget={usage?.teamBudget} />
        <div className="ml-auto flex items-center gap-1">
          <Link className={buttonVariants({ variant: "ghost", size: "sm" })} href={uiHref("usage")}>
            {t("workspaces.bar.usage")}
          </Link>
          <Link className={buttonVariants({ variant: "ghost", size: "sm" })} href={uiHref("logs")}>
            {t("workspaces.bar.sessionCosts")}
          </Link>
          <Button variant="ghost" size="sm" onClick={onRepositoryAccess}>
            {t("workspaces.bar.repositoryAccess")}
          </Button>
          <Button variant="outline" size="sm" disabled={stopping} onClick={onStop}>
            {t("workspaces.bar.stop")}
          </Button>
        </div>
      </div>
      {budgetIsExhausted(usage) && (
        <p role="alert" className="border-t border-border bg-destructive/10 px-4 py-2 text-sm text-destructive">
          {t("workspaces.bar.budgetReached")}
        </p>
      )}
    </div>
  );
}
