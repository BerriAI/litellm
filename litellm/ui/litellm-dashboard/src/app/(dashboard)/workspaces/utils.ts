import type { WorkspaceMe, WorkspaceTeam, WorkspaceUsage } from "@/lib/http/workspacesService";

export type WorkspacePhase = "none" | "stopped" | "starting" | "running" | "removed";

export const workspacePhase = (me: Pick<WorkspaceMe, "workspace" | "ready">): WorkspacePhase => {
  const state = me.workspace?.state;
  if (!state) return "none";
  if (state === "user_removed") return "removed";
  if (state === "stopped") return "stopped";
  return me.ready ? "running" : "starting";
};

export const needsTeamChoice = (teams: readonly WorkspaceTeam[]): boolean => teams.length > 1;

export const budgetShare = (spend: number | undefined, budget: number | undefined): number | null => {
  if (spend === undefined || budget === undefined || budget <= 0) return null;
  return Math.min(1, Math.max(0, spend / budget));
};

export const budgetIsExhausted = (usage: WorkspaceUsage | undefined): boolean =>
  budgetShare(usage?.spend, usage?.budget) === 1 || budgetShare(usage?.teamSpend, usage?.teamBudget) === 1;

export const formatUsd = (amount: number | undefined, language: string): string | null => {
  if (amount === undefined) return null;
  const small = amount !== 0 && Math.abs(amount) < 1;
  const options: Intl.NumberFormatOptions = {
    style: "currency",
    currency: "USD",
    minimumFractionDigits: 2,
    maximumFractionDigits: small ? 4 : 2,
  };
  return new Intl.NumberFormat(language, options).format(amount);
};
