import type { BudgetAssignRequest } from "@/app/(dashboard)/hooks/budgets/useBudgets";

export const KNOWN_USER_AGENT_IDS = [
  "claude-code",
  "claude-desktop",
  "codex",
  "cursor",
  "copilot",
  "opencode",
  "antigravity",
  "gemini-cli",
] as const;

export interface UserAgentAssignmentDraft {
  readonly id: string;
  readonly userAgent: string;
  readonly teamId: string | null;
}

export type AssignBudgetValidationError =
  | "budgetRequired"
  | "targetRequired"
  | "teamRequiredForUserAgent"
  | "userAgentRequiredForTeam";

export type AssignBudgetPayloadResult =
  | { readonly ok: true; readonly payload: BudgetAssignRequest }
  | { readonly ok: false; readonly error: AssignBudgetValidationError };

export interface AssignBudgetFormInput {
  readonly budgetId: string | null;
  readonly selectedEndUserIds: readonly string[];
  readonly manualEndUserIds: string;
  readonly userAgentRows: readonly UserAgentAssignmentDraft[];
}

export const buildAssignBudgetPayload = ({
  budgetId,
  selectedEndUserIds,
  manualEndUserIds,
  userAgentRows,
}: AssignBudgetFormInput): AssignBudgetPayloadResult => {
  const normalizedBudgetId = budgetId?.trim() ?? "";
  if (!normalizedBudgetId) {
    return { ok: false, error: "budgetRequired" };
  }

  const endUserSet = new Set<string>();
  for (const id of selectedEndUserIds) {
    const trimmed = id.trim();
    if (trimmed) {
      endUserSet.add(trimmed);
    }
  }
  for (const token of manualEndUserIds.split(",")) {
    const trimmed = token.trim();
    if (trimmed) {
      endUserSet.add(trimmed);
    }
  }

  const userAgentAssignments: NonNullable<BudgetAssignRequest["user_agent_assignments"]> = [];
  const seenPairs = new Set<string>();

  for (const row of userAgentRows) {
    const userAgent = row.userAgent.trim();
    const teamId = row.teamId?.trim() ?? "";
    if (!userAgent && !teamId) {
      continue;
    }
    if (userAgent && !teamId) {
      return { ok: false, error: "teamRequiredForUserAgent" };
    }
    if (!userAgent && teamId) {
      return { ok: false, error: "userAgentRequiredForTeam" };
    }
    const pairKey = `${userAgent}\0${teamId}`;
    if (!seenPairs.has(pairKey)) {
      seenPairs.add(pairKey);
      userAgentAssignments.push({ user_agent: userAgent, team_id: teamId });
    }
  }

  const endUserIds = Array.from(endUserSet);
  if (endUserIds.length === 0 && userAgentAssignments.length === 0) {
    return { ok: false, error: "targetRequired" };
  }

  return {
    ok: true,
    payload: {
      budget_id: normalizedBudgetId,
      end_user_ids: endUserIds,
      user_agent_assignments: userAgentAssignments,
    },
  };
};
