import { z } from "zod";

import { budgetWindowsCodec, modelBudgetsCodec } from "@/components/key_team_helpers/budgetCodecs";
import {
  type BudgetLimitPayloadEntry,
  hasIncompleteBudgetLimits,
} from "@/components/key_team_helpers/budgetLimitsPayload";
import type { ModelMaxBudget } from "@/components/key_team_helpers/ModelMaxBudgetEditor";
import i18n from "@/i18n/i18n";
import { kindsFor } from "@/lib/forms/editForm";

import { MAX_PARALLEL_REQUESTS } from "./default-user-settings/schema";

export interface UserPatch {
  user_email?: string | null;
  user_alias?: string | null;
  user_role?: string | null;
  models?: string[] | null;
  max_budget?: number | null;
  budget_duration?: string | null;
  rollover_max_budget?: number | null;
  tpm_limit?: number | null;
  rpm_limit?: number | null;
  max_parallel_requests?: number | null;
  budget_limits?: BudgetLimitPayloadEntry[] | null;
  model_max_budget?: ModelMaxBudget | null;
  metadata?: Record<string, unknown> | null;
  object_permission?: {
    skills?: string[];
    mcp_servers?: string[];
    mcp_access_groups?: string[];
    mcp_toolsets?: string[];
    mcp_tool_permissions?: Record<string, string[]>;
  };
}

const { text, choice, number, limit, list, listsByKey, json, using, together } = kindsFor<UserPatch>();

const wholeNumber = z.string().refine((typed) => Number.isInteger(Number(typed)) && Number(typed) >= 0, {
  error: () => i18n.t("users.editView.errors.rateLimit"),
});
const budget = z
  .string()
  .min(1, { error: () => i18n.t("users.editView.errors.budgetRequired") })
  .nullable();
const requestLimit = wholeNumber.refine((typed) => Number(typed) <= MAX_PARALLEL_REQUESTS, {
  error: () => i18n.t("users.editView.errors.maxParallelRequests"),
});
const completeWindows = z.any().refine((windows) => !hasIncompleteBudgetLimits(windows), {
  error: () => i18n.t("keyTeamHelpers.budgetWindowsEditor.incompleteError"),
});

const mcpGrants = {
  servers: list("object_permission.mcp_servers"),
  accessGroups: list("object_permission.mcp_access_groups"),
  toolsets: list("object_permission.mcp_toolsets"),
  tools: listsByKey("object_permission.mcp_tool_permissions"),
};

export const userForm = {
  user_email: text("user_email"),
  user_alias: text("user_alias"),
  models: list("models"),
  // /user/update fills in the default budget when a role change to internal_user leaves the budget out.
  account: together({
    role: choice("user_role"),
    max_budget: limit("max_budget", { rule: budget }),
    budget_duration: choice("budget_duration"),
  }),
  rollover_max_budget: number("rollover_max_budget"),
  tpm_limit: number("tpm_limit", { rule: wholeNumber }),
  rpm_limit: number("rpm_limit", { rule: wholeNumber }),
  max_parallel_requests: number("max_parallel_requests", { rule: requestLimit }),
  budget_limits: using("budget_limits", budgetWindowsCodec, { rule: completeWindows }),
  model_max_budget: using("model_max_budget", modelBudgetsCodec),
  metadata: json("metadata"),
  skills: list("object_permission.skills"),
  mcp: together(mcpGrants),
};
