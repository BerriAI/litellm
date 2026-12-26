import { aiToolById } from "@/components/shared/aiTools";

export const AI_TOOL_TAG_PREFIX = "LITELLM_AI_TOOL:";

export type TagBudgetRow = {
  name: string;
  models?: readonly string[] | null;
  spend?: number | null;
  litellm_budget_table?: {
    max_budget?: number | null;
    budget_duration?: string | null;
    budget_reset_at?: string | null;
  } | null;
};

export type ToolBudget = {
  tool_id: string;
  spend: number;
  max_budget: number | null;
  budget_duration: string | null;
  budget_reset_at: string | null;
  tag_exists: boolean;
};

export type ToolBudgetChange = { tool_id: string; max_budget: number | null; budget_duration: string | null };

export type TagWrite =
  | { path: "/tag/new"; body: { name: string; description: string; max_budget: number; budget_duration?: string } }
  | { path: "/tag/update"; body: { name: string; max_budget: number | null; budget_duration: string | null } };

export const DEFAULT_BUDGET_DURATION = "30d";

const tagComponent = (value: string) => value.replaceAll("%", "%25").replaceAll(":", "%3A");

export const aiToolBudgetTag = (toolId: string, teamId: string, userId?: string) => {
  const teamTag = `${AI_TOOL_TAG_PREFIX}${toolId}:team:${tagComponent(teamId)}`;
  return userId === undefined ? teamTag : `${teamTag}:user:${tagComponent(userId)}`;
};

const toolIdOf = (tagName: string, teamId: string, userId?: string) => {
  const suffix = aiToolBudgetTag("", teamId, userId).slice(AI_TOOL_TAG_PREFIX.length);
  if (!tagName.startsWith(AI_TOOL_TAG_PREFIX) || !tagName.endsWith(suffix)) return null;
  const toolId = tagName.slice(AI_TOOL_TAG_PREFIX.length, tagName.length - suffix.length);
  return aiToolById(toolId) || /^user-agent:[a-z0-9][a-z0-9_.-]{0,127}$/.test(toolId) ? toolId : null;
};

export const toToolBudgets = (tags: readonly TagBudgetRow[], teamId: string, userId?: string): ToolBudget[] =>
  tags.flatMap((tag) => {
    const tool_id = toolIdOf(tag.name, teamId, userId);
    if (tool_id === null) return [];
    const budget = tag.litellm_budget_table;
    return [
      {
        tool_id,
        spend: tag.spend ?? 0,
        max_budget: budget?.max_budget ?? null,
        budget_duration: budget?.budget_duration ?? null,
        budget_reset_at: budget?.budget_reset_at ?? null,
        tag_exists: tag.models != null,
      },
    ];
  });

export const tagWriteFor = (
  existing: ToolBudget | undefined,
  teamId: string,
  userId: string | undefined,
  change: ToolBudgetChange,
): TagWrite | null => {
  const name = aiToolBudgetTag(change.tool_id, teamId, userId);
  if (existing?.tag_exists) {
    return {
      path: "/tag/update",
      body: { name, max_budget: change.max_budget, budget_duration: change.budget_duration },
    };
  }
  if (change.max_budget === null) return null;
  const owner = userId === undefined ? `team ${teamId}` : `user ${userId} on team ${teamId}`;
  return {
    path: "/tag/new",
    body: {
      name,
      description: `AI tool budget for ${change.tool_id}, ${owner}`,
      max_budget: change.max_budget,
      ...(change.budget_duration ? { budget_duration: change.budget_duration } : {}),
    },
  };
};
