import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Bot } from "lucide-react";
import { useState, type KeyboardEvent } from "react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { backgroundFetchClient } from "@/lib/http/api";
import type { components } from "@/lib/http/schema";
import { toast } from "@/lib/toast";
import { formatNumberWithCommas } from "@/utils/dataUtils";

const teamPath = "/team/{team_id}/agent_budgets";
const memberPath = "/team/{team_id}/member/{user_id}/agent_budgets";
type AgentBudget = components["schemas"]["AgentBudget"];
type AgentBudgetDuration = NonNullable<AgentBudget["budget_duration"]>;
const budgetDurations = ["1d", "7d", "30d"] as const satisfies readonly AgentBudgetDuration[];

const belowCent = "<$0.01";
const isSubcent = (value: number) => value > 0 && value < 0.01;
const money = (value: number) => (isSubcent(value) ? belowCent : `$${formatNumberWithCommas(value, 2)}`);
const inputAmount = (value: number | null | undefined) => {
  if (value == null) return "";
  return isSubcent(value) ? belowCent : formatNumberWithCommas(value, 2).replaceAll(",", "");
};
const parseAmount = (draft: string | undefined, saved: number | null) => {
  if (draft === undefined) return saved;
  const text = draft.trim();
  if (text === "") return null;
  return /^(?:\d+\.?\d*|\.\d+)$/.test(text) ? Number(text) : NaN;
};

function AgentBudgetEditor({
  budget,
  label,
  isTeam,
  saving,
  onSave,
  onCancel,
}: {
  budget: AgentBudget;
  label: string;
  isTeam: boolean;
  saving: boolean;
  onSave: (limit: number | null, memberDefault?: number | null, duration?: AgentBudgetDuration | null) => void;
  onCancel: () => void;
}) {
  const savedLimit = budget.limit_source === "team_default" ? null : budget.max_budget;
  const savedDefaultLimit = budget.default_member_max_budget ?? null;
  const savedDuration = budget.budget_duration ?? "";
  const [draft, setDraft] = useState<string>();
  const [defaultDraft, setDefaultDraft] = useState<string>();
  const [durationDraft, setDurationDraft] = useState<AgentBudgetDuration | "">();
  const value = draft ?? inputAmount(savedLimit);
  const defaultValue = defaultDraft ?? inputAmount(savedDefaultLimit);
  const duration = durationDraft ?? savedDuration;
  const limit = parseAmount(draft, savedLimit);
  const defaultLimit = parseAmount(defaultDraft, savedDefaultLimit);
  const defaultChanged = isTeam && defaultLimit !== savedDefaultLimit;
  const changed = limit !== savedLimit || defaultChanged || duration !== savedDuration;
  const invalidLimit = (amount: number | null) => amount !== null && (!Number.isFinite(amount) || amount < 0);
  const canSave = changed && !saving && !invalidLimit(limit) && (!isTeam || !invalidLimit(defaultLimit));

  const submit = () => {
    if (!canSave) return;
    onSave(limit, defaultChanged ? defaultLimit : undefined, duration === savedDuration ? undefined : duration || null);
  };
  const submitOnEnter = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.key !== "Enter") return;
    event.preventDefault();
    submit();
  };

  return (
    <div className="mt-2 flex flex-wrap items-center gap-2 rounded-md bg-muted/50 p-2">
      <label className="flex items-center gap-2 text-sm">
        Limit ($)
        <Input
          className="w-28"
          aria-label={`Limit for ${label}`}
          placeholder={!isTeam && budget.default_member_max_budget != null ? "Team default" : "Unlimited"}
          type="text"
          inputMode="decimal"
          value={value}
          disabled={saving}
          onChange={(event) => setDraft(event.target.value)}
          onKeyDown={submitOnEnter}
        />
      </label>
      <label className="flex items-center gap-2 text-sm">
        Reset
        <select
          className="h-8 rounded border bg-background px-2"
          value={duration}
          disabled={saving}
          onChange={(event) => setDurationDraft(budgetDurations.find((option) => option === event.target.value) ?? "")}
        >
          <option value="">Lifetime</option>
          {budgetDurations.map((option) => (
            <option value={option} key={option}>
              {option}
            </option>
          ))}
        </select>
      </label>
      {isTeam && (
        <label className="flex items-center gap-2 text-sm">
          Default member limit ($)
          <Input
            className="w-28"
            aria-label={`Default member limit for ${label}`}
            placeholder="Unlimited"
            type="text"
            inputMode="decimal"
            value={defaultValue}
            disabled={saving}
            onChange={(event) => setDefaultDraft(event.target.value)}
            onKeyDown={submitOnEnter}
          />
        </label>
      )}
      <Button size="sm" type="button" disabled={!canSave} onClick={submit} aria-label={`Save limit for ${label}`}>
        Save
      </Button>
      <Button size="sm" type="button" variant="ghost" disabled={saving} onClick={onCancel}>
        Cancel
      </Button>
    </div>
  );
}

export function AgentBudgets({ teamId, userId }: { teamId: string; userId?: string }) {
  const queryClient = useQueryClient();
  const [editing, setEditing] = useState<string>();
  const isTeam = userId === undefined;
  const queryKey = ["agent-budgets", teamId, userId] as const;

  const budgets = useQuery({
    queryKey,
    staleTime: 15_000,
    queryFn: async ({ signal }) => {
      const { data, error } = isTeam
        ? await backgroundFetchClient.GET(teamPath, { params: { path: { team_id: teamId } }, signal })
        : await backgroundFetchClient.GET(memberPath, {
            params: { path: { team_id: teamId, user_id: userId } },
            signal,
          });
      if (!data) throw error ?? new Error("Agent budgets unavailable");
      return data;
    },
  });

  const registeredAgents = useQuery({
    queryKey: ["registered-agents-for-budgets"] as const,
    staleTime: 30_000,
    queryFn: async ({ signal }) => {
      const { data } = await backgroundFetchClient.GET("/v1/agents", { signal });
      return data ?? [];
    },
  });

  const update = useMutation({
    mutationFn: (body: components["schemas"]["AgentBudgetUpdate"]) =>
      isTeam
        ? backgroundFetchClient.PUT(teamPath, { params: { path: { team_id: teamId } }, body })
        : backgroundFetchClient.PUT(memberPath, {
            params: { path: { team_id: teamId, user_id: userId } },
            body,
          }),
    onSuccess: ({ data }) => {
      if (data) {
        queryClient.setQueryData(queryKey, data);
        setEditing(undefined);
        toast.success("Agent budget updated");
      } else {
        toast.error("Failed to update agent budget");
      }
    },
    onError: () => {
      toast.error("Failed to update agent budget");
    },
  });

  const byAgentId = new Map<string, AgentBudget>();
  for (const row of budgets.data ?? []) {
    byAgentId.set(row.agent_id, row);
  }
  for (const agent of registeredAgents.data ?? []) {
    if (!byAgentId.has(agent.agent_id)) {
      byAgentId.set(agent.agent_id, {
        agent_id: agent.agent_id,
        agent_name: agent.agent_name,
        spend: 0,
        max_budget: null,
        default_member_max_budget: null,
        limit_source: null,
        budget_duration: null,
        budget_reset_at: null,
      });
    }
  }
  const rows = Array.from(byAgentId.values()).sort((a, b) => b.spend - a.spend || a.agent_id.localeCompare(b.agent_id));

  if (rows.length === 0) return null;

  return (
    <div className="space-y-2 rounded-lg border p-3">
      <div className="flex items-center gap-2 text-sm font-medium">
        <Bot className="size-4 text-muted-foreground" />
        <span>{isTeam ? "Per-Agent Limits" : "Per-Agent Member Limits"}</span>
      </div>
      <div className="divide-y">
        {rows.map((budget) => {
          const label = budget.agent_name || budget.agent_id;
          const isEditing = editing === budget.agent_id;
          const atLimit = budget.max_budget != null && budget.spend >= budget.max_budget;
          return (
            <div key={budget.agent_id} className="py-2">
              <div className="flex items-center justify-between gap-2 text-sm">
                <div className="flex items-center gap-2">
                  <span className="font-medium">{label}</span>
                  {budget.limit_source === "team_default" && <Badge variant="secondary">Team default</Badge>}
                  {atLimit && <Badge variant="destructive">At limit</Badge>}
                </div>
                <div className="flex items-center gap-3 tabular-nums">
                  <span>
                    {money(budget.spend)} / {budget.max_budget != null ? money(budget.max_budget) : "Unlimited"}
                    {budget.budget_duration ? ` (${budget.budget_duration})` : ""}
                  </span>
                  {isTeam && budget.default_member_max_budget != null && (
                    <span className="text-xs text-muted-foreground">
                      Member default: {money(budget.default_member_max_budget)}
                    </span>
                  )}
                  <Button
                    size="sm"
                    variant="outline"
                    type="button"
                    onClick={() => setEditing(isEditing ? undefined : budget.agent_id)}
                  >
                    {isEditing ? "Close" : "Edit"}
                  </Button>
                </div>
              </div>
              {isEditing && (
                <AgentBudgetEditor
                  budget={budget}
                  label={label}
                  isTeam={isTeam}
                  saving={update.isPending}
                  onCancel={() => setEditing(undefined)}
                  onSave={(maxBudget, defaultMemberMaxBudget, budgetDuration) => {
                    const body: components["schemas"]["AgentBudgetUpdate"] = {
                      agent_id: budget.agent_id,
                      max_budget: maxBudget,
                      ...(defaultMemberMaxBudget !== undefined
                        ? { default_member_max_budget: defaultMemberMaxBudget }
                        : {}),
                      ...(budgetDuration !== undefined ? { budget_duration: budgetDuration } : {}),
                    };
                    update.mutate(body);
                  }}
                />
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
