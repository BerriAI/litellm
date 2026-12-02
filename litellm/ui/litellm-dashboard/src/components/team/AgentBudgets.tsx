import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Bot } from "lucide-react";
import { useState, type KeyboardEvent } from "react";
import { useTranslation } from "react-i18next";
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
const isInvalidLimit = (amount: number | null) => amount !== null && (!Number.isFinite(amount) || amount < 0);

function emptyAgentBudget(agentId: string, agentName: string): AgentBudget {
  return {
    agent_id: agentId,
    agent_name: agentName,
    spend: 0,
    max_budget: null,
    default_member_max_budget: null,
    limit_source: null,
    budget_duration: null,
    budget_reset_at: null,
  };
}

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
  const { t } = useTranslation();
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
  const limitsValid = !isInvalidLimit(limit) && (!isTeam || !isInvalidLimit(defaultLimit));
  const canSave = changed && !saving && limitsValid;

  const submit = () => {
    if (!canSave) return;
    onSave(limit, defaultChanged ? defaultLimit : undefined, duration === savedDuration ? undefined : duration || null);
  };
  const submitOnEnter = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.key !== "Enter") return;
    event.preventDefault();
    submit();
  };

  const hasTeamDefault = !isTeam && budget.default_member_max_budget != null;
  const limitPlaceholder = hasTeamDefault ? t("teams.agentBudgets.teamDefault") : t("teams.agentBudgets.unlimited");

  return (
    <div className="mt-2 flex flex-wrap items-center gap-2 rounded-md bg-muted/50 p-2">
      <label className="flex items-center gap-2 text-sm">
        {t("teams.agentBudgets.limit")}
        <Input
          className="w-28"
          aria-label={t("teams.agentBudgets.limitFor", { agent: label })}
          placeholder={limitPlaceholder}
          type="text"
          inputMode="decimal"
          value={value}
          disabled={saving}
          onChange={(event) => setDraft(event.target.value)}
          onKeyDown={submitOnEnter}
        />
      </label>
      <label className="flex items-center gap-2 text-sm">
        {t("teams.agentBudgets.reset")}
        <select
          className="h-8 rounded border bg-background px-2"
          value={duration}
          disabled={saving}
          onChange={(event) => setDurationDraft(budgetDurations.find((option) => option === event.target.value) ?? "")}
        >
          <option value="">{t("teams.agentBudgets.lifetime")}</option>
          {budgetDurations.map((option) => (
            <option value={option} key={option}>
              {option}
            </option>
          ))}
        </select>
      </label>
      {isTeam && (
        <label className="flex items-center gap-2 text-sm">
          {t("teams.agentBudgets.defaultMemberLimit")}
          <Input
            className="w-28"
            aria-label={t("teams.agentBudgets.defaultMemberLimitFor", { agent: label })}
            placeholder={t("teams.agentBudgets.unlimited")}
            type="text"
            inputMode="decimal"
            value={defaultValue}
            disabled={saving}
            onChange={(event) => setDefaultDraft(event.target.value)}
            onKeyDown={submitOnEnter}
          />
        </label>
      )}
      <Button
        size="sm"
        type="button"
        disabled={!canSave}
        onClick={submit}
        aria-label={t("teams.agentBudgets.saveFor", { agent: label })}
      >
        {t("teams.agentBudgets.save")}
      </Button>
      <Button size="sm" type="button" variant="ghost" disabled={saving} onClick={onCancel}>
        {t("teams.agentBudgets.cancel")}
      </Button>
    </div>
  );
}

export function AgentBudgets({ teamId, userId }: { teamId: string; userId?: string }) {
  const { t } = useTranslation();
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
        toast.success(t("teams.agentBudgets.saved"));
      } else {
        toast.error(t("teams.agentBudgets.saveError"));
      }
    },
    onError: () => {
      toast.error(t("teams.agentBudgets.saveError"));
    },
  });

  const byAgentId = new Map<string, AgentBudget>();
  for (const row of budgets.data ?? []) {
    byAgentId.set(row.agent_id, row);
  }
  for (const agent of registeredAgents.data ?? []) {
    if (!byAgentId.has(agent.agent_id)) {
      byAgentId.set(agent.agent_id, emptyAgentBudget(agent.agent_id, agent.agent_name));
    }
  }
  const rows = Array.from(byAgentId.values()).sort((a, b) => b.spend - a.spend || a.agent_id.localeCompare(b.agent_id));

  if (rows.length === 0) return null;

  return (
    <div className="space-y-2 rounded-lg border p-3">
      <div className="flex items-center gap-2 text-sm font-medium">
        <Bot className="size-4 text-muted-foreground" />
        <span>{isTeam ? t("teams.agentBudgets.teamTitle") : t("teams.agentBudgets.memberTitle")}</span>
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
                  {budget.limit_source === "team_default" && (
                    <Badge variant="secondary">{t("teams.agentBudgets.teamDefault")}</Badge>
                  )}
                  {atLimit && <Badge variant="destructive">{t("teams.agentBudgets.atLimit")}</Badge>}
                </div>
                <div className="flex items-center gap-3 tabular-nums">
                  <span>
                    {money(budget.spend)} /{" "}
                    {budget.max_budget != null ? money(budget.max_budget) : t("teams.agentBudgets.unlimited")}
                    {budget.budget_duration ? ` (${budget.budget_duration})` : ""}
                  </span>
                  {isTeam && budget.default_member_max_budget != null && (
                    <span className="text-xs text-muted-foreground">
                      {t("teams.agentBudgets.memberDefaultSummary", {
                        limit: money(budget.default_member_max_budget),
                      })}
                    </span>
                  )}
                  <Button
                    size="sm"
                    variant="outline"
                    type="button"
                    onClick={() => setEditing(isEditing ? undefined : budget.agent_id)}
                  >
                    {isEditing ? t("teams.agentBudgets.close") : t("teams.agentBudgets.edit")}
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
