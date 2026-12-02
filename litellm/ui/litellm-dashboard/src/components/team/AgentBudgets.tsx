import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Bot, Plus, Search } from "lucide-react";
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
const userPath = "/user/{user_id}/agent_budgets";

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

function emptyAgentBudget(agentId: string, agentName?: string | null): AgentBudget {
  return {
    agent_id: agentId,
    agent_name: agentName ?? null,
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

function AgentPicker({
  existingIds,
  onSelect,
  onClose,
}: {
  existingIds: Set<string>;
  onSelect: (agentId: string, agentName?: string | null) => void;
  onClose: () => void;
}) {
  const { t } = useTranslation();
  const [search, setSearch] = useState("");
  const trimmed = search.trim();

  const results = useQuery({
    queryKey: ["agent-catalog-search", trimmed] as const,
    staleTime: 10_000,
    queryFn: async ({ signal }) => {
      const { data } = await backgroundFetchClient.GET("/v1/agents/search", {
        params: { query: { search: trimmed || undefined, include_discovered: true, limit: 25 } },
        signal,
      });
      return data ?? [];
    },
  });

  const candidates = (results.data ?? []).filter((item) => !existingIds.has(item.agent_id));
  const exactMatch = (results.data ?? []).some((item) => item.agent_id === trimmed || item.agent_name === trimmed);

  return (
    <div className="space-y-2 rounded-md border bg-background p-3">
      <div className="flex items-center gap-2">
        <Search className="size-4 text-muted-foreground" />
        <Input
          autoFocus
          value={search}
          onChange={(event) => setSearch(event.target.value)}
          placeholder={t("teams.agentBudgets.searchPlaceholder")}
          className="h-8"
        />
        <Button size="sm" variant="ghost" type="button" onClick={onClose}>
          {t("teams.agentBudgets.close")}
        </Button>
      </div>
      <div className="max-h-48 divide-y overflow-y-auto">
        {candidates.map((item) => (
          <button
            key={item.agent_id}
            type="button"
            onClick={() => onSelect(item.agent_id, item.agent_name)}
            className="flex w-full items-center justify-between gap-2 px-2 py-1.5 text-left text-sm hover:bg-muted"
          >
            <div className="flex items-center gap-2">
              <span className="font-medium">{item.agent_name || item.agent_id}</span>
              <Badge variant={item.registered ? "secondary" : "outline"}>
                {item.registered ? t("teams.agentBudgets.registered") : t("teams.agentBudgets.unregistered")}
              </Badge>
            </div>
            <span className="text-xs text-muted-foreground tabular-nums">{money(item.spend)}</span>
          </button>
        ))}
        {trimmed !== "" && !exactMatch && !existingIds.has(trimmed) && (
          <button
            type="button"
            onClick={() => onSelect(trimmed, null)}
            className="flex w-full items-center gap-2 px-2 py-1.5 text-left text-sm text-primary hover:bg-muted"
          >
            <Plus className="size-3.5" />
            <span>{t("teams.agentBudgets.addCustom", { agent: trimmed })}</span>
          </button>
        )}
      </div>
    </div>
  );
}

export function AgentBudgets({ teamId, userId }: { teamId?: string; userId?: string }) {
  const { t } = useTranslation();
  const queryClient = useQueryClient();
  const [editing, setEditing] = useState<string>();
  const [pickerOpen, setPickerOpen] = useState(false);
  const [draftAgent, setDraftAgent] = useState<{ id: string; name?: string | null } | null>(null);

  const isTeam = teamId !== undefined && userId === undefined;
  const isUserOnly = teamId === undefined && userId !== undefined;
  const queryKey = ["agent-budgets", teamId ?? null, userId ?? null] as const;

  const budgets = useQuery({
    queryKey,
    staleTime: 15_000,
    enabled: Boolean(teamId || userId),
    queryFn: async ({ signal }) => {
      if (isTeam && teamId) {
        const { data, error } = await backgroundFetchClient.GET(teamPath, {
          params: { path: { team_id: teamId } },
          signal,
        });
        if (!data) throw error ?? new Error("Agent budgets unavailable");
        return data;
      }
      if (isUserOnly && userId) {
        const { data, error } = await backgroundFetchClient.GET(userPath, {
          params: { path: { user_id: userId } },
          signal,
        });
        if (!data) throw error ?? new Error("Agent budgets unavailable");
        return data;
      }
      if (teamId && userId) {
        const { data, error } = await backgroundFetchClient.GET(memberPath, {
          params: { path: { team_id: teamId, user_id: userId } },
          signal,
        });
        if (!data) throw error ?? new Error("Agent budgets unavailable");
        return data;
      }
      return [];
    },
  });

  const update = useMutation({
    mutationFn: (body: components["schemas"]["AgentBudgetUpdate"]) => {
      if (isTeam && teamId) {
        return backgroundFetchClient.PUT(teamPath, { params: { path: { team_id: teamId } }, body });
      }
      if (isUserOnly && userId) {
        return backgroundFetchClient.PUT(userPath, { params: { path: { user_id: userId } }, body });
      }
      return backgroundFetchClient.PUT(memberPath, {
        params: { path: { team_id: teamId ?? "", user_id: userId ?? "" } },
        body,
      });
    },
    onSuccess: ({ data }) => {
      if (data) {
        queryClient.setQueryData(queryKey, data);
        setEditing(undefined);
        setDraftAgent(null);
        toast.success(t("teams.agentBudgets.saved"));
      } else {
        toast.error(t("teams.agentBudgets.saveError"));
      }
    },
    onError: () => {
      toast.error(t("teams.agentBudgets.saveError"));
    },
  });

  const baseRows = budgets.data ?? [];
  const existingIds = new Set(baseRows.map((row) => row.agent_id));
  const rows =
    draftAgent && !existingIds.has(draftAgent.id)
      ? [emptyAgentBudget(draftAgent.id, draftAgent.name), ...baseRows]
      : baseRows;

  const getTitle = () => {
    if (isTeam) return t("teams.agentBudgets.teamTitle");
    if (isUserOnly) return t("teams.agentBudgets.userTitle");
    return t("teams.agentBudgets.memberTitle");
  };
  const title = getTitle();

  const handleSelectAgent = (agentId: string, agentName?: string | null) => {
    setDraftAgent({ id: agentId, name: agentName });
    setEditing(agentId);
    setPickerOpen(false);
  };

  return (
    <div className="space-y-3 rounded-lg border p-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="space-y-0.5">
          <div className="flex items-center gap-2 text-sm font-medium">
            <Bot className="size-4 text-muted-foreground" />
            <span>{title}</span>
          </div>
          <p className="text-xs text-muted-foreground">{t("teams.agentBudgets.description")}</p>
        </div>
        <Button size="sm" variant="outline" type="button" onClick={() => setPickerOpen((open) => !open)}>
          <Plus className="size-3.5" />
          {t("teams.agentBudgets.addLimit")}
        </Button>
      </div>

      {pickerOpen && (
        <AgentPicker
          existingIds={existingIds}
          onClose={() => setPickerOpen(false)}
          onSelect={handleSelectAgent}
        />
      )}

      {rows.length === 0 ? (
        <p className="text-sm text-muted-foreground">{t("teams.agentBudgets.empty")}</p>
      ) : (
        <div className="divide-y">
          {rows.map((budget) => {
            const label = budget.agent_name || budget.agent_id;
            const isEditing = editing === budget.agent_id;
            const atLimit = budget.max_budget != null && budget.spend >= budget.max_budget;
            return (
              <div key={budget.agent_id} className="py-2.5">
                <div className="flex flex-wrap items-center justify-between gap-2 text-sm">
                  <div className="flex items-center gap-2">
                    <span className="font-medium">{label}</span>
                    {!budget.agent_name && <Badge variant="outline">{t("teams.agentBudgets.unregistered")}</Badge>}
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
                    onCancel={() => {
                      setEditing(undefined);
                      if (draftAgent?.id === budget.agent_id) setDraftAgent(null);
                    }}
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
      )}
    </div>
  );
}
