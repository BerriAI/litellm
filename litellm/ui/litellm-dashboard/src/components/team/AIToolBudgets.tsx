import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowUpRight, ChevronDown, ChevronRight } from "lucide-react";
import { useState, type KeyboardEvent } from "react";
import { useTranslation } from "react-i18next";
import { parseUsageClient } from "@/app/(dashboard)/usage/_components/components/overview/agentCatalog";
import { usageHrefForTeam, usageHrefForTeamMemberClient } from "@/app/(dashboard)/usage/_components/usageUrlState";
import { AIToolLogo } from "@/components/shared/AIToolLogo";
import { AI_TOOLS } from "@/components/shared/aiTools";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { backgroundFetchClient } from "@/lib/http/api";
import type { components } from "@/lib/http/schema";
import { toast } from "@/lib/toast";
import { formatNumberWithCommas } from "@/utils/dataUtils";

const memberPath = "/team/{team_id}/member/{user_id}/ai_tool_budgets";
const teamPath = "/team/{team_id}/ai_tool_budgets";
type Budget = components["schemas"]["AIToolBudget"];
type BudgetDuration = NonNullable<Budget["budget_duration"]>;
const budgetDurations = ["1d", "7d", "30d"] as const satisfies readonly BudgetDuration[];
const knownTools = new Map<string, string>(AI_TOOLS.map(({ id, label }) => [id, label]));

const budgetParams = (teamId: string, userId: string) => ({ path: { team_id: teamId, user_id: userId } });
const teamParams = (teamId: string) => ({ path: { team_id: teamId } });
const budgetQuery = (teamId: string, userId?: string) => {
  return {
    queryKey: ["ai-tool-budgets", teamId, userId] as const,
    staleTime: 30_000,
    queryFn: async ({ signal }: { signal: AbortSignal }) => {
      const { data, error } =
        userId === undefined
          ? await backgroundFetchClient.GET(teamPath, { params: teamParams(teamId), signal })
          : await backgroundFetchClient.GET(memberPath, { params: budgetParams(teamId, userId), signal });
      if (!data) throw error ?? new Error("AI tool budgets unavailable");
      return data;
    },
  };
};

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
const toolLabel = (toolId: string) => knownTools.get(toolId) ?? toolId.replace(/^user-agent:/, "");

const limitState = ({ spend, max_budget }: Budget) => {
  if (max_budget == null) return null;
  if (spend >= max_budget) return "atLimit";
  return spend / max_budget >= 0.8 - Number.EPSILON ? "nearLimit" : null;
};

const meterColor = { atLimit: "bg-destructive", nearLimit: "bg-amber-500" };

const priority = (budget: Budget) => {
  const state = limitState(budget);
  if (state === "atLimit") return 0;
  if (state === "nearLimit") return 1;
  return budget.max_budget != null ? 2 : 3;
};

const compareBudgets = (a: Budget, b: Budget) => priority(a) - priority(b) || b.spend - a.spend;

export function AIToolBudgetCell({ teamId, userId, onOpen }: { teamId: string; userId: string; onOpen: () => void }) {
  const { t } = useTranslation();
  const { data } = useQuery(budgetQuery(teamId, userId));
  if (!data) return <span className="text-muted-foreground">–</span>;
  const tools = data.filter(({ spend, max_budget }) => spend > 0 || max_budget != null).sort(compareBudgets);
  return (
    <Button
      variant="ghost"
      size="sm"
      onClick={onOpen}
      aria-label={t("teams.aiToolBudgets.viewDetails")}
      className="h-auto gap-2 px-2 py-1 text-xs tabular-nums"
    >
      {tools.length === 0 && <span className="text-muted-foreground">–</span>}
      {tools.slice(0, 2).map((budget) => {
        const label = toolLabel(budget.tool_id);
        const state = limitState(budget);
        const status = state ? ` · ${t(`teams.aiToolBudgets.${state}`)}` : "";
        const spend = money(budget.spend);
        return (
          <span key={budget.tool_id} className="inline-flex items-center gap-1" title={`${label}: ${spend}${status}`}>
            <span className="sr-only">
              {label}
              {status}:{" "}
            </span>
            <AIToolLogo toolId={budget.tool_id} />
            {!knownTools.has(budget.tool_id) && <span className="max-w-16 truncate">{label}</span>}
            {spend}
            {state && <span aria-hidden className={`size-1.5 rounded-full ${meterColor[state]}`} />}
          </span>
        );
      })}
      {tools.length > 2 && <span className="text-muted-foreground">+{tools.length - 2}</span>}
      {tools.length > 0 && <ChevronRight aria-hidden className="size-3 text-muted-foreground" />}
    </Button>
  );
}

function ToolBudgetEditor({
  budget,
  label,
  isTeam,
  saving,
  onSave,
  onCancel,
}: {
  budget: Budget;
  label: string;
  isTeam: boolean;
  saving: boolean;
  onSave: (limit: number | null, memberDefault?: number | null, duration?: BudgetDuration | null) => void;
  onCancel: () => void;
}) {
  const { t } = useTranslation();
  const savedLimit = budget.limit_source === "team_default" ? null : budget.max_budget;
  const saved = inputAmount(savedLimit);
  const [draft, setDraft] = useState<string>();
  const [defaultDraft, setDefaultDraft] = useState<string>();
  const [durationDraft, setDurationDraft] = useState<BudgetDuration | "">();
  const value = draft ?? saved;
  const savedDefaultLimit = budget.default_member_max_budget ?? null;
  const savedDefault = inputAmount(savedDefaultLimit);
  const defaultValue = defaultDraft ?? savedDefault;
  const savedDuration = budget.budget_duration ?? "";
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
    <div className="mt-3 flex flex-wrap items-center gap-2 rounded-md bg-muted/50 p-2">
      <label className="flex items-center gap-2 text-sm">
        {t("teams.aiToolBudgets.limit")}
        <Input
          className="w-28"
          aria-label={t("teams.aiToolBudgets.limitFor", { tool: label })}
          placeholder={t(
            !isTeam && budget.default_member_max_budget != null
              ? "teams.aiToolBudgets.teamDefault"
              : "teams.aiToolBudgets.unlimited",
          )}
          type="text"
          inputMode="decimal"
          value={value}
          disabled={saving}
          onChange={(event) => setDraft(event.target.value)}
          onKeyDown={submitOnEnter}
        />
      </label>
      <label className="flex items-center gap-2 text-sm">
        {t("teams.aiToolBudgets.resetPeriod")}
        <select
          className="h-8 rounded border bg-background px-2"
          value={duration}
          disabled={saving}
          onChange={(event) => setDurationDraft(budgetDurations.find((option) => option === event.target.value) ?? "")}
        >
          <option value="">{t("teams.aiToolBudgets.lifetime")}</option>
          {budgetDurations.map((option) => (
            <option value={option} key={option}>
              {t(`teams.aiToolBudgets.period${option}`)}
            </option>
          ))}
        </select>
      </label>
      {isTeam && (
        <label className="flex items-center gap-2 text-sm">
          {t("teams.aiToolBudgets.memberDefaultLimit")}
          <Input
            className="w-28"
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
        aria-label={t("teams.aiToolBudgets.saveFor", { tool: label })}
      >
        {t("teams.aiToolBudgets.save")}
      </Button>
      <Button size="sm" type="button" variant="ghost" disabled={saving} onClick={onCancel}>
        {t("teams.aiToolBudgets.cancel")}
      </Button>
    </div>
  );
}

export function AIToolBudgets({ teamId, userId }: { teamId: string; userId?: string }) {
  const { i18n, t } = useTranslation();
  const queryClient = useQueryClient();
  const [editing, setEditing] = useState<string>();
  const query = budgetQuery(teamId, userId);
  const budgets = useQuery(query);
  const update = useMutation({
    mutationFn: (body: components["schemas"]["AIToolBudgetUpdate"]) =>
      userId === undefined
        ? backgroundFetchClient.PUT(teamPath, { params: teamParams(teamId), body })
        : backgroundFetchClient.PUT(memberPath, { params: budgetParams(teamId, userId), body }),
    onSuccess: ({ data }) => {
      if (data) {
        queryClient.setQueryData(query.queryKey, data);
      }
      if (userId === undefined) {
        void queryClient.invalidateQueries({
          queryKey: ["ai-tool-budgets", teamId],
        });
      }
      setEditing(undefined);
      toast.success(t("teams.aiToolBudgets.saved"));
    },
    onError: () => toast.error(t("teams.aiToolBudgets.saveError")),
  });
  const tracked = (budgets.data ?? []).filter(
    (budget) =>
      budget.spend > 0 ||
      budget.max_budget != null ||
      budget.default_member_max_budget != null ||
      budget.budget_duration != null,
  );
  const trackedIds = new Set(tracked.map((budget) => budget.tool_id));
  const inactive = [
    ...AI_TOOLS.filter(({ id }) => !trackedIds.has(id)).map(({ id }) => ({ tool_id: id, spend: 0, max_budget: null })),
    ...(budgets.data ?? []).filter((budget) => !trackedIds.has(budget.tool_id) && !knownTools.has(budget.tool_id)),
  ];

  const renderTool = (budget: Budget) => {
    const { tool_id, spend, max_budget } = budget;
    const label = toolLabel(tool_id);
    const isEditing = editing === tool_id;
    const state = limitState(budget);
    const client = userId !== undefined && spend > 0 ? parseUsageClient(tool_id) : null;
    const balance =
      max_budget == null
        ? t("teams.aiToolBudgets.withoutLimit", { spend: money(spend) })
        : t("teams.aiToolBudgets.balance", { spend: money(spend), limit: money(max_budget) });
    const progress = max_budget == null ? null : Math.min(100, max_budget ? (spend / max_budget) * 100 : 100);
    return (
      <li key={tool_id} className="border-b py-2.5 last:border-0">
        <div className="flex items-center justify-between gap-3">
          <div className="min-w-0">
            <div className="flex items-center gap-2 text-sm font-medium">
              <AIToolLogo toolId={tool_id} />
              {client && userId !== undefined ? (
                <a
                  className="flex min-w-0 items-center gap-1 hover:underline"
                  href={usageHrefForTeamMemberClient(teamId, userId, client)}
                  aria-label={t("teams.aiToolBudgets.clientUsage", { tool: label })}
                >
                  <span className="truncate" title={label}>
                    {label}
                  </span>
                  <ArrowUpRight aria-hidden className="size-3 shrink-0" />
                </a>
              ) : (
                <span className="truncate" title={label}>
                  {label}
                </span>
              )}
              {state && (
                <Badge
                  variant={state === "atLimit" ? "destructive" : "outline"}
                  className={state === "nearLimit" ? "text-amber-700 dark:text-amber-400" : undefined}
                >
                  {t(`teams.aiToolBudgets.${state}`)}
                </Badge>
              )}
            </div>
            {trackedIds.has(tool_id) && <p className="mt-1 text-sm text-muted-foreground tabular-nums">{balance}</p>}
            {budget.budget_reset_at && (
              <p className="text-xs text-muted-foreground">
                {t("teams.aiToolBudgets.resetsAt", {
                  date: new Date(budget.budget_reset_at).toLocaleString(i18n.language, {
                    dateStyle: "medium",
                    timeStyle: "short",
                  }),
                })}
              </p>
            )}
            {budget.limit_source && (
              <p className="text-xs text-muted-foreground">
                {t(
                  budget.limit_source === "team_default"
                    ? "teams.aiToolBudgets.teamDefault"
                    : "teams.aiToolBudgets.override",
                )}
              </p>
            )}
            {userId === undefined && budget.default_member_max_budget != null && (
              <p className="text-xs text-muted-foreground">
                {t("teams.aiToolBudgets.memberDefaultSummary", { limit: money(budget.default_member_max_budget) })}
              </p>
            )}
          </div>
          <Button
            size="sm"
            type="button"
            variant="ghost"
            disabled={update.isPending}
            aria-expanded={isEditing}
            aria-label={t(max_budget == null ? "teams.aiToolBudgets.setFor" : "teams.aiToolBudgets.editFor", {
              tool: label,
            })}
            onClick={() => setEditing(isEditing ? undefined : tool_id)}
          >
            {t(max_budget == null ? "teams.aiToolBudgets.set" : "teams.aiToolBudgets.edit")}
          </Button>
        </div>
        {progress != null && (
          <div
            role="meter"
            aria-label={label}
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={progress}
            aria-valuetext={balance}
            className="mt-2 h-1.5 overflow-hidden rounded-full bg-muted"
          >
            <div
              className={`h-full rounded-full ${state ? meterColor[state] : "bg-primary"}`}
              style={{ width: `${progress}%` }}
            />
          </div>
        )}
        {isEditing && (
          <ToolBudgetEditor
            budget={budget}
            label={label}
            isTeam={userId === undefined}
            saving={update.isPending}
            onCancel={() => setEditing(undefined)}
            onSave={(max_budget, default_member_max_budget, budget_duration) =>
              update.mutate({ tool_id, max_budget, default_member_max_budget, budget_duration })
            }
          />
        )}
      </li>
    );
  };
  return (
    <section aria-label={t("teams.aiToolBudgets.title")} className="space-y-2 border-t pt-3">
      <h3 className="text-sm font-medium">{t("teams.aiToolBudgets.title")}</h3>
      <p className="text-xs text-muted-foreground">
        {t(userId === undefined ? "teams.aiToolBudgets.teamDescription" : "teams.aiToolBudgets.description")}
      </p>
      {budgets.isPending && <p role="status">{t("teams.aiToolBudgets.loading")}</p>}
      {budgets.isError && <p role="alert">{t("teams.aiToolBudgets.loadError")}</p>}
      {budgets.isSuccess && (
        <div>
          <ul>{tracked.sort(compareBudgets).map(renderTool)}</ul>
          {inactive.length > 0 && (
            <details className="group mt-2 rounded-md border px-3">
              <summary className="flex cursor-pointer items-center justify-between py-2.5 text-sm font-medium">
                {t("teams.aiToolBudgets.moreTools")}
                <ChevronDown aria-hidden className="size-4 group-open:rotate-180" />
              </summary>
              <ul>{inactive.map(renderTool)}</ul>
            </details>
          )}
          <a
            className="mt-4 inline-flex items-center gap-1 text-sm font-medium underline-offset-4 hover:underline"
            href={usageHrefForTeam(teamId)}
          >
            {t("teams.aiToolBudgets.teamUsage")} <ArrowUpRight aria-hidden className="size-3.5" />
          </a>
        </div>
      )}
    </section>
  );
}
