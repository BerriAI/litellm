import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowUpRight, ChevronDown } from "lucide-react";
import createQueryClient from "openapi-react-query";
import { useState, type FormEvent } from "react";
import { useTranslation } from "react-i18next";
import { parseUsageClient } from "@/app/(dashboard)/usage/_components/components/overview/agentCatalog";
import { usageHrefForTeam, usageHrefForTeamMemberClient } from "@/app/(dashboard)/usage/_components/usageUrlState";
import { AIToolLogo } from "@/components/shared/AIToolLogo";
import { AI_TOOLS } from "@/components/shared/aiTools";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { backgroundFetchClient } from "@/lib/http/api";
import type { components } from "@/lib/http/schema";
import { toast } from "@/lib/toast";

const path = "/team/{team_id}/member/{user_id}/ai_tool_budgets";
const api = createQueryClient(backgroundFetchClient);
type Budget = components["schemas"]["AIToolBudget"];
const knownTools = new Map<string, string>(AI_TOOLS.map(({ id, label }) => [id, label]));

const budgetParams = (teamId: string, userId: string) => ({ path: { team_id: teamId, user_id: userId } });
const budgetQuery = (teamId: string, userId: string) =>
  api.queryOptions("get", path, { params: budgetParams(teamId, userId) }, { staleTime: 30_000 });

const usdOptions = {
  style: "currency",
  currency: "USD",
  minimumFractionDigits: 2,
  maximumFractionDigits: 8,
} as const;
const usd = new Intl.NumberFormat("en-US", usdOptions);
const money = (value: number) => (value > 0 && value < 0.00000001 ? "<$0.00000001" : usd.format(value));

const limitState = ({ spend, max_budget }: Budget) => {
  if (max_budget == null) return null;
  if (spend >= max_budget) return "atLimit";
  return spend / max_budget >= 0.8 - Number.EPSILON ? "nearLimit" : null;
};

const meterColor = { atLimit: "bg-destructive", nearLimit: "bg-amber-500" };

export function MemberAIToolBudgetAction({
  teamId,
  userId,
  onOpen,
}: {
  teamId: string;
  userId: string;
  onOpen: () => void;
}) {
  const { t } = useTranslation();
  const { data } = useQuery(budgetQuery(teamId, userId));
  const atLimit = data?.filter((budget) => limitState(budget) === "atLimit").length ?? 0;
  const nearLimit = data?.filter((budget) => limitState(budget) === "nearLimit").length ?? 0;
  return (
    <div className="flex flex-col items-start gap-1">
      <Button variant="outline" size="sm" onClick={onOpen}>
        {t("teams.aiToolBudgets.title")}
      </Button>
      {data && (
        <p className="text-xs text-muted-foreground tabular-nums">
          {t("teams.aiToolBudgets.totalSpend", {
            spend: money(data.reduce((total, budget) => total + budget.spend, 0)),
          })}
          {atLimit > 0 && (
            <span className="text-destructive"> · {t("teams.aiToolBudgets.atLimitCount", { count: atLimit })}</span>
          )}
          {nearLimit > 0 && (
            <span className="text-amber-700 dark:text-amber-400">
              {" "}
              · {t("teams.aiToolBudgets.nearLimitCount", { count: nearLimit })}
            </span>
          )}
        </p>
      )}
    </div>
  );
}

function ToolBudgetEditor({
  budget,
  label,
  saving,
  onSave,
  onCancel,
}: {
  budget: Budget;
  label: string;
  saving: boolean;
  onSave: (limit: number | null) => void;
  onCancel: () => void;
}) {
  const { t } = useTranslation();
  const saved = budget.max_budget == null ? "" : String(budget.max_budget);
  const [draft, setDraft] = useState<string>();
  const value = draft ?? saved;

  const submit = (event: FormEvent) => {
    event.preventDefault();
    onSave(value === "" ? null : Number(value));
  };

  return (
    <form onSubmit={submit} className="mt-3 flex flex-wrap items-center gap-2 rounded-md bg-muted/50 p-2">
      <label className="flex items-center gap-2 text-sm">
        {t("teams.aiToolBudgets.limit")}
        <Input
          className="w-28"
          aria-label={t("teams.aiToolBudgets.limitFor", { tool: label })}
          placeholder={t("teams.aiToolBudgets.unlimited")}
          type="number"
          min={0}
          step="any"
          value={value}
          disabled={saving}
          onChange={(event) => setDraft(event.target.value)}
        />
      </label>
      <Button
        size="sm"
        type="submit"
        disabled={saving || value === saved}
        aria-label={t("teams.aiToolBudgets.saveFor", { tool: label })}
      >
        {t("teams.aiToolBudgets.save")}
      </Button>
      <Button size="sm" type="button" variant="ghost" disabled={saving} onClick={onCancel}>
        {t("teams.aiToolBudgets.cancel")}
      </Button>
    </form>
  );
}

export function MemberAIToolBudgets({
  teamId,
  userId,
  memberName,
  onClose,
}: {
  teamId: string;
  userId: string;
  memberName: string;
  onClose: () => void;
}) {
  const { t } = useTranslation();
  const queryClient = useQueryClient();
  const [editing, setEditing] = useState<string>();
  const params = budgetParams(teamId, userId);
  const query = budgetQuery(teamId, userId);
  const budgets = useQuery(query);
  const update = useMutation({
    mutationFn: (body: components["schemas"]["AIToolBudgetUpdate"]) =>
      backgroundFetchClient.PUT(path, { params, body }),
    onSuccess: ({ data }) => {
      if (data) {
        queryClient.setQueryData(query.queryKey, data);
      }
      setEditing(undefined);
      toast.success(t("teams.aiToolBudgets.saved"));
    },
    onError: () => toast.error(t("teams.aiToolBudgets.saveError")),
  });
  const tracked = (budgets.data ?? []).filter((budget) => budget.spend > 0 || budget.max_budget != null);
  const trackedIds = new Set(tracked.map((budget) => budget.tool_id));
  const inactive = [
    ...AI_TOOLS.filter(({ id }) => !trackedIds.has(id)).map(({ id }) => ({ tool_id: id, spend: 0, max_budget: null })),
    ...(budgets.data ?? []).filter((budget) => !trackedIds.has(budget.tool_id) && !knownTools.has(budget.tool_id)),
  ];

  const renderTool = (budget: Budget) => {
    const { tool_id, spend, max_budget } = budget;
    const label = knownTools.get(tool_id) ?? tool_id.replace(/^user-agent:/, "");
    const isEditing = editing === tool_id;
    const state = limitState(budget);
    const client = spend > 0 ? parseUsageClient(tool_id) : null;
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
              {client ? (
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
            saving={update.isPending}
            onCancel={() => setEditing(undefined)}
            onSave={(max_budget) => update.mutate({ tool_id, max_budget })}
          />
        )}
      </li>
    );
  };
  const priority = (budget: Budget) => {
    const state = limitState(budget);
    if (state === "atLimit") return 0;
    if (state === "nearLimit") return 1;
    return budget.max_budget != null ? 2 : 3;
  };

  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent className="max-h-[85vh] overflow-y-auto sm:max-w-lg">
        <DialogHeader>
          <DialogTitle>{t("teams.aiToolBudgets.title")}</DialogTitle>
          <DialogDescription>
            <span className="block font-medium text-foreground">{memberName}</span>
            {t("teams.aiToolBudgets.description")}
          </DialogDescription>
        </DialogHeader>
        {budgets.isPending && <p role="status">{t("teams.aiToolBudgets.loading")}</p>}
        {budgets.isError && <p role="alert">{t("teams.aiToolBudgets.loadError")}</p>}
        {budgets.isSuccess && (
          <div>
            <ul>{tracked.sort((a, b) => priority(a) - priority(b) || b.spend - a.spend).map(renderTool)}</ul>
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
      </DialogContent>
    </Dialog>
  );
}
