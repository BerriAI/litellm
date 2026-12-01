import { useMutation } from "@tanstack/react-query";
import { useState, type FormEvent } from "react";
import { useTranslation } from "react-i18next";
import { AIToolLogo } from "@/components/shared/AIToolLogo";
import { AI_TOOLS } from "@/components/shared/aiTools";
import { MoneyCell } from "@/components/shared/table_cells";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { $api, backgroundFetchClient } from "@/lib/http/api";
import type { components } from "@/lib/http/schema";
import { toast } from "@/lib/toast";

const path = "/team/{team_id}/member/{user_id}/ai_tool_budgets";
type Budget = components["schemas"]["AIToolBudget"];

function ToolBudgetRow({
  budget,
  label,
  saving,
  onSave,
}: {
  budget: Budget;
  label: string;
  saving: boolean;
  onSave: (limit: number | null) => void;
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
    <form
      onSubmit={submit}
      className="grid grid-cols-[minmax(0,1fr)_5.5rem_6.5rem_auto] items-center gap-2 border-b py-2"
    >
      <span className="flex min-w-0 items-center gap-2 text-sm">
        <AIToolLogo toolId={budget.tool_id} />
        <span className="truncate" title={label}>
          {label}
        </span>
      </span>
      <MoneyCell value={budget.spend} decimals={8} showZero />
      <Input
        aria-label={t("teams.aiToolBudgets.limitFor", { tool: label })}
        placeholder={t("teams.aiToolBudgets.unlimited")}
        type="number"
        min={0}
        step="any"
        value={value}
        onChange={(event) => setDraft(event.target.value)}
      />
      <Button
        size="sm"
        type="submit"
        variant="outline"
        disabled={saving || value === saved}
        aria-label={t("teams.aiToolBudgets.saveFor", { tool: label })}
      >
        {t("teams.aiToolBudgets.save")}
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
  const params = { path: { team_id: teamId, user_id: userId } };
  const budgets = $api.useQuery("get", path, { params });
  const update = useMutation({
    mutationFn: (body: components["schemas"]["AIToolBudgetUpdate"]) =>
      backgroundFetchClient.PUT(path, { params, body }),
    onSuccess: async () => {
      await budgets.refetch();
      toast.success(t("teams.aiToolBudgets.saved"));
    },
    onError: () => toast.error(t("teams.aiToolBudgets.saveError")),
  });
  const byId = new Map(budgets.data?.map((budget) => [budget.tool_id, budget]));
  const others = budgets.data?.filter((budget) => budget.tool_id.startsWith("user-agent:")) ?? [];

  const renderTool = (budget: Budget, label: string) => (
    <ToolBudgetRow
      key={budget.tool_id}
      budget={budget}
      label={label}
      saving={update.isPending}
      onSave={(max_budget) => update.mutate({ tool_id: budget.tool_id, max_budget })}
    />
  );

  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent className="max-h-[85vh] overflow-y-auto sm:max-w-lg">
        <DialogHeader>
          <DialogTitle>
            {t("teams.aiToolBudgets.title")} · {memberName}
          </DialogTitle>
          <DialogDescription>{t("teams.aiToolBudgets.description")}</DialogDescription>
        </DialogHeader>
        {budgets.isPending && <p role="status">{t("teams.aiToolBudgets.loading")}</p>}
        {budgets.isError && <p role="alert">{t("teams.aiToolBudgets.loadError")}</p>}
        {budgets.isSuccess && (
          <div>
            <div className="grid grid-cols-[minmax(0,1fr)_5.5rem_6.5rem_3.5rem] gap-2 text-xs text-muted-foreground">
              <span />
              <span>{t("teams.aiToolBudgets.spend")}</span>
              <span>{t("teams.aiToolBudgets.limit")}</span>
            </div>
            {AI_TOOLS.map(({ id, label }) =>
              renderTool(byId.get(id) ?? { tool_id: id, spend: 0, max_budget: null }, label),
            )}
            {others.length > 0 && (
              <>
                <h3 className="mt-4 text-sm font-medium">{t("teams.aiToolBudgets.other")}</h3>
                {others.map((budget) => renderTool(budget, budget.tool_id.slice("user-agent:".length)))}
              </>
            )}
          </div>
        )}
      </DialogContent>
    </Dialog>
  );
}
