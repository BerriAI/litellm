import { type FormEvent } from "react";
import { useTranslation } from "react-i18next";

import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { $api } from "@/lib/http/api";
import { toast } from "@/lib/toast";

const TOOL_EXAMPLES = "claude-code, codex";
const UTC_DURATION_PATTERN = "(?:[1-9][0-9]{0,2}[dw]|(?:1|12)mo)";

export default function AIToolBudgets({ teamId }: { teamId: string }) {
  const { t } = useTranslation();
  const scopes = $api.useQuery("get", "/budget/scope/list", { params: { query: { team_id: teamId } } });
  const refresh = () => void scopes.refetch();
  const onError = (error: unknown) => toast.fromError(error);
  const create = $api.useMutation("post", "/budget/scope/new", { onSuccess: refresh, onError });
  const remove = $api.useMutation("post", "/budget/scope/delete", { onSuccess: refresh, onError });

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    const tools = String(form.get("tools") ?? "")
      .split(",")
      .map((tool) => tool.trim())
      .filter(Boolean);
    if (!tools.length) return;
    create.mutate({
      body: {
        match: { team_id: [teamId], ai_tool: tools },
        group_by: form.has("perMember") ? ["user_id"] : [],
        max_budget: Number(form.get("limit")),
        budget_duration: String(form.get("duration")),
      },
    });
  }

  return (
    <Card className="col-span-full">
      <CardHeader>
        <CardTitle>{t("teams.teamInfo.aiToolBudgets.title")}</CardTitle>
      </CardHeader>
      <CardContent className="space-y-4">
        <form className="flex flex-wrap items-end gap-3" onSubmit={submit}>
          <label className="text-sm">
            {t("teams.teamInfo.aiToolBudgets.tools")}
            <Input name="tools" required placeholder={TOOL_EXAMPLES} />
          </label>
          <label className="text-sm">
            {t("teams.teamInfo.aiToolBudgets.limit")}
            <Input name="limit" type="number" min="0.000001" step="any" required />
          </label>
          <label className="text-sm">
            {t("teams.teamInfo.aiToolBudgets.duration")}
            <Input name="duration" required defaultValue="1mo" pattern={UTC_DURATION_PATTERN} />
          </label>
          <label className="flex items-center gap-2 text-sm">
            <input name="perMember" type="checkbox" />
            {t("teams.teamInfo.aiToolBudgets.perMember")}
          </label>
          <Button type="submit" disabled={create.isPending}>
            {t("teams.teamInfo.aiToolBudgets.create")}
          </Button>
        </form>
        <Button variant="outline" size="sm" disabled={scopes.isFetching} onClick={refresh}>
          {t("teams.teamInfo.aiToolBudgets.refresh")}
        </Button>
        {scopes.isPending && <p role="status">{t("teams.teamInfo.aiToolBudgets.loading")}</p>}
        {scopes.isError && <p role="alert">{t("teams.teamInfo.aiToolBudgets.error")}</p>}
        {scopes.data?.length === 0 && <p>{t("teams.teamInfo.aiToolBudgets.empty")}</p>}
        {scopes.data && scopes.data.length > 0 && (
          <ul className="divide-y">
            {scopes.data.map((scope) => (
              <li key={scope.scope_id} className="flex items-start justify-between gap-3 py-2">
                <div>
                  <p className="font-medium">{scope.match.ai_tool.join(", ")}</p>
                  <p>
                    {t("teams.teamInfo.aiToolBudgets.spend", {
                      spend: scope.spend,
                      limit: scope.max_budget,
                      duration: scope.budget_duration,
                    })}
                  </p>
                  {scope.group_by.length > 0 && (
                    <>
                      <p>{t("teams.teamInfo.aiToolBudgets.perMember")}</p>
                      <ul>
                        {Object.entries(scope.by_user).map(([user, spend]) => (
                          <li key={user}>
                            {user}: ${spend}
                          </li>
                        ))}
                      </ul>
                    </>
                  )}
                </div>
                <Button
                  variant="destructive"
                  size="sm"
                  disabled={remove.isPending}
                  onClick={() => remove.mutate({ body: { scope_ids: [scope.scope_id] } })}
                >
                  {t("teams.teamInfo.aiToolBudgets.delete")}
                </Button>
              </li>
            ))}
          </ul>
        )}
      </CardContent>
    </Card>
  );
}
