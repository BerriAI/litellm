import { useTranslation } from "react-i18next";
import type { Agent } from "@/components/agents/types";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import type { ChangeSummary } from "./changeRequests";

export const states = ["proposed", "rejected", "withdrawn", "deployed"] as const;

type Props = {
  agents: Agent[];
  history: boolean;
  historyAgent: string | null;
  admin: boolean;
  status?: ChangeSummary["status"];
  onChange: (filter: { historyAgent: string } | { changeStatus: ChangeSummary["status"] | null }) => void;
  onRefresh: () => void;
};

export function ChangeFilters({ agents, history, historyAgent, admin, status, onChange, onRefresh }: Props) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  function openHistory(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const value = new FormData(e.currentTarget).get("agent");
    if (typeof value === "string" && value.trim()) onChange({ historyAgent: value.trim() });
  }
  return (
    <div className="flex flex-wrap items-end justify-between gap-2">
      {history ? (
        <form className="grid min-w-0 flex-1 gap-1" onSubmit={openHistory}>
          <label htmlFor="history-agent">{t("agentId")}</label>
          <div className="flex gap-2">
            <Input name="agent" id="history-agent" required list="history-agents" defaultValue={historyAgent ?? ""} />
            <datalist id="history-agents">
              {agents.map((a) => (
                <option key={a.agent_id} value={a.agent_id}>
                  {a.agent_name}
                </option>
              ))}
            </datalist>
            <Button type="submit">{t("view")}</Button>
          </div>
        </form>
      ) : (
        <label className="grid gap-1">
          {t("status")}
          <select
            className="h-9 rounded-md border bg-background px-2"
            value={status ?? ""}
            onChange={(e) => onChange({ changeStatus: states.find((item) => item === e.target.value) ?? null })}
          >
            {!admin && <option value="">{t("all")}</option>}
            {states.map((item) => (
              <option key={item} value={item}>
                {t(`state.${item}`)}
              </option>
            ))}
          </select>
        </label>
      )}
      <Button variant="outline" onClick={onRefresh}>
        {t("reload")}
      </Button>
    </div>
  );
}
