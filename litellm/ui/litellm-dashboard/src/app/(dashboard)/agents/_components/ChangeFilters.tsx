import { useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { type ChangeSummary, useManagedAgents } from "./changeRequests";

export const states = ["proposed", "rejected", "withdrawn", "deployed"] as const;

type Props = {
  history: boolean;
  historyAgent: string | null;
  admin: boolean;
  status?: ChangeSummary["status"];
  onChange: (filter: { historyAgent: string } | { changeStatus: ChangeSummary["status"] | null }) => void;
  onRefresh: () => void;
};

export function ChangeFilters({ history, historyAgent, admin, status, onChange, onRefresh }: Props) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  return (
    <div className="flex flex-wrap items-end justify-between gap-2">
      {history ? (
        <HistoryAgent selected={historyAgent} onSelect={(agent) => onChange({ historyAgent: agent })} />
      ) : (
        <label className="grid gap-1">
          {t("status")}
          <select
            className="h-9 rounded-md border bg-background py-1 pr-8 pl-2 text-sm"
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

function HistoryAgent({ selected, onSelect }: { selected: string | null; onSelect: (agent: string) => void }) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  const agents = useManagedAgents();
  function submit(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const value = new FormData(e.currentTarget).get("agent");
    if (typeof value === "string" && value.trim()) onSelect(value.trim());
  }
  return (
    <form className="grid min-w-0 flex-1 gap-1" onSubmit={submit}>
      <label htmlFor="history-agent">{t("agentId")}</label>
      <div className="flex gap-2">
        <Input name="agent" id="history-agent" required list="history-agents" defaultValue={selected ?? ""} />
        <datalist id="history-agents">
          {agents.data?.map((agent) => (
            <option key={agent.agent_id} value={agent.agent_id}>
              {agent.agent_name}
            </option>
          ))}
        </datalist>
        <Button type="submit">{t("view")}</Button>
      </div>
    </form>
  );
}
