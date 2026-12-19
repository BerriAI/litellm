import { useState } from "react";
import { useTranslation } from "react-i18next";
import { useTeams } from "@/app/(dashboard)/hooks/teams/useTeams";
import { Button } from "@/components/ui/button";
import { type ChangeDetail, type ManagedAgent, useManagedAgents } from "./changeRequests";
import { ProposalEditor, type ProposalProps } from "./ProposalEditor";

function useTarget(agents: ManagedAgent[], earlier?: ChangeDetail) {
  const [target, setTarget] = useState(earlier?.made_from != null ? earlier.resource_id : "");
  const found = agents.find((agent) => agent.agent_id === target);
  // A worker that has not loaded the agent yet leaves it out of the list, which must not cost the member their draft.
  const [known, setKnown] = useState(found);
  if (found && found !== known) setKnown(found);
  const selected = found ?? (known?.agent_id === target ? known : undefined);
  return { target, setTarget, selected, unlisted: Boolean(target && !found) };
}

export function ChangeProposal(props: ProposalProps & { userId: string }) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  const { userId, earlier } = props;
  const teams = useTeams();
  const list = useManagedAgents();
  const reload = () => void list.refetch();
  const agents = list.data ?? [];
  const { target, setTarget, selected, unlisted } = useTarget(agents, earlier);
  const [team, setTeam] = useState(earlier?.team_id ?? "");
  const available = teams.data?.filter(
    (row) => !row.blocked && row.members_with_roles?.some((m) => m.user_id === userId),
  );
  const missing = Boolean(target && !selected);
  const showRetry = !selected && (target || list.isError);
  if (teams.isError && !teams.data) {
    return (
      <div role="alert">
        {t("teamsFailed")}
        <Button variant="link" onClick={() => void teams.refetch()}>
          {t("retry")}
        </Button>
      </div>
    );
  }
  if (!available || !list.isFetched) return <p role="status">{t("loading")}</p>;
  if (!available.length) return <p role="alert">{t("noTeams")}</p>;
  return (
    <div className="grid min-w-0 grid-cols-1 gap-4">
      <label className="grid min-w-0 gap-1">
        {t("team")}
        <select
          className="h-9 w-full min-w-0 rounded-md border bg-background py-1 pr-8 pl-2 text-sm"
          value={team}
          onChange={(e) => setTeam(e.target.value)}
        >
          <option value="">{t("selectTeam")}</option>
          {available.map((row) => (
            <option key={row.team_id} value={row.team_id}>
              {row.team_alias || row.team_id}
            </option>
          ))}
        </select>
      </label>
      <label className="grid min-w-0 gap-1">
        {t("agent")}
        <select
          className="h-9 w-full min-w-0 rounded-md border bg-background py-1 pr-8 pl-2 text-sm"
          disabled={Boolean(earlier)}
          value={target}
          onChange={(e) => setTarget(e.target.value)}
        >
          <option value="">{t("create")}</option>
          {unlisted && <option value={target}>{target}</option>}
          {agents.map((agent) => (
            <option key={agent.agent_id} value={agent.agent_id}>
              {agent.agent_name} · {t("version", { version: agent.version })}
            </option>
          ))}
        </select>
      </label>
      {showRetry && (
        <div role="alert">
          {t("listFailed")}
          <Button variant="link" onClick={reload}>
            {t("retry")}
          </Button>
        </div>
      )}
      {!missing && (
        <ProposalEditor
          key={target}
          {...props}
          agent={selected}
          listFailed={list.isError || unlisted}
          onReload={reload}
          team={available.some((row) => row.team_id === team) ? team : ""}
        />
      )}
    </div>
  );
}
