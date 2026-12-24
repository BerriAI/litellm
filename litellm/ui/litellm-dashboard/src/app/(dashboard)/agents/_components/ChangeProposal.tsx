import { useState } from "react";
import { useTranslation } from "react-i18next";
import type { Team } from "@/components/key_team_helpers/key_list";
import { ChangeError } from "./ChangeFeedback";
import { type ChangeDetail, loadFailure, useChangeAction, useEditableAgents, useProposalTeams } from "./changeRequests";
import { ProposalEditor } from "./ProposalEditor";

const SELECT = "h-9 w-full min-w-0 rounded-md border bg-background px-2 text-sm";

type ProposalProps = { userId: string; earlier?: ChangeDetail; onSent: (id: string) => void };

export function ChangeProposal({ userId, earlier, onSent }: ProposalProps) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  const teams = useProposalTeams(userId);
  const mine = teams.data?.filter(
    (team) => !team.blocked && team.members_with_roles?.some((member) => member.user_id === userId),
  );
  if (teams.isError) {
    const retry = { label: "retry", run: () => void teams.refetch() } as const;
    return <ChangeError failure={loadFailure(teams.error)} action={retry} />;
  }
  if (!mine) return <p role="status">{t("loading")}</p>;
  if (!mine.length) return <p role="alert">{t("noTeams")}</p>;
  return <TargetPicker teams={mine} earlier={earlier} onSent={onSent} />;
}

type TargetPickerProps = Omit<ProposalProps, "userId"> & { teams: Team[] };

function TargetPicker({ teams, earlier, onSent }: TargetPickerProps) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  const [picked, setPicked] = useState(earlier?.team_id ?? "");
  const [target, setTarget] = useState(earlier && earlier.made_from !== null ? earlier.resource_id : "");
  const onlyTeam = teams.length === 1 ? teams[0].team_id : "";
  const team = teams.find((row) => row.team_id === picked)?.team_id ?? onlyTeam;
  const agents = useEditableAgents(team);
  const action = useChangeAction();
  const agent = agents.data?.find((row) => row.agent_id === target);
  const missing = Boolean(target) && !agent;
  const retry = { label: "retry", run: () => void agents.refetch() } as const;
  function pick(choose: (id: string) => void, id: string) {
    // A refusal is about the team and agent it was sent for. A proposal that may have been saved still blocks.
    if (!action.failure?.reloadFirst) action.dismiss();
    choose(id);
  }
  return (
    <div className="grid min-w-0 gap-3">
      <label className="grid min-w-0 gap-1">
        {t("teamLabel")}
        <select
          className={SELECT}
          value={team}
          disabled={action.locked}
          onChange={(e) => pick(setPicked, e.target.value)}
        >
          <option value="">{t("selectTeam")}</option>
          {teams.map((row) => (
            <option key={row.team_id} value={row.team_id}>
              {row.team_alias || row.team_id}
            </option>
          ))}
        </select>
      </label>
      <label className="grid min-w-0 gap-1">
        {t("agent")}
        <select
          className={SELECT}
          value={target}
          disabled={!team || Boolean(earlier) || action.locked}
          onChange={(e) => pick(setTarget, e.target.value)}
        >
          <option value="">{t("create")}</option>
          {missing && <option value={target}>{target}</option>}
          {agents.data?.map((row) => (
            <option key={row.agent_id} value={row.agent_id}>
              {row.agent_name}
            </option>
          ))}
        </select>
      </label>
      {agents.isError && <ChangeError failure={loadFailure(agents.error)} action={retry} />}
      {missing && !agents.isError && <p role="alert">{agents.isFetching || !team ? t("loading") : t("cannotEdit")}</p>}
      {!missing && (
        <ProposalEditor key={target} team={team} agent={agent} earlier={earlier} action={action} onSent={onSent} />
      )}
    </div>
  );
}
