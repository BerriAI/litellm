import { useId, useState } from "react";
import { useTranslation } from "react-i18next";
import type { Team } from "@/components/key_team_helpers/key_list";
import { Field, FieldLabel } from "@/components/ui/field";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { ChangeError, ChangeWarning, Loading } from "./ChangeFeedback";
import { type ChangeDetail, loadFailure, useChangeAction, useEditableAgents, useProposalTeams } from "./changeRequests";
import { ProposalEditor } from "./ProposalEditor";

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
  if (!mine) return <Loading />;
  if (!mine.length) return <ChangeWarning>{t("noTeams")}</ChangeWarning>;
  return <TargetPicker teams={mine} earlier={earlier} onSent={onSent} />;
}

function NoAgent({ waiting }: { waiting: boolean }) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  return waiting ? <Loading /> : <ChangeWarning>{t("cannotEdit")}</ChangeWarning>;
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
  const teamId = useId();
  const agentId = useId();
  const teamItems = [
    { value: "", label: t("selectTeam") },
    ...teams.map((row) => ({ value: row.team_id, label: row.team_alias || row.team_id })),
  ];
  const agentItems = [
    { value: "", label: t("create") },
    ...(missing ? [{ value: target, label: target }] : []),
    ...(agents.data ?? []).map((row) => ({ value: row.agent_id, label: row.agent_name })),
  ];
  function pick(choose: (id: string) => void, id: string) {
    // A refusal is about the team and agent it was sent for. A proposal that may have been saved still blocks.
    if (!action.failure?.reloadFirst) action.dismiss();
    choose(id);
  }
  return (
    <div className="grid min-w-0 gap-3">
      <Field className="min-w-0 gap-1">
        <FieldLabel htmlFor={teamId}>{t("teamLabel")}</FieldLabel>
        <Select
          items={teamItems}
          value={team}
          disabled={action.locked}
          onValueChange={(id) => pick(setPicked, id ?? "")}
        >
          <SelectTrigger id={teamId} size="sm" className="w-full min-w-0">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {teamItems.map((item) => (
              <SelectItem key={item.value} value={item.value}>
                {item.label}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </Field>
      <Field className="min-w-0 gap-1">
        <FieldLabel htmlFor={agentId}>{t("agent")}</FieldLabel>
        <Select
          items={agentItems}
          value={target}
          disabled={!team || Boolean(earlier) || action.locked}
          onValueChange={(id) => pick(setTarget, id ?? "")}
        >
          <SelectTrigger id={agentId} size="sm" className="w-full min-w-0">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {agentItems.map((item) => (
              <SelectItem key={item.value} value={item.value}>
                {item.label}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </Field>
      {agents.isError && <ChangeError failure={loadFailure(agents.error)} action={retry} />}
      {missing && !agents.isError && <NoAgent waiting={agents.isFetching || !team} />}
      {!missing && (
        <ProposalEditor key={target} team={team} agent={agent} earlier={earlier} action={action} onSent={onSent} />
      )}
    </div>
  );
}
