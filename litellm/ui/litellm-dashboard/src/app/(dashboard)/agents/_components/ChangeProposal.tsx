import { useState } from "react";
import { useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import { useProposalTeams } from "./changeRequests";
import { ProposalEditor, type ProposalProps } from "./ProposalEditor";

export function ChangeProposal(props: ProposalProps & { userId: string }) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  const { userId } = props;
  const teams = useProposalTeams(userId);
  const [team, setTeam] = useState("");
  const available = teams.data?.filter(
    (row) => !row.blocked && row.members_with_roles?.some((m) => m.user_id === userId),
  );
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
  if (!available) return <p role="status">{t("loading")}</p>;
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
      <ProposalEditor {...props} team={available.some((row) => row.team_id === team) ? team : ""} />
    </div>
  );
}
