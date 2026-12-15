import React, { useMemo, useState } from "react";
import { useTranslation } from "react-i18next";

import { Agent } from "@/components/agents/types";
import type { Team } from "@/components/key_team_helpers/key_list";
import {
  ChangeRequest,
  ChangeRequestStatus,
  proposeAgentChangeCall,
  withdrawChangeRequestCall,
} from "@/components/networking";
import { StatusBadge, type StatusTone } from "@/components/shared/table_cells/status_badge";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
  AlertDialogTrigger,
} from "@/components/ui/alert-dialog";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { displayTimestamp } from "@/i18n/displayDate";
import { extractProxyErrorMessage } from "@/lib/http/client";
import { toast } from "@/lib/toast";

import { proposalAgentName, proposalKind } from "./agent_change_requests";

interface MyAgentProposalsProps {
  proposals: ChangeRequest[];
  agents: Agent[] | null;
  teams?: Team[];
  accessToken: string | null;
  onChanged: () => void;
  onProposeAgain?: (proposal: ChangeRequest) => void;
}

const STATUS_TONE: Record<ChangeRequestStatus, StatusTone> = {
  proposed: "info",
  deployed: "success",
  rejected: "error",
  withdrawn: "neutral",
};

const isStale = (proposal: ChangeRequest) => proposal.status === "proposed" && proposal.out_of_date;

// A second click can arrive before React renders the disabled button.
const useProposalAction = () => {
  const started = React.useRef(false);
  const [pending, setPending] = useState(false);

  const begin = () => {
    if (started.current) return false;
    started.current = true;
    setPending(true);
    return true;
  };

  const allowRetry = () => {
    started.current = false;
    setPending(false);
  };

  return { pending, begin, allowRetry };
};

interface WithdrawProposalProps {
  id: string;
  name: string;
  accessToken: string | null;
  onChanged: () => void;
}

const WithdrawProposal = ({ id, name, accessToken, onChanged }: WithdrawProposalProps) => {
  const { t } = useTranslation();
  const { pending, begin, allowRetry } = useProposalAction();

  const withdraw = async () => {
    if (!accessToken || !begin()) return;
    try {
      await withdrawChangeRequestCall(accessToken, id);
      // Withdrawal is final. Keep this button disabled until the refreshed row removes it.
      toast.success(t("agents.changeRequests.mine.withdrawn", { name }));
    } catch (error) {
      allowRetry();
      toast.error(t("agents.changeRequests.mine.withdrawFailed", { name }), {
        description: extractProxyErrorMessage(error),
      });
    } finally {
      onChanged();
    }
  };

  return (
    <Button
      variant="ghost"
      size="sm"
      disabled={pending || !accessToken}
      aria-label={t("agents.changeRequests.mine.withdrawLabel", { name })}
      onClick={withdraw}
    >
      {t("agents.changeRequests.mine.withdraw")}
    </Button>
  );
};

type RetryTarget = Pick<Agent, "agent_id" | "agent_name">;

const isRetryable = (proposal: ChangeRequest) =>
  isStale(proposal) || proposal.status === "withdrawn" || proposal.status === "rejected";

const retryTarget = (proposal: ChangeRequest, listed?: Agent): RetryTarget | undefined => {
  if (!isRetryable(proposal) || proposal.live_config === undefined) return listed;
  const name = proposal.live_config?.agent_name;
  return typeof name === "string" && name ? { agent_id: proposal.resource_id, agent_name: name } : undefined;
};

interface RetryDeletionProps {
  agent: RetryTarget;
  expectedVersion?: number;
  team: Team;
  accessToken: string;
  onChanged: () => void;
}

const RetryDeletion = ({ agent, expectedVersion, team, accessToken, onChanged }: RetryDeletionProps) => {
  const { t } = useTranslation();
  const { pending, begin, allowRetry } = useProposalAction();
  const name = agent.agent_name;

  const propose = async () => {
    if (!begin()) return;
    try {
      const deletion = {
        resourceId: agent.agent_id,
        teamId: team.team_id,
        expectedVersion,
        change: null,
      };
      await proposeAgentChangeCall(accessToken, deletion);
      toast.success(t("agents.info.toasts.proposed"));
    } catch (error) {
      allowRetry();
      toast.error(t("agents.info.toasts.proposeFailed"), { description: extractProxyErrorMessage(error) });
    } finally {
      onChanged();
    }
  };

  return (
    <AlertDialog>
      <AlertDialogTrigger
        render={<Button variant="ghost" size="sm" />}
        disabled={pending}
        aria-label={t("agents.changeRequests.mine.proposeAgainLabel", { name })}
      >
        {t("agents.changeRequests.mine.proposeAgain")}
      </AlertDialogTrigger>
      <AlertDialogContent>
        <AlertDialogHeader>
          <AlertDialogTitle>{t("agents.changeRequests.mine.proposeDeletion")}</AlertDialogTitle>
          <AlertDialogDescription>
            {t("agents.changeRequests.mine.confirmDeletion", { name, team: team.team_alias || team.team_id })}
          </AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter>
          <AlertDialogCancel>{t("agents.panel.deleteDialog.cancel")}</AlertDialogCancel>
          <AlertDialogAction disabled={pending} onClick={propose}>
            {t("agents.changeRequests.mine.proposeDeletion")}
          </AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  );
};

const MyAgentProposals: React.FC<MyAgentProposalsProps> = ({
  proposals,
  agents,
  teams,
  accessToken,
  onChanged,
  onProposeAgain,
}) => {
  const { t, i18n } = useTranslation();
  const liveById = useMemo(() => new Map((agents ?? []).map((agent) => [agent.agent_id, agent])), [agents]);

  const pendingDeletions = new Set(
    proposals
      .filter((item) => item.config === null && item.status === "proposed" && !item.out_of_date)
      .map((item) => item.resource_id),
  );

  const retryAction = (proposal: ChangeRequest, live: RetryTarget | undefined) => {
    if (!agents || !accessToken || !isRetryable(proposal)) return null;
    if (proposal.config === null) {
      if (!live || proposal.is_create || pendingDeletions.has(proposal.resource_id)) return null;
      const team = teams?.find((item) => item.team_id === proposal.team_id);
      if (!team) return null;
      return (
        <RetryDeletion
          key={JSON.stringify([live.agent_id, live.agent_name, team.team_id, proposal.status, proposal.out_of_date])}
          agent={live}
          expectedVersion={proposal.out_of_date ? undefined : proposal.made_from}
          team={team}
          accessToken={accessToken}
          onChanged={onChanged}
        />
      );
    }
    if (!onProposeAgain || !(proposal.is_create || live)) return null;
    const name = proposalAgentName(proposal, live);
    return (
      <Button
        variant="ghost"
        size="sm"
        aria-label={t("agents.changeRequests.mine.proposeAgainLabel", { name })}
        onClick={() => onProposeAgain(proposal)}
      >
        {t("agents.changeRequests.mine.proposeAgain")}
      </Button>
    );
  };

  return (
    <Card>
      <CardHeader>
        <CardTitle>{t("agents.changeRequests.mine.title")}</CardTitle>
        <CardDescription>{t("agents.changeRequests.mine.description")}</CardDescription>
      </CardHeader>
      <CardContent>
        {proposals.length === 0 ? (
          <p className="text-sm text-muted-foreground">{t("agents.changeRequests.mine.empty")}</p>
        ) : (
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>{t("agents.changeRequests.columns.agent")}</TableHead>
                <TableHead>{t("agents.changeRequests.columns.change")}</TableHead>
                <TableHead>{t("agents.changeRequests.mine.status")}</TableHead>
                <TableHead>{t("agents.changeRequests.mine.note")}</TableHead>
                <TableHead>{t("agents.changeRequests.columns.proposedAt")}</TableHead>
                <TableHead>
                  <span className="sr-only">{t("agents.changeRequests.columns.actions")}</span>
                </TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {proposals.map((proposal) => {
                const live = retryTarget(proposal, liveById.get(proposal.resource_id));
                const name = proposalAgentName(proposal, live);
                return (
                  <TableRow key={proposal.id}>
                    <TableCell className="font-medium">{name}</TableCell>
                    <TableCell>
                      {proposal.version !== null && proposal.config !== null
                        ? t("agents.changeRequests.mine.version", { version: proposal.version })
                        : agents && t(`agents.changeRequests.kind.${proposalKind(proposal)}`)}
                    </TableCell>
                    <TableCell>
                      <div className="flex items-center gap-2">
                        <StatusBadge
                          tone={STATUS_TONE[proposal.status]}
                          label={t(`agents.changeRequests.mine.statuses.${proposal.status}`)}
                        />
                        {isStale(proposal) && (
                          <StatusBadge tone="warning" label={t("agents.changeRequests.outOfDate")} />
                        )}
                      </div>
                    </TableCell>
                    <TableCell className="max-w-xs whitespace-pre-wrap [overflow-wrap:anywhere]">
                      <div className="max-h-24 overflow-y-auto">{proposal.note ?? "-"}</div>
                    </TableCell>
                    <TableCell>{displayTimestamp(new Date(proposal.created_at), i18n.language)}</TableCell>
                    <TableCell className="text-right">
                      {proposal.status === "proposed" && (
                        <WithdrawProposal
                          id={proposal.id}
                          name={name}
                          accessToken={accessToken}
                          onChanged={onChanged}
                        />
                      )}
                      {retryAction(proposal, live)}
                    </TableCell>
                  </TableRow>
                );
              })}
            </TableBody>
          </Table>
        )}
      </CardContent>
    </Card>
  );
};

export default MyAgentProposals;
