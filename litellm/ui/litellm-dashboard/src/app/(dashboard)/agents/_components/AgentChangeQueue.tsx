import React, { useMemo, useState } from "react";
import { useTranslation } from "react-i18next";

import { Agent } from "@/components/agents/types";
import { ChangeRequest } from "@/components/networking";
import { StatusBadge } from "@/components/shared/table_cells/status_badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { displayTimestamp } from "@/i18n/displayDate";

import AgentChangeDecision from "./AgentChangeDecision";
import { diffProposal, proposalAgentName, proposalKind, type FieldChange } from "./agent_change_requests";

interface AgentChangeQueueProps {
  proposals: ChangeRequest[];
  agents: Agent[] | null;
  accessToken: string | null;
  userId: string | null | undefined;
  canDecide: boolean;
  onDecided: () => void;
}

const DiffValue: React.FC<{ label: string; value: unknown }> = ({ label, value }) => {
  const { t } = useTranslation();
  const text = value === null ? t("agents.changeRequests.diff.none") : JSON.stringify(value, null, 2);
  return (
    <div className="min-w-0">
      <p className="mb-1 text-xs text-muted-foreground">{label}</p>
      <pre className="overflow-x-auto rounded-md bg-muted p-2 text-xs break-all whitespace-pre-wrap">{text}</pre>
    </div>
  );
};

const ProposalDiff: React.FC<{ proposal: ChangeRequest; changes: FieldChange[] }> = ({ proposal, changes }) => {
  const { t } = useTranslation();
  if (proposal.config === null || changes.length === 0) {
    const notice = proposal.config === null ? "deleteNotice" : "noChanges";
    return <p className="text-sm text-muted-foreground">{t(`agents.changeRequests.diff.${notice}`)}</p>;
  }
  return (
    <div className="space-y-4">
      {changes.map(({ field, before, after, hidden }) => (
        <div key={field}>
          <p className="mb-2 font-mono text-sm font-medium">{field}</p>
          <div className="grid grid-cols-2 gap-3">
            <DiffValue label={t("agents.changeRequests.diff.live")} value={before} />
            <DiffValue label={t("agents.changeRequests.diff.proposed")} value={after} />
          </div>
          {hidden && <p className="mt-2 text-sm text-muted-foreground">{t("agents.changeRequests.diff.hidden")}</p>}
        </div>
      ))}
    </div>
  );
};

const AgentChangeQueue: React.FC<AgentChangeQueueProps> = ({
  proposals,
  agents,
  accessToken,
  userId,
  canDecide,
  onDecided,
}) => {
  const { t, i18n } = useTranslation();
  const [expandedId, setExpandedId] = useState<string | null>(null);
  const liveById = useMemo(() => new Map((agents ?? []).map((agent) => [agent.agent_id, agent])), [agents]);
  const liveIds = useMemo(() => new Set(liveById.keys()), [liveById]);

  return (
    <Card>
      <CardHeader>
        <CardTitle>{t("agents.changeRequests.queue.title")}</CardTitle>
        <CardDescription>{t("agents.changeRequests.queue.description")}</CardDescription>
      </CardHeader>
      <CardContent>
        {proposals.length === 0 ? (
          <p className="text-sm text-muted-foreground">{t("agents.changeRequests.queue.empty")}</p>
        ) : (
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>{t("agents.changeRequests.columns.agent")}</TableHead>
                <TableHead>{t("agents.changeRequests.columns.change")}</TableHead>
                <TableHead>{t("agents.changeRequests.columns.proposedBy")}</TableHead>
                <TableHead>{t("agents.changeRequests.columns.proposedAt")}</TableHead>
                <TableHead>
                  <span className="sr-only">{t("agents.changeRequests.columns.actions")}</span>
                </TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {proposals.map((proposal) => {
                const live = liveById.get(proposal.resource_id);
                const name = proposalAgentName(proposal, live);
                const isExpanded = expandedId === proposal.id;
                const mayDecide = canDecide && proposal.created_by !== userId;
                return (
                  <React.Fragment key={proposal.id}>
                    <TableRow>
                      <TableCell className="font-medium">{name}</TableCell>
                      <TableCell>
                        <div className="flex items-center gap-2">
                          {agents && <span>{t(`agents.changeRequests.kind.${proposalKind(proposal, liveIds)}`)}</span>}
                          {proposal.out_of_date && (
                            <StatusBadge tone="warning" label={t("agents.changeRequests.outOfDate")} />
                          )}
                        </div>
                      </TableCell>
                      <TableCell>{proposal.created_by}</TableCell>
                      <TableCell>{displayTimestamp(new Date(proposal.created_at), i18n.language)}</TableCell>
                      <TableCell className="text-right">
                        {agents && (
                          <Button
                            variant="ghost"
                            size="sm"
                            aria-expanded={isExpanded}
                            aria-label={t("agents.changeRequests.review", { name })}
                            onClick={() => setExpandedId(isExpanded ? null : proposal.id)}
                          >
                            {t(isExpanded ? "agents.changeRequests.hide" : "agents.changeRequests.reviewShort")}
                          </Button>
                        )}
                      </TableCell>
                    </TableRow>
                    {isExpanded && (
                      <TableRow>
                        <TableCell colSpan={5}>
                          <ProposalDiff proposal={proposal} changes={diffProposal(proposal.config, live ?? null)} />
                          {mayDecide && accessToken && (
                            <AgentChangeDecision
                              proposal={proposal}
                              agentName={name}
                              accessToken={accessToken}
                              onDecided={onDecided}
                            />
                          )}
                        </TableCell>
                      </TableRow>
                    )}
                  </React.Fragment>
                );
              })}
            </TableBody>
          </Table>
        )}
      </CardContent>
    </Card>
  );
};

export default AgentChangeQueue;
