import React, { useMemo } from "react";
import { useTranslation } from "react-i18next";

import { Agent } from "@/components/agents/types";
import { ChangeRequest } from "@/components/networking";
import { StatusBadge } from "@/components/shared/table_cells/status_badge";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { displayTimestamp } from "@/i18n/displayDate";

import { proposalAgentName, proposalKind } from "./agent_change_requests";

interface AgentChangeQueueProps {
  proposals: ChangeRequest[];
  agents: Agent[] | null;
}

const AgentChangeQueue: React.FC<AgentChangeQueueProps> = ({ proposals, agents }) => {
  const { t, i18n } = useTranslation();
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
              </TableRow>
            </TableHeader>
            <TableBody>
              {proposals.map((proposal) => {
                const live = liveById.get(proposal.resource_id);
                const name = proposalAgentName(proposal, live);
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
                    </TableRow>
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
