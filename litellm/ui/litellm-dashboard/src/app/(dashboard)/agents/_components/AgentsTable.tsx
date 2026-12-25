"use client";

import { SortingState } from "@tanstack/react-table";
import { Bot, CircleCheck, Search as SearchIcon, X } from "lucide-react";
import React, { useMemo, useState } from "react";
import { useTranslation } from "react-i18next";

import { Agent } from "@/components/agents/types";
import { DataTable } from "@/components/shared/DataTable";
import { InputGroup, InputGroupAddon, InputGroupButton, InputGroupInput } from "@/components/ui/input-group";
import { Switch } from "@/components/ui/switch";
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from "@/components/ui/tooltip";
import { filterBySearchTerm } from "@/utils/searchUtils";

import { getAgentsTableColumns } from "./AgentsTableColumns";

interface AgentsTableProps {
  agents: Agent[];
  isLoading: boolean;
  isAdmin: boolean;
  /** The caller can propose changes, including to agents this list does not show them. */
  canPropose?: boolean;
  healthCheckEnabled: boolean;
  isHealthCheckLoading: boolean;
  onHealthCheckToggle: (checked: boolean) => void;
  onAgentClick: (agentId: string) => void;
  onDeleteClick: (agentId: string, agentName: string) => void;
}

const DEFAULT_SORTING: SortingState = [{ id: "created_at", desc: true }];

function EmptyState({ isFiltered, pointToProposals }: { isFiltered: boolean; pointToProposals: boolean }) {
  const { t } = useTranslation();
  const none = pointToProposals
    ? { title: t("agents.table.empty.memberTitle"), description: t("agents.table.empty.memberDescription") }
    : { title: t("agents.table.empty.title"), description: t("agents.table.empty.description") };
  return (
    <div className="flex flex-col items-center gap-1 py-6">
      <div className="mb-1 flex size-10 items-center justify-center rounded-lg bg-muted">
        <Bot className="size-5 text-muted-foreground" />
      </div>
      <div className="text-sm font-medium text-foreground">
        {isFiltered ? t("agents.table.empty.filteredTitle") : none.title}
      </div>
      <div className="text-sm text-muted-foreground">
        {isFiltered ? t("agents.table.empty.filteredDescription") : none.description}
      </div>
    </div>
  );
}

const AgentsTable: React.FC<AgentsTableProps> = ({
  agents,
  isLoading,
  isAdmin,
  canPropose = false,
  healthCheckEnabled,
  isHealthCheckLoading,
  onHealthCheckToggle,
  onAgentClick,
  onDeleteClick,
}) => {
  const { t } = useTranslation();
  const [sorting, setSorting] = useState<SortingState>(DEFAULT_SORTING);
  const [searchTerm, setSearchTerm] = useState("");
  const filteredAgents = useMemo(
    () =>
      filterBySearchTerm(agents, searchTerm, (agent) => [
        agent.agent_name,
        agent.agent_id,
        agent.agent_card_params?.description,
      ]),
    [agents, searchTerm],
  );

  const columns = useMemo(
    () => getAgentsTableColumns({ isAdmin, onAgentClick, onDeleteClick }),
    [isAdmin, onAgentClick, onDeleteClick],
  );

  return (
    <DataTable
      data={filteredAgents}
      paginationMode="client"
      columns={columns}
      getRowId={(agent, index) => agent.agent_id || String(index)}
      sortingMode="client"
      sorting={sorting}
      onSortingChange={setSorting}
      isLoading={isLoading}
      loadingMessage={t("agents.table.loading")}
      noDataMessage={<EmptyState isFiltered={agents.length > 0} pointToProposals={canPropose && !isAdmin} />}
      size="compact"
      toolbar={() => (
        <div className="flex flex-wrap items-center justify-between gap-2">
          <InputGroup className="max-w-sm">
            <InputGroupAddon>
              <SearchIcon className="size-4 text-muted-foreground" />
            </InputGroupAddon>
            <InputGroupInput
              placeholder={t("agents.table.searchPlaceholder")}
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
            />
            {searchTerm && (
              <InputGroupAddon align="inline-end">
                <InputGroupButton
                  size="icon-xs"
                  aria-label={t("agents.table.clearSearch")}
                  onClick={() => setSearchTerm("")}
                >
                  <X />
                </InputGroupButton>
              </InputGroupAddon>
            )}
          </InputGroup>
          <TooltipProvider delay={300}>
            <Tooltip>
              <TooltipTrigger
                render={
                  <div className="flex items-center gap-2">
                    <CircleCheck
                      className={healthCheckEnabled ? "size-4 text-success" : "size-4 text-muted-foreground"}
                    />
                    <span className="text-sm text-muted-foreground">{t("agents.table.healthCheck.label")}</span>
                    <Switch
                      size="sm"
                      checked={healthCheckEnabled}
                      onCheckedChange={onHealthCheckToggle}
                      disabled={isHealthCheckLoading}
                    />
                  </div>
                }
              />
              <TooltipContent>{t("agents.table.healthCheck.hint")}</TooltipContent>
            </Tooltip>
          </TooltipProvider>
        </div>
      )}
    />
  );
};

export default AgentsTable;
