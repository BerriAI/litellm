import { useTerminology } from "@/contexts/TerminologyContext";
import { PageContent } from "@/components/shared/Page";
import { PageHeader, PageHeaderTitle, PageHeaderDescription } from "@/components/shared/PageHeader";
import React, { useState, useEffect, useMemo } from "react";
import { Bot, Info, Plus } from "lucide-react";
import { useTranslation } from "react-i18next";
import { getAgentsList, deleteAgentCall, type ChangeRequest } from "@/components/networking";
import AddAgentForm from "./add_agent_form";
import { isAdminRole, isProxyAdminRole, isProxyAdminTierRole, isUserTeamAdminForSingleTeam } from "@/utils/roles";
import AgentInfoView from "./agent_info";
import AgentsTable from "./AgentsTable";
import AgentChangeQueue from "./AgentChangeQueue";
import MyAgentProposals from "./MyAgentProposals";
import { canProposeRole } from "./agent_change_requests";
import { useChangeRequests } from "@/app/(dashboard)/hooks/changeRequests/useChangeRequests";
import { toast } from "@/lib/toast";
import { Agent } from "@/components/agents/types";
import { Team } from "@/components/key_team_helpers/key_list";
import { Alert, AlertDescription, AlertTitle } from "@/components/shared/Alert";
import {
  AlertDialog,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { Button } from "@/components/ui/button";
import { diffProposal } from "./agent_change_requests";

interface AgentsPanelProps {
  accessToken: string | null;
  userRole?: string;
  userId?: string | null;
  isViewOnly?: boolean;
  teams?: Team[] | null;
}

const DEPLOY_RETRY_DELAYS_MS = [500, 1500, 3000, 5000];
const DEPLOY_WINDOW_MS = DEPLOY_RETRY_DELAYS_MS.reduce((sum, delay) => sum + delay, 0);

interface Deployment {
  proposal: ChangeRequest;
  attempt: number;
  retryAt: number;
  confirmed?: { agent: Agent | null; expiresAt: number };
}

interface AgentRefresh {
  healthCheck: boolean;
  deployments: Map<string, Deployment>;
  timer?: number;
}

interface RefreshOptions {
  toggle?: boolean;
  deployed?: ChangeRequest;
  saved?: Agent;
  retryRows?: Agent[] | null;
}

interface AgentsResponse {
  agents: Agent[];
}

// The agent list overwrites is_public, so it cannot confirm the stored value.
const forListComparison = (config: Record<string, unknown>) => {
  const params = config.litellm_params;
  if (!params || typeof params !== "object" || !("is_public" in params)) return config;
  const { is_public: _visibility, ...rest } = params;
  return { ...config, litellm_params: rest };
};

// Different workers can confirm different deployments. Keep each confirmed row
// (or deletion) through the retry window, even if the next worker still lags.
const reconcileDeployments = (deployments: Map<string, Deployment>, agents: Agent[]) => {
  if (!deployments.size) return agents;
  const rows = new Map(agents.map((agent) => [agent.agent_id, agent]));
  const now = Date.now();
  const waiting = Array.from(deployments.values()).some((deployment) => !deployment.confirmed);
  for (const [id, deployment] of deployments) {
    const { confirmed, proposal } = deployment;
    const agent = rows.get(id);
    if (confirmed && !waiting && now >= confirmed.expiresAt) {
      deployments.delete(id);
    } else if (!awaitingDeployment(proposal, agent)) {
      deployment.confirmed ??= { agent: agent ?? null, expiresAt: now + DEPLOY_WINDOW_MS };
    } else if (confirmed) {
      if (confirmed.agent) rows.set(id, confirmed.agent);
      else rows.delete(id);
    }
  }
  return Array.from(rows.values());
};

// A different worker may still omit a saved agent or list it under its previous name.
const reconcileSavedAgent = (live: Agent[] | null, previous: Agent[] | null, saved?: Agent) => {
  if (!saved) return live;
  const rows = live ?? previous ?? [];
  if (!rows.some((row) => row.agent_id === saved.agent_id)) return [...rows, saved];
  return rows.map((row) => {
    if (row.agent_id !== saved.agent_id) return row;
    if (row.updated_at && saved.updated_at && Date.parse(row.updated_at) > Date.parse(saved.updated_at)) return row;
    return { ...row, agent_name: saved.agent_name };
  });
};

const refreshRows = (live: Agent[] | null, previous: Agent[] | null, saved?: Agent, retryRows?: Agent[] | null) => {
  if (!live && retryRows !== undefined) return { rows: null, latestRows: retryRows };
  const rows = reconcileSavedAgent(live, previous, saved);
  return { rows, latestRows: rows ?? previous };
};

const nextDeploymentRetry = (deployments: Map<string, Deployment>) => {
  const now = Date.now();
  let retryAt = Infinity;
  for (const [id, deployment] of deployments) {
    if (deployment.confirmed) continue;
    if (deployment.retryAt <= now) {
      const delay = DEPLOY_RETRY_DELAYS_MS[deployment.attempt++];
      if (delay === undefined) {
        deployments.delete(id);
        continue;
      }
      deployment.retryAt = now + delay;
    }
    retryAt = Math.min(retryAt, deployment.retryAt);
  }
  return retryAt - now;
};

const awaitingDeployment = (proposal: ChangeRequest, agent?: Agent): boolean => {
  if (proposal.config === null) return !!agent;
  if (!agent) return true;
  if (proposal.is_create) return false;
  return diffProposal(forListComparison(proposal.config), forListComparison(agent)).some(
    ({ field, hidden }) => !hidden && field !== "static_headers" && field !== "extra_headers",
  );
};

const canProposeForTeam = (proposals: ChangeRequest[] | null, teams?: Team[] | null) =>
  proposals !== null && (teams?.length ?? 0) > 0;

const visibleAgents = (all: Agent[] | null, healthy: Agent[] | null, healthCheck: boolean) =>
  // A late full list supersedes the names and IDs returned by an earlier health fallback.
  healthCheck && healthy ? filterHealthyAgents(all, healthy) : all ?? healthy ?? [];

const filterHealthyAgents = (rows: Agent[] | null, healthy: Agent[] | null) => {
  if (!healthy) return [];
  if (!rows) return healthy;
  const healthyIds = new Set(healthy.map((agent) => agent.agent_id));
  return rows.filter((agent) => healthyIds.has(agent.agent_id));
};

const useAgentProposals = ({ accessToken, userRole, userId, isViewOnly, teams }: AgentsPanelProps) => {
  const isAdminTier = isProxyAdminTierRole(userRole ?? "");
  const reviewTeams = useMemo(() => {
    if (!userId || isViewOnly || !canProposeRole(userRole)) return new Set<string>();
    return new Set(
      teams
        ?.filter((team) => isUserTeamAdminForSingleTeam(team.members_with_roles, userId))
        .map((team) => team.team_id),
    );
  }, [teams, userId, userRole, isViewOnly]);
  const {
    proposals: pending,
    reload: reloadQueue,
    failed: queueFailed,
  } = useChangeRequests(accessToken, isAdminTier || reviewTeams.size > 0, "proposed");
  const queuedProposals = isAdminTier
    ? pending
    : pending?.filter((item) => item.is_create && item.created_by !== userId && reviewTeams.has(item.team_id ?? ""));
  const {
    proposals: visibleProposals,
    reload: reloadOwn,
    failed: ownFailed,
  } = useChangeRequests(accessToken, canProposeRole(userRole), undefined, true);
  const canPropose = canProposeForTeam(visibleProposals, teams);
  const ownProposals = useMemo(
    () => visibleProposals?.filter((proposal) => proposal.created_by === userId),
    [visibleProposals, userId],
  );

  const canDecide = (isProxyAdminRole(userRole ?? "") || reviewTeams.size > 0) && !isViewOnly;
  const showQueue = queuedProposals && (isAdminTier || queuedProposals.length > 0);
  const retry = () => {
    if (queueFailed) reloadQueue();
    if (ownFailed) reloadOwn();
  };
  return {
    reloadQueue,
    reloadOwn,
    canPropose,
    ownProposals,
    canDecide,
    reviewQueue: showQueue ? queuedProposals : null,
    retry: queueFailed || ownFailed ? retry : null,
  };
};

const mayKeepFormOpen = (mode: "propose" | "create" | null, props: AgentsPanelProps) =>
  mode === "propose" ? canProposeRole(props.userRole) && props.teams?.length !== 0 : isAdminRole(props.userRole ?? "");

const AgentsPanel: React.FC<AgentsPanelProps> = (props) => {
  const { accessToken, userRole, userId, teams } = props;
  const term = useTerminology();
  const { t } = useTranslation();
  const [agentsList, setAgentsList] = useState<Agent[] | null>(null);
  const [lastSaved, setLastSaved] = useState<Agent | null>(null);
  const [healthyAgents, setHealthyAgents] = useState<Agent[] | null>(null);
  const [revision, setRevision] = useState<ChangeRequest>();
  const [openForm, setOpenForm] = useState<"create" | "propose" | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [isDeleting, setIsDeleting] = useState(false);
  const [isHealthCheckLoading, setIsHealthCheckLoading] = useState(false);
  const [agentToDelete, setAgentToDelete] = useState<{ id: string; name: string } | null>(null);
  const [selectedAgentId, setSelectedAgentId] = useState<string | null>(null);
  const [healthCheckEnabled, setHealthCheckEnabled] = useState(false);
  const activeRefresh = React.useRef<AgentRefresh | null>(null);

  const role = userRole ?? "";
  const isAdmin = isAdminRole(role);
  const { reloadQueue, reloadOwn, canPropose, ownProposals, canDecide, reviewQueue, retry } = useAgentProposals(props);

  useEffect(() => {
    let cancelled = false;
    const initial: AgentRefresh = { healthCheck: false, deployments: new Map() };
    activeRefresh.current = initial;
    const loadForToken = async () => {
      if (!accessToken) {
        setAgentsList([]);
        setIsLoading(false);
        return;
      }
      setIsLoading(true);
      try {
        const response: AgentsResponse = await getAgentsList(accessToken, false);
        if (!cancelled) setAgentsList((current) => current ?? response.agents);
      } catch (error) {
        console.error("Error fetching agents:", error);
        if (activeRefresh.current === initial) {
          setAgentsList(null);
        }
      } finally {
        if (!cancelled) {
          setIsLoading(false);
        }
      }
    };
    loadForToken();
    return () => {
      cancelled = true;
      window.clearTimeout(activeRefresh.current?.timer);
      activeRefresh.current = null;
    };
  }, [accessToken]);

  const rows = useMemo(
    () => visibleAgents(agentsList, healthyAgents, healthCheckEnabled),
    [agentsList, healthyAgents, healthCheckEnabled],
  );

  const refetchAgents = async ({ toggle, deployed, saved, retryRows }: RefreshOptions) => {
    if (!accessToken || !activeRefresh.current) return;
    window.clearTimeout(activeRefresh.current.timer);
    const { deployments } = activeRefresh.current;
    const healthCheck = toggle ?? activeRefresh.current.healthCheck;
    if (deployed) deployments.set(deployed.resource_id, { proposal: deployed, attempt: 0, retryAt: 0 });
    const refresh: AgentRefresh = { healthCheck, deployments };
    activeRefresh.current = refresh;

    const refreshHealth = async (rows: Agent[] | null) => {
      const healthy = await getAgentsList(accessToken, true);
      if (activeRefresh.current === refresh) setHealthyAgents(filterHealthyAgents(rows, healthy.agents));
    };

    try {
      if (toggle && agentsList !== null && !deployments.size) {
        await refreshHealth(agentsList);
        return;
      }
      const live = await getAgentsList(accessToken, false).catch((error) => {
        console.error("Error fetching agents:", error);
        return null;
      });
      if (activeRefresh.current !== refresh) return;
      const agents = live && reconcileDeployments(deployments, live.agents);
      const retryIn = nextDeploymentRetry(deployments);
      const { rows, latestRows } = refreshRows(agents, agentsList, saved, retryRows);
      if (rows) {
        setAgentsList(rows);
        setHealthyAgents((current) => (healthCheck && current ? filterHealthyAgents(rows, current) : null));
      }
      if (Number.isFinite(retryIn)) {
        refresh.timer = window.setTimeout(() => refetchAgents({ saved, retryRows: latestRows }), retryIn);
        return;
      }
      if (healthCheck) await refreshHealth(latestRows);
    } catch (error) {
      console.error("Error fetching agents:", error);
      const isCurrentRefresh = activeRefresh.current === refresh;
      if (healthCheck && isCurrentRefresh) {
        refresh.healthCheck = false;
        setHealthCheckEnabled(false);
        if (agentsList !== null) setHealthyAgents(null);
      }
    } finally {
      if (activeRefresh.current === refresh && refresh.timer === undefined) setIsHealthCheckLoading(false);
    }
  };

  const handleHealthCheckToggle = async (checked: boolean) => {
    if (!accessToken || !activeRefresh.current) return;
    setHealthCheckEnabled(checked);
    if (agentsList !== null) setHealthyAgents(null);
    else if (checked) setHealthyAgents((current) => current ?? []);
    setIsHealthCheckLoading(true);
    await refetchAgents({ toggle: checked });
  };

  // A refetch can temporarily clear the proposal list or team membership.
  if (openForm && !mayKeepFormOpen(openForm, props)) {
    setOpenForm(null);
  }

  const handleAddAgent = () => {
    setRevision(undefined);
    if (selectedAgentId) {
      setSelectedAgentId(null);
    }
    setOpenForm(canPropose ? "propose" : "create");
  };

  const handleDecision = (deployed?: ChangeRequest) => {
    if (!activeRefresh.current) return;
    reloadQueue();
    return refetchAgents({ deployed });
  };

  const handleSuccess = (saved?: Agent) => {
    if (!activeRefresh.current) return;
    // A health toggle would supersede this refresh before the saved rows arrive.
    setIsHealthCheckLoading(true);
    reloadQueue();
    reloadOwn();
    return refetchAgents({ saved });
  };

  const handleUpdated = (saved: Agent) => {
    setLastSaved(saved);
    activeRefresh.current?.deployments.delete(saved.agent_id);
    return handleSuccess(saved);
  };

  const handleProposeAgain = (proposal: ChangeRequest) => {
    setRevision(proposal);
    if (proposal.is_create) {
      setOpenForm("propose");
    } else {
      setSelectedAgentId(proposal.resource_id);
    }
  };

  const handleDeleteClick = (agentId: string, agentName: string) => {
    setAgentToDelete({ id: agentId, name: agentName });
  };

  const handleDeleteConfirm = async () => {
    if (!agentToDelete || !accessToken) return;

    setIsDeleting(true);
    try {
      await deleteAgentCall(accessToken, agentToDelete.id);
      activeRefresh.current?.deployments.delete(agentToDelete.id);
      toast.success(t("agents.panel.toasts.deleted", { name: agentToDelete.name }));
      await handleSuccess();
    } catch (error) {
      console.error("Error deleting agent:", error);
      toast.fromError(t("agents.panel.toasts.deleteFailed"));
    } finally {
      setIsDeleting(false);
      setAgentToDelete(null);
    }
  };

  const handleDeleteCancel = () => {
    setAgentToDelete(null);
  };

  return (
    <PageContent>
      <PageHeader>
        <PageHeaderTitle>
          <Bot />
          {t("agents.panel.title")}
        </PageHeaderTitle>
        <PageHeaderDescription>{term(t("agents.panel.description"))}</PageHeaderDescription>
      </PageHeader>

      <Alert>
        <Info />
        <AlertTitle>{t("agents.panel.authAlert.title")}</AlertTitle>
        <AlertDescription>{t("agents.panel.authAlert.description")}</AlertDescription>
      </Alert>

      {isAdmin && (
        <div>
          <Button onClick={handleAddAgent} disabled={!accessToken}>
            <Plus />
            {t("agents.panel.addAgent")}
          </Button>
        </div>
      )}

      {retry && <Button onClick={retry}>{t("agents.changeRequests.queue.retry")}</Button>}

      {reviewQueue && !selectedAgentId && (
        <AgentChangeQueue
          proposals={reviewQueue}
          accessToken={accessToken}
          userId={userId}
          canDecide={canDecide}
          onDecided={handleDecision}
        />
      )}

      {canPropose && (
        <div>
          <Button onClick={handleAddAgent} disabled={!accessToken}>
            <Plus />
            {t("agents.panel.proposeAgent")}
          </Button>
        </div>
      )}

      {ownProposals && (
        // Keep pending withdrawals disabled when the member returns from agent details.
        <React.Activity mode={selectedAgentId ? "hidden" : "visible"}>
          <MyAgentProposals
            proposals={ownProposals}
            agents={agentsList}
            teams={teams ?? []}
            accessToken={accessToken}
            onChanged={handleSuccess}
            onProposeAgain={canPropose ? handleProposeAgain : undefined}
          />
        </React.Activity>
      )}

      {selectedAgentId ? (
        <AgentInfoView
          agentId={selectedAgentId}
          revision={revision}
          lastSaved={lastSaved}
          onUpdated={handleUpdated}
          onClose={() => setSelectedAgentId(null)}
          accessToken={accessToken}
          isAdmin={isAdmin}
          canPropose={canPropose}
          teams={teams ?? []}
          onProposed={() => {
            setRevision(undefined);
            reloadOwn();
          }}
        />
      ) : (
        <AgentsTable
          agents={rows}
          isLoading={isLoading}
          isAdmin={isAdmin}
          healthCheckEnabled={healthCheckEnabled}
          isHealthCheckLoading={isHealthCheckLoading}
          onHealthCheckToggle={handleHealthCheckToggle}
          onAgentClick={(id) => {
            setRevision(undefined);
            setSelectedAgentId(id);
          }}
          onDeleteClick={handleDeleteClick}
        />
      )}

      {openForm && (
        <AddAgentForm
          visible
          onClose={() => setOpenForm(null)}
          accessToken={accessToken}
          onSuccess={handleSuccess}
          teams={teams}
          proposeMode={openForm === "propose"}
          revision={revision}
        />
      )}

      {agentToDelete && (
        <AlertDialog
          open
          onOpenChange={(open) => {
            if (!open) handleDeleteCancel();
          }}
        >
          <AlertDialogContent>
            <AlertDialogHeader>
              <AlertDialogTitle>{t("agents.panel.deleteDialog.title")}</AlertDialogTitle>
              <AlertDialogDescription>
                {t("agents.panel.deleteDialog.description", { name: agentToDelete.name })}
              </AlertDialogDescription>
            </AlertDialogHeader>
            <AlertDialogFooter>
              <AlertDialogCancel>{t("agents.panel.deleteDialog.cancel")}</AlertDialogCancel>
              <Button variant="destructive" onClick={handleDeleteConfirm} disabled={isDeleting}>
                {t("agents.panel.deleteDialog.confirm")}
              </Button>
            </AlertDialogFooter>
          </AlertDialogContent>
        </AlertDialog>
      )}
    </PageContent>
  );
};

export default function SessionAgentsPanel(props: AgentsPanelProps) {
  return <AgentsPanel key={props.accessToken} {...props} />;
}
