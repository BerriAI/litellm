import { useTerminology } from "@/contexts/TerminologyContext";
import { PageContent } from "@/components/shared/Page";
import { PageHeader, PageHeaderTitle, PageHeaderDescription } from "@/components/shared/PageHeader";
import React, { useState, useEffect } from "react";
import { Bot, Info, Plus } from "lucide-react";
import { useTranslation } from "react-i18next";
import { getAgentsList, deleteAgentCall } from "@/components/networking";
import AddAgentForm from "./add_agent_form";
import { isAdminRole, isProxyAdminRole, isProxyAdminTierRole } from "@/utils/roles";
import AgentInfoView from "./agent_info";
import AgentsTable from "./AgentsTable";
import AgentChangeQueue from "./AgentChangeQueue";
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

interface AgentsPanelProps {
  accessToken: string | null;
  userRole?: string;
  userId?: string | null;
  isViewOnly?: boolean;
  teams?: Team[] | null;
}

interface AgentsResponse {
  agents: Agent[];
}

const AgentsPanel: React.FC<AgentsPanelProps> = ({ accessToken, userRole, userId, isViewOnly, teams }) => {
  const term = useTerminology();
  const { t } = useTranslation();
  const [agentsList, setAgentsList] = useState<Agent[] | null>(null);
  const [healthyAgents, setHealthyAgents] = useState<Agent[] | null>(null);
  const [isAddModalVisible, setIsAddModalVisible] = useState(false);
  const [isLoading, setIsLoading] = useState(true);
  const [isDeleting, setIsDeleting] = useState(false);
  const [isHealthCheckLoading, setIsHealthCheckLoading] = useState(false);
  const [agentToDelete, setAgentToDelete] = useState<{ id: string; name: string } | null>(null);
  const [selectedAgentId, setSelectedAgentId] = useState<string | null>(null);
  const [healthCheckEnabled, setHealthCheckEnabled] = useState(false);

  const isAdmin = userRole ? isAdminRole(userRole) : false;
  const isAdminTier = isProxyAdminTierRole(userRole ?? "");
  const { proposals: queuedProposals, reload: reloadQueue } = useChangeRequests(accessToken, isAdminTier, "proposed");

  useEffect(() => {
    let cancelled = false;
    const loadForToken = async () => {
      if (!accessToken) {
        setAgentsList([]);
        setIsLoading(false);
        return;
      }
      setIsLoading(true);
      try {
        const response: AgentsResponse = await getAgentsList(accessToken, false);
        if (!cancelled) {
          setAgentsList(response.agents || []);
        }
      } catch (error) {
        console.error("Error fetching agents:", error);
        if (!cancelled) {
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
    };
  }, [accessToken]);

  const refetchAgents = async (healthCheck: boolean) => {
    if (!accessToken) {
      return;
    }
    try {
      const live: AgentsResponse = await getAgentsList(accessToken, false);
      setAgentsList(live.agents || []);
      const healthy: AgentsResponse | null = healthCheck ? await getAgentsList(accessToken, true) : null;
      setHealthyAgents(healthy ? healthy.agents || [] : null);
    } catch (error) {
      console.error("Error fetching agents:", error);
    }
  };

  const handleHealthCheckToggle = async (checked: boolean) => {
    setHealthCheckEnabled(checked);
    setIsHealthCheckLoading(true);
    try {
      await refetchAgents(checked);
    } finally {
      setIsHealthCheckLoading(false);
    }
  };

  const handleAddAgent = () => {
    if (selectedAgentId) {
      setSelectedAgentId(null);
    }
    setIsAddModalVisible(true);
  };

  const handleCloseModal = () => {
    setIsAddModalVisible(false);
  };

  const handleSuccess = () => {
    refetchAgents(healthCheckEnabled);
  };

  const handleDeleteClick = (agentId: string, agentName: string) => {
    setAgentToDelete({ id: agentId, name: agentName });
  };

  const handleDeleteConfirm = async () => {
    if (!agentToDelete || !accessToken) return;

    setIsDeleting(true);
    try {
      await deleteAgentCall(accessToken, agentToDelete.id);
      toast.success(t("agents.panel.toasts.deleted", { name: agentToDelete.name }));
      await refetchAgents(healthCheckEnabled);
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

      {queuedProposals && !selectedAgentId && (
        <AgentChangeQueue
          proposals={queuedProposals}
          agents={agentsList}
          accessToken={accessToken}
          userId={userId}
          canDecide={isProxyAdminRole(userRole ?? "") && !isViewOnly}
          onDecided={() => {
            reloadQueue();
            refetchAgents(healthCheckEnabled);
          }}
        />
      )}

      {selectedAgentId ? (
        <AgentInfoView
          agentId={selectedAgentId}
          onClose={() => setSelectedAgentId(null)}
          accessToken={accessToken}
          isAdmin={isAdmin}
        />
      ) : (
        <AgentsTable
          agents={healthyAgents ?? agentsList ?? []}
          isLoading={isLoading}
          isAdmin={isAdmin}
          healthCheckEnabled={healthCheckEnabled}
          isHealthCheckLoading={isHealthCheckLoading}
          onHealthCheckToggle={handleHealthCheckToggle}
          onAgentClick={(id) => setSelectedAgentId(id)}
          onDeleteClick={handleDeleteClick}
        />
      )}

      <AddAgentForm
        visible={isAddModalVisible}
        onClose={handleCloseModal}
        accessToken={accessToken}
        onSuccess={handleSuccess}
        teams={teams}
      />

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
