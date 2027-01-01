import { useTerminology } from "@/contexts/TerminologyContext";
import { PageContent, PageTabs, PageTabsBar, PageTabsContent, PageTabsTrigger } from "@/components/shared/Page";
import { PageHeader, PageHeaderTitle, PageHeaderDescription, PageHeaderControls } from "@/components/shared/PageHeader";
import React, { useCallback, useState, useEffect } from "react";
import { parseAsBoolean, useQueryState } from "nuqs";
import { Bot, Info, Plus } from "lucide-react";
import { useTranslation } from "react-i18next";
import { getAgentsList, deleteAgentCall } from "@/components/networking";
import AddAgentForm from "./add_agent_form";
import AgentChanges from "./AgentChanges";
import { isAdminRole, isProxyAdminRole, isProxyAdminTierRole } from "@/utils/roles";
import AgentInfoView from "./agent_info";
import { useUIConfig } from "@/app/(dashboard)/hooks/uiConfig/useUIConfig";
import { DiscoveredAgents } from "./DiscoveredAgents";
import BetaBadge from "@/components/BetaBadge";
import AgentsTable from "./AgentsTable";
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
  isViewOnly?: boolean;
  teams?: Team[] | null;
  /** The signed-in user, when they may propose changes. */
  proposerId?: string | null;
}

interface AgentsResponse {
  agents: Agent[];
}

function useDiscoveryAccess(accessToken: string | null, userRole?: string) {
  const { data: uiConfig, isLoading: isConfigLoading } = useUIConfig();
  const canRead = userRole && isProxyAdminTierRole(userRole);
  const discoveryToken = uiConfig?.agent_discovery_enabled && canRead ? accessToken : null;
  return { canRead, isConfigLoading, discoveryToken };
}

const AgentsPanel: React.FC<AgentsPanelProps> = ({ accessToken, userRole, isViewOnly, teams, proposerId }) => {
  const term = useTerminology();
  const { t } = useTranslation();
  const [agentsList, setAgentsList] = useState<Agent[]>([]);
  // The health check hides agents from the Registered table, but Discovered still has to link to them.
  const [allAgents, setAllAgents] = useState<Agent[]>([]);
  const [isAddModalVisible, setIsAddModalVisible] = useState(false);
  const [isLoading, setIsLoading] = useState(true);
  const [isDeleting, setIsDeleting] = useState(false);
  const [isHealthCheckLoading, setIsHealthCheckLoading] = useState(false);
  const [agentToDelete, setAgentToDelete] = useState<{ id: string; name: string } | null>(null);
  const [selectedAgentId, setSelectedAgentId] = useState<string | null>(null);
  const [healthCheckEnabled, setHealthCheckEnabled] = useState(false);

  const isAdmin = userRole ? isAdminRole(userRole) : false;
  const [discovered, setDiscovered] = useQueryState("discovered", parseAsBoolean.withDefault(false));
  const { canRead, isConfigLoading, discoveryToken } = useDiscoveryAccess(accessToken, userRole);

  useEffect(() => {
    let cancelled = false;
    const loadForToken = async () => {
      if (!accessToken) {
        setAgentsList([]);
        setAllAgents([]);
        setIsLoading(false);
        return;
      }
      setIsLoading(true);
      try {
        const response: AgentsResponse = await getAgentsList(accessToken, false);
        if (!cancelled) {
          setAgentsList(response.agents || []);
          setAllAgents(response.agents || []);
        }
      } catch (error) {
        console.error("Error fetching agents:", error);
        if (!cancelled) {
          setAgentsList([]);
          setAllAgents([]);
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
      const [response, unfiltered]: [AgentsResponse, AgentsResponse?] = await Promise.all([
        getAgentsList(accessToken, healthCheck),
        healthCheck && discoveryToken ? getAgentsList(accessToken, false) : undefined,
      ]);
      setAgentsList(response.agents || []);
      setAllAgents((unfiltered ?? response).agents || []);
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

  const openRegistered = useCallback(
    (agentId: string) => {
      setSelectedAgentId(agentId);
      void setDiscovered(false);
    },
    [setDiscovered],
  );

  const handleCloseModal = () => {
    setIsAddModalVisible(false);
  };

  const handleSuccess = () => {
    refetchAgents(healthCheckEnabled);
  };

  const handleDeployed = (agentId: string) => {
    // Its open page still holds the settings from before, and could save them again.
    setSelectedAgentId((open) => (open === agentId ? null : open));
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

  const heading = (
    <>
      <PageHeaderTitle>
        <Bot />
        {t("agents.panel.title")}
      </PageHeaderTitle>
      <PageHeaderDescription>{term(t("agents.panel.description"))}</PageHeaderDescription>
    </>
  );
  const header = <PageHeader>{heading}</PageHeader>;

  if (discovered && canRead && isConfigLoading) return <PageContent>{header}</PageContent>;

  const registered = (
    <>
      <Alert>
        <Info />
        <AlertTitle>{t("agents.panel.authAlert.title")}</AlertTitle>
        <AlertDescription>{t("agents.panel.authAlert.description")}</AlertDescription>
      </Alert>

      {(isAdmin || proposerId) && (
        <div className="flex flex-wrap gap-2">
          {isAdmin && (
            <Button onClick={handleAddAgent} disabled={!accessToken}>
              <Plus />
              {t("agents.panel.addAgent")}
            </Button>
          )}
          {proposerId && (
            <AgentChanges
              admin={isProxyAdminRole(userRole ?? "")}
              userId={proposerId}
              agents={agentsList}
              teams={teams ?? []}
              onDeployed={handleDeployed}
            />
          )}
        </div>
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
          agents={agentsList}
          isLoading={isLoading}
          isAdmin={isAdmin}
          canPropose={Boolean(proposerId)}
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
    </>
  );

  if (!discoveryToken) {
    return (
      <PageContent>
        {header}
        {registered}
      </PageContent>
    );
  }

  return (
    <PageTabs
      value={discovered ? "discovered" : "registered"}
      onValueChange={(tab) => {
        setSelectedAgentId(null);
        void setDiscovered(tab === "discovered");
      }}
    >
      <PageHeader>
        {heading}
        <PageHeaderControls>
          <PageTabsBar>
            <PageTabsTrigger value="registered">{t("agents.discovery.registered")}</PageTabsTrigger>
            <PageTabsTrigger value="discovered">
              <BetaBadge>{t("agents.discovery.title")}</BetaBadge>
            </PageTabsTrigger>
          </PageTabsBar>
        </PageHeaderControls>
      </PageHeader>
      <PageTabsContent value="registered" className="gap-6">
        {registered}
      </PageTabsContent>
      <PageTabsContent value="discovered">
        <DiscoveredAgents
          key={discoveryToken}
          token={discoveryToken}
          canWrite={!isViewOnly && isProxyAdminRole(userRole ?? "")}
          agents={allAgents}
          teams={teams}
          onOpenAgent={openRegistered}
          onAgentAdded={handleSuccess}
        />
      </PageTabsContent>
    </PageTabs>
  );
};

export default AgentsPanel;
