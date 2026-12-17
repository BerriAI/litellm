import { useTerminology } from "@/contexts/TerminologyContext";
import { PageContent } from "@/components/shared/Page";
import { PageHeader, PageHeaderTitle, PageHeaderDescription } from "@/components/shared/PageHeader";
import React, { useState } from "react";
import { Bot, Info, Plus } from "lucide-react";
import { useTranslation } from "react-i18next";
import { deleteAgentCall } from "@/components/networking";
import AddAgentForm from "./add_agent_form";
import { isAdminRole, isProxyAdminRole } from "@/utils/roles";
import AgentInfoView from "./agent_info";
import AgentsTable from "./AgentsTable";
import { toast } from "@/lib/toast";
import AgentChanges from "./AgentChanges";
import type { ChangeScope } from "./changeRequests";
import { useAgentList } from "./useAgentList";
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
  teams?: Team[] | null;
  changes?: ChangeScope;
}

const AgentsPanel: React.FC<AgentsPanelProps> = ({ accessToken, userRole, teams, changes }) => {
  const term = useTerminology();
  const { t } = useTranslation();
  const list = useAgentList(accessToken);
  const [isAddModalVisible, setIsAddModalVisible] = useState(false);
  const [isDeleting, setIsDeleting] = useState(false);
  const [agentToDelete, setAgentToDelete] = useState<{ id: string; name: string } | null>(null);
  const [selectedAgentId, setSelectedAgentId] = useState<string | null>(null);

  const isAdmin = userRole ? isAdminRole(userRole) : false;

  const handleAddAgent = () => {
    if (selectedAgentId) {
      setSelectedAgentId(null);
    }
    setIsAddModalVisible(true);
  };

  const handleCloseModal = () => {
    setIsAddModalVisible(false);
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
      list.refresh({ id: agentToDelete.id, version: null });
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

      {(isAdmin || changes) && (
        <div className="flex flex-wrap gap-2">
          {isAdmin && (
            <Button onClick={handleAddAgent} disabled={!accessToken}>
              <Plus />
              {t("agents.panel.addAgent")}
            </Button>
          )}
          {changes && (
            <AgentChanges
              {...changes}
              admin={isProxyAdminRole(userRole ?? "")}
              teams={teams}
              agents={list.rows}
              listFailed={list.failed}
              onReload={(commit) => {
                if (commit?.id === selectedAgentId) setSelectedAgentId(null);
                list.refresh(commit);
              }}
            />
          )}
        </div>
      )}
      {list.failed && (
        <div role="alert">
          {t("agents.changes.listFailed")}
          <Button variant="link" onClick={() => list.refresh()}>
            {t("agents.changes.retry")}
          </Button>
        </div>
      )}

      {selectedAgentId ? (
        <AgentInfoView
          agentId={selectedAgentId}
          onClose={() => setSelectedAgentId(null)}
          accessToken={accessToken}
          isAdmin={isAdmin}
          onSaved={list.refresh}
        />
      ) : (
        <AgentsTable
          agents={list.rows}
          isLoading={list.initial}
          isAdmin={isAdmin}
          healthCheckEnabled={list.health}
          isHealthCheckLoading={list.refreshing}
          onHealthCheckToggle={(health) => list.refresh(undefined, health)}
          onAgentClick={(id) => setSelectedAgentId(id)}
          onDeleteClick={handleDeleteClick}
        />
      )}

      <AddAgentForm
        visible={isAddModalVisible}
        onClose={handleCloseModal}
        accessToken={accessToken}
        onSuccess={list.refresh}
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

export default AgentsPanel;
