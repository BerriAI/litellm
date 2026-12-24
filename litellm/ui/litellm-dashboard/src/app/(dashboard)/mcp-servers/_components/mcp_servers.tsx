import { isProxyAdminRole } from "@/utils/roles";
import { useControlPlane } from "@/contexts/ControlPlaneContext";
import { ControlPlaneActionTooltip } from "@/components/ControlPlaneShared";
import { PageContent } from "@/components/shared/Page";
import { PageHeader, PageHeaderTitle, PageHeaderDescription, PageHeaderControls } from "@/components/shared/PageHeader";
import type { ParseKeys } from "i18next";
import { CircleHelp, Plug, Search, Server } from "lucide-react";
import Link from "next/link";
import { Badge } from "@/components/ui/badge";
import { Button, buttonVariants } from "@/components/ui/button";
import { InputGroup, InputGroupAddon, InputGroupInput } from "@/components/ui/input-group";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from "@/components/ui/tooltip";
import { UiLoadingSpinner } from "@/components/ui/ui-loading-spinner";
import {
  AlertDialog,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import React, { useState, useMemo } from "react";
import { useQuery } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import { useMCPServers } from "@/app/(dashboard)/hooks/mcpServers/useMCPServers";
import { useMCPServerHealth } from "@/app/(dashboard)/hooks/mcpServers/useMCPServerHealth";
import { useMyPermissions } from "@/app/(dashboard)/hooks/roles/useMyPermissions";
import { Alert, AlertTitle } from "@/components/shared/Alert";
import { toast } from "@/lib/toast";
import { deleteMCPServer } from "@/components/networking";
import { MCPManagementTabPanels } from "./MCPManagementTabPanels";
import { MCPToolsetsTab } from "./MCPToolsetsTab";
import CreateMCPServer from "./CreateMCPServer";
import ImportMCPServers from "./ImportMCPServers";
import MCPServerCard from "./MCPServerCard";
import { canDeleteServer, canTestConnection, groupsForNewServer, mcpPageAccess } from "./mcpAccess";
import { useMcpStdioEnabled } from "./StdioAvailability";
import { MCPServerView } from "./mcp_server_view";
import type {
  DiscoverableMCPServer,
  MCPServer,
  MCPServerProps,
  MCPUserEnvVarsStatus,
  Team,
} from "@/components/mcp_tools/types";
import MCPDiscovery from "./mcp_discovery";
import { useVendorClientSetup } from "./VendorClient/VendorClientSetup";
import { ByokCredentialModal } from "@/components/mcp_tools/ByokCredentialModal";
import { uiHref } from "@/utils/uiHref";
import { cn } from "@/lib/cva.config";
import UserEnvVarsModal from "./UserEnvVarsModal";
import { listMCPUserEnvVarStatus } from "@/components/networking";
import { type McpServerSortKey, useMcpServersUrlState } from "./useMcpServersUrlState";

const SORT_OPTIONS: { value: McpServerSortKey; labelKey: ParseKeys }[] = [
  { value: "created_desc", labelKey: "mcpServers.servers.sort.options.createdDesc" },
  { value: "updated_desc", labelKey: "mcpServers.servers.sort.options.updatedDesc" },
  { value: "name_asc", labelKey: "mcpServers.servers.sort.options.nameAsc" },
  { value: "health", labelKey: "mcpServers.servers.sort.options.health" },
];

const HEALTH_RANK: Record<string, number> = {
  unhealthy: 0,
  unknown: 1,
  reachable: 2,
  healthy: 3,
};

const compareByName = (a: MCPServer, b: MCPServer): number => {
  const nameA = (a.server_name || a.alias || a.server_id).toLowerCase();
  const nameB = (b.server_name || b.alias || b.server_id).toLowerCase();
  return nameA.localeCompare(nameB) || a.server_id.localeCompare(b.server_id);
};

const compareByTimestampDesc = (a: string | null | undefined, b: string | null | undefined): number => {
  const ta = a ? new Date(a).getTime() : 0;
  const tb = b ? new Date(b).getTime() : 0;
  return tb - ta;
};

export const compareServers = (a: MCPServer, b: MCPServer, sort: McpServerSortKey): number => {
  switch (sort) {
    case "name_asc":
      return compareByName(a, b);
    case "updated_desc":
      return compareByTimestampDesc(a.updated_at, b.updated_at) || compareByName(a, b);
    case "health": {
      const ra = HEALTH_RANK[a.status ?? "unknown"] ?? 1;
      const rb = HEALTH_RANK[b.status ?? "unknown"] ?? 1;
      if (ra !== rb) return ra - rb;
      return compareByTimestampDesc(a.created_at, b.created_at) || compareByName(a, b);
    }
    case "created_desc":
    default:
      return compareByTimestampDesc(a.created_at, b.created_at) || compareByName(a, b);
  }
};

type AccessGroupEntry = string | { name?: string } | null;

const accessGroupName = (group: AccessGroupEntry) => (typeof group === "string" ? group : group?.name);

const inAccessGroup = (server: MCPServer, group: string): boolean =>
  (server.mcp_access_groups ?? []).some((entry: AccessGroupEntry) => accessGroupName(entry) === group);

function DeleteServerDialog({
  open,
  onOpenChange,
  server,
  isDeleting,
  onConfirm,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  server: MCPServer | undefined;
  isDeleting: boolean;
  onConfirm: () => Promise<void>;
}) {
  const { t } = useTranslation();
  return (
    <AlertDialog open={open} onOpenChange={onOpenChange}>
      <AlertDialogContent>
        <AlertDialogHeader>
          <AlertDialogTitle>{t("mcpServers.servers.deleteDialog.title")}</AlertDialogTitle>
        </AlertDialogHeader>
        <div className="space-y-4">
          <p className="text-sm text-muted-foreground">{t("mcpServers.servers.deleteDialog.body")}</p>

          {server && (
            <dl className="mt-3 space-y-1 rounded-lg border border-border bg-muted p-4">
              {server.server_name && (
                <div className="flex gap-2">
                  <dt className="text-sm text-muted-foreground">{t("mcpServers.servers.deleteDialog.fields.name")}</dt>
                  <dd className="text-sm font-semibold">{server.server_name}</dd>
                </div>
              )}
              <div className="flex gap-2">
                <dt className="text-sm text-muted-foreground">{t("mcpServers.servers.deleteDialog.fields.id")}</dt>
                <dd className="font-mono text-xs">{server.server_id}</dd>
              </div>
              {server.url && (
                <div className="flex gap-2">
                  <dt className="text-sm text-muted-foreground">{t("mcpServers.servers.deleteDialog.fields.url")}</dt>
                  <dd className="font-mono text-xs break-all">{server.url}</dd>
                </div>
              )}
            </dl>
          )}
        </div>
        <AlertDialogFooter>
          <AlertDialogCancel disabled={isDeleting}>{t("mcpServers.servers.deleteDialog.cancel")}</AlertDialogCancel>
          <Button variant="destructive" disabled={isDeleting} onClick={onConfirm}>
            {isDeleting ? t("mcpServers.servers.deleteDialog.deleting") : t("mcpServers.servers.deleteDialog.delete")}
          </Button>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  );
}

function PermissionsUnavailable({ shown }: { shown: boolean }) {
  const { t } = useTranslation();
  if (!shown) return null;
  return (
    <Alert variant="warning">
      <AlertTitle>{t("mcpServers.servers.permissionsUnavailable")}</AlertTitle>
    </Alert>
  );
}

const useMcpAccess = (userRole: string | null, isViewOnly: boolean) => {
  const controlPlane = useControlPlane();
  const { permissions, isError, isUnsupported } = useMyPermissions();
  const access = mcpPageAccess(userRole, permissions, { isViewOnly });
  const newServer = isError ? {} : { editable: groupsForNewServer(access) };
  const canAddServer = isError ? access.isAdmin : access.canAddServer;
  const canViewActivity = !controlPlane && !isUnsupported && access.canViewActivity;
  const deletesAny = access.isAdmin && !isViewOnly;
  const offersDelete = (server: MCPServer): boolean => {
    if (server.is_config) return false;
    return deletesAny || canDeleteServer(server, permissions);
  };
  const permissionsUnavailable = isError;
  const remoteOnly = newServer.editable?.has("proxy_admin") === false;
  const granted = { canAddServer, canViewActivity, deletesAny, newServer, offersDelete, remoteOnly };
  return { ...access, ...granted, permissions, permissionsUnavailable };
};

// The routes that add or change servers refuse everyone else, so nobody else is offered their controls
const canWriteServers = (userRole: string | null, isViewOnly: boolean) =>
  isProxyAdminRole(userRole ?? "") && !isViewOnly;

const canEditHere = (userRole: string | null, isViewOnly: boolean, controlPlane: object | null) =>
  canWriteServers(userRole, isViewOnly) && controlPlane === null;

const MCPServers: React.FC<MCPServerProps> = ({ accessToken, userRole, userID, isViewOnly = false }) => {
  const { t } = useTranslation();
  const controlPlane = useControlPlane();
  const writeDenied = Boolean(controlPlane && !controlPlane.canWrite);
  const { data: mcpServers, isLoading: isLoadingServers, refetch } = useMCPServers();

  // Fetch health status for all servers
  const {
    data: healthStatuses,
    isLoading: isLoadingHealth,
    recheckServerHealth,
    recheckingServerIds,
  } = useMCPServerHealth();

  // Merge health status data into servers
  const serversWithHealth = useMemo(() => {
    if (!mcpServers) return [];
    if (!healthStatuses) return mcpServers;

    const healthMap = new Map(healthStatuses.map((h) => [h.server_id, h.status]));

    return mcpServers.map((server) => {
      const healthStatus = healthMap.get(server.server_id);
      return {
        ...server,
        status: healthStatus ? (healthStatus as MCPServer["status"]) : server.status,
      };
    });
  }, [mcpServers, healthStatuses]);

  const access = useMcpAccess(userRole, isViewOnly);
  const { isAdmin, canViewLiveConnections, permissions, permissionsUnavailable } = access;
  const recheckFor = (serverId: string) =>
    canTestConnection(serverId, permissions, healthStatuses) ? () => recheckServerHealth(serverId) : undefined;
  const {
    tab,
    setTab,
    team: selectedTeam,
    setTeam,
    accessGroup: selectedMcpAccessGroup,
    setAccessGroup,
    search: searchQuery,
    setSearch,
    sort: sortKey,
    setSort,
    selectedServerId,
    selectedServer,
    editServer,
    openServer,
    closeServer,
    envVarsDeepLinkId,
    clearEnvVarsDeepLink,
  } = useMcpServersUrlState(access, serversWithHealth, mcpServers !== undefined);
  const [serverIdToDelete, setServerToDelete] = useState<string | null>(null);
  const [isDeleteModalOpen, setIsDeleteModalOpen] = useState(false);
  const [isModalVisible, setModalVisible] = useState(false);
  const [isDiscoveryVisible, setDiscoveryVisible] = useState(false);
  const [isImportVisible, setImportVisible] = useState(false);
  const [prefillData, setPrefillData] = useState<DiscoverableMCPServer | null>(null);
  const [isDeletingServer, setIsDeletingServer] = useState(false);
  const [byokModalServer, setByokModalServer] = useState<MCPServer | null>(null);
  const [envVarsModalServer, setEnvVarsModalServer] = useState<MCPServer | null>(null);
  const isInternalUser = userRole === "Internal User";

  const stdioEnabled = useMcpStdioEnabled();

  // Single bulk fetch of this user's per-server env-var status. Drives the
  // red "N user fields missing" footer on each card with no per-row request.
  const { data: envVarStatuses, refetch: refetchEnvVarStatus } = useQuery<MCPUserEnvVarsStatus[]>({
    queryKey: ["mcpUserEnvVarStatus"],
    queryFn: () => listMCPUserEnvVarStatus(accessToken!),
    enabled: !controlPlane && !!accessToken,
  });

  // Per-server list of per-user fields this user still needs to fill in.
  const missingFieldsByServer = useMemo(() => {
    const map: Record<string, string[]> = {};
    for (const status of envVarStatuses ?? []) {
      map[status.server_id] = (status.required ?? []).filter((spec) => !spec.is_set).map((spec) => spec.name);
    }
    return map;
  }, [envVarStatuses]);

  const serversWithUserFields = useMemo(
    () =>
      new Set((envVarStatuses ?? []).filter((status) => (status.required ?? []).length > 0).map((s) => s.server_id)),
    [envVarStatuses],
  );

  const deepLinkServer = useMemo(
    () => (envVarsDeepLinkId ? serversWithHealth.find((s) => s.server_id === envVarsDeepLinkId) ?? null : null),
    [envVarsDeepLinkId, serversWithHealth],
  );
  const activeEnvVarsServer = controlPlane ? null : envVarsModalServer ?? deepLinkServer;

  // Get unique teams from all servers
  const uniqueTeams = React.useMemo(() => {
    if (!serversWithHealth) return [];
    const teamsSet = new Set<string>();
    const uniqueTeamsArray: Team[] = [];
    serversWithHealth.forEach((server: MCPServer) => {
      if (server.teams) {
        server.teams.forEach((team: Team) => {
          const teamKey = team.team_id;
          if (!teamsSet.has(teamKey)) {
            teamsSet.add(teamKey);
            uniqueTeamsArray.push(team);
          }
        });
      }
    });
    return uniqueTeamsArray;
  }, [serversWithHealth]);

  // Get unique MCP access groups from all servers
  const teamSelectItems = React.useMemo(
    () => ({
      all: isInternalUser
        ? t("mcpServers.servers.filters.team.allAvailableServers")
        : t("mcpServers.servers.filters.team.allServers"),
      personal: t("mcpServers.servers.filters.team.personal"),
      ...Object.fromEntries(uniqueTeams.map((team) => [team.team_id, team.team_alias || team.team_id])),
    }),
    [isInternalUser, uniqueTeams, t],
  );

  const uniqueMcpAccessGroups = React.useMemo(() => {
    if (!serversWithHealth) return [];
    return Array.from(
      new Set(
        serversWithHealth
          .flatMap((server) => server.mcp_access_groups)
          .filter((group): group is string => group != null),
      ),
    );
  }, [serversWithHealth]);

  const accessGroupSelectItems = React.useMemo(
    () => ({
      all: t("mcpServers.servers.filters.accessGroup.all"),
      ...Object.fromEntries(uniqueMcpAccessGroups.map((group) => [group, group])),
    }),
    [uniqueMcpAccessGroups, t],
  );

  const sortOptions = useMemo(() => SORT_OPTIONS.map(({ value, labelKey }) => ({ value, label: t(labelKey) })), [t]);

  const filteredServers = useMemo(() => {
    if (selectedTeam === "personal") return [];
    return serversWithHealth
      .filter((server) => selectedTeam === "all" || server.teams?.some((team) => team.team_id === selectedTeam))
      .filter((server) => selectedMcpAccessGroup === "all" || inAccessGroup(server, selectedMcpAccessGroup));
  }, [serversWithHealth, selectedTeam, selectedMcpAccessGroup]);

  // Search + sort layer applied on top of the team/access-group filters.
  const displayedServers = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    const matches = q
      ? filteredServers.filter((s) => {
          const name = (s.server_name || "").toLowerCase();
          const alias = (s.alias || "").toLowerCase();
          const url = (s.url || "").toLowerCase();
          const id = s.server_id.toLowerCase();
          return [name, alias, url, id].some((value) => value.includes(q));
        })
      : filteredServers;
    return [...matches].sort((a, b) => compareServers(a, b, sortKey));
  }, [filteredServers, searchQuery, sortKey]);

  function handleDelete(server_id: string) {
    setServerToDelete(server_id);
    setIsDeleteModalOpen(true);
  }

  const confirmDelete = async () => {
    if (serverIdToDelete == null || accessToken == null) {
      return;
    }
    try {
      setIsDeletingServer(true);
      await deleteMCPServer(accessToken, serverIdToDelete);
      toast.success(t("mcpServers.servers.toasts.deleted"));
      if (selectedServerId === serverIdToDelete) {
        closeServer();
      }
      refetch();
    } catch (error) {
      console.error("Error deleting the mcp server:", error);
      if (!access.deletesAny) toast.fromError(error);
    } finally {
      setIsDeletingServer(false);
      setIsDeleteModalOpen(false);
      setServerToDelete(null);
    }
  };

  const cancelDelete = () => {
    setIsDeleteModalOpen(false);
    setServerToDelete(null);
  };

  // Find the server to delete from the servers list
  const serverToDelete = mcpServers?.find((server) => server.server_id === serverIdToDelete);

  const handleCreateSuccess = () => {
    setModalVisible(false);
    refetch();
  };

  const handleBack = React.useCallback(() => {
    closeServer();
    refetch();
  }, [closeServer, refetch]);

  const vendorClientOptions = {
    accessToken,
    servers: mcpServers,
    canEdit: canEditHere(userRole, isViewOnly, controlPlane),
    onSaved: refetch,
  };
  const vendorClient = useVendorClientSetup(vendorClientOptions);

  if (!accessToken || !userRole || !userID) {
    return <div className="p-6 text-center text-muted-foreground">{t("mcpServers.servers.missingAuth")}</div>;
  }

  const renderHeader = () => (
    <PageHeader>
      <PageHeaderTitle>
        <Server />
        {t("mcpServers.servers.header.title")}
        {filteredServers.length > 0 && <Badge variant="secondary">{filteredServers.length}</Badge>}
      </PageHeaderTitle>
      <PageHeaderDescription>{t("mcpServers.servers.header.subtitle")}</PageHeaderDescription>
      <PageHeaderControls className="flex-wrap">
        {controlPlane ? (
          <ControlPlaneActionTooltip reason={t("controlPlane.actionUnavailable")}>
            <Button variant="outline" disabled>
              <Plug />
              {t("mcpServers.servers.header.myConnections")}
            </Button>
          </ControlPlaneActionTooltip>
        ) : (
          <Link href={uiHref("connect")} className={cn(buttonVariants({ variant: "outline" }), "shrink-0")}>
            <Plug />
            {t("mcpServers.servers.header.myConnections")}
          </Link>
        )}
        {access.canAddServer || controlPlane ? (
          <>
            <ControlPlaneActionTooltip
              reason={writeDenied ? t("controlPlane.requiresScope", { scope: "proxy:write" }) : undefined}
            >
              <Button
                className="shrink-0"
                variant="secondary"
                disabled={writeDenied}
                onClick={() => setImportVisible(true)}
              >
                {t("mcpServers.servers.header.importFromJson")}
              </Button>
            </ControlPlaneActionTooltip>
            <ControlPlaneActionTooltip
              reason={writeDenied ? t("controlPlane.requiresScope", { scope: "proxy:write" }) : undefined}
            >
              <Button
                className="shrink-0"
                disabled={writeDenied}
                onClick={() => (controlPlane ? setModalVisible(true) : setDiscoveryVisible(true))}
              >
                {t("mcpServers.servers.header.addServer")}
              </Button>
            </ControlPlaneActionTooltip>
          </>
        ) : (
          <Button
            className="shrink-0"
            onClick={() => {
              setPrefillData(null);
              setModalVisible(true);
            }}
            variant="secondary"
          >
            {t("mcpServers.servers.header.submitServer")}
          </Button>
        )}
      </PageHeaderControls>
    </PageHeader>
  );

  const renderTabList = () => (
    <TabsList variant="line" className="h-auto w-full justify-start overflow-x-auto rounded-none border-b p-0">
      <TabsTrigger value="servers" className="flex-none rounded-none px-4 py-2">
        {t("mcpServers.servers.tabs.allServers")}
      </TabsTrigger>
      <TabsTrigger value="toolsets" className="flex-none rounded-none px-4 py-2">
        {t("mcpServers.servers.tabs.toolsets")}
      </TabsTrigger>
      <TabsTrigger
        value="connect"
        className="flex-none rounded-none px-4 py-2"
        disabled={Boolean(controlPlane)}
        title={controlPlane ? t("controlPlane.actionUnavailable") : undefined}
      >
        {t("mcpServers.servers.tabs.connect")}
      </TabsTrigger>
      {isAdmin && !controlPlane && (
        <>
          <TabsTrigger value="semantic-filter" className="flex-none rounded-none px-4 py-2">
            {t("mcpServers.servers.tabs.semanticFilter")}
          </TabsTrigger>

          <TabsTrigger value="tool-search" className="flex-none rounded-none px-4 py-2">
            {t("mcpServers.servers.tabs.toolSearch")}
          </TabsTrigger>

          <TabsTrigger value="network-settings" className="flex-none rounded-none px-4 py-2">
            {t("mcpServers.servers.tabs.networkSettings")}
          </TabsTrigger>
        </>
      )}
      {access.canReadSubmissions && !controlPlane && (
        <TabsTrigger value="submitted" className="flex-none rounded-none px-4 py-2">
          {t("mcpServers.servers.tabs.submitted")}
        </TabsTrigger>
      )}
      {canViewLiveConnections && !controlPlane && (
        <TabsTrigger value="connections" className="flex-none rounded-none px-4 py-2">
          {t("mcpServers.servers.tabs.liveConnections")}
        </TabsTrigger>
      )}
      {access.canViewActivity && (
        <TabsTrigger value="activity" className="flex-none rounded-none px-4 py-2">
          {t("mcpServers.servers.tabs.activity")}
        </TabsTrigger>
      )}
    </TabsList>
  );

  return (
    <TooltipProvider>
      <PageContent>
        <DeleteServerDialog
          open={isDeleteModalOpen}
          onOpenChange={(open) => !open && cancelDelete()}
          server={serverToDelete}
          isDeleting={isDeletingServer}
          onConfirm={confirmDelete}
        />
        <CreateMCPServer
          userRole={userRole}
          addsDirectly={access.canAddServer}
          {...access.newServer}
          userID={userID}
          accessToken={accessToken}
          onCreateSuccess={handleCreateSuccess}
          isModalVisible={isModalVisible}
          setModalVisible={setModalVisible}
          availableAccessGroups={uniqueMcpAccessGroups}
          existingServers={mcpServers}
          prefillData={prefillData}
          stdioEnabled={stdioEnabled}
          onBackToDiscovery={
            controlPlane
              ? undefined
              : () => {
                  setModalVisible(false);
                  setPrefillData(null);
                  setDiscoveryVisible(true);
                }
          }
        />
        {renderHeader()}
        <PermissionsUnavailable shown={permissionsUnavailable} />
        <ImportMCPServers
          accessToken={accessToken}
          open={isImportVisible}
          onClose={() => setImportVisible(false)}
          onImported={() => refetch()}
          showsRefusal={access.remoteOnly}
        />
        <MCPDiscovery
          isVisible={isDiscoveryVisible}
          onClose={() => setDiscoveryVisible(false)}
          onSelectServer={(server: DiscoverableMCPServer) => {
            setPrefillData(server);
            setDiscoveryVisible(false);
            setModalVisible(true);
          }}
          onCustomServer={() => {
            setPrefillData(null);
            setDiscoveryVisible(false);
            setModalVisible(true);
          }}
          accessToken={accessToken}
          onInstalled={refetch}
          canInstall={canWriteServers(userRole, isViewOnly)}
          remoteOnly={access.remoteOnly}
          existing={mcpServers ?? []}
          accessGroups={uniqueMcpAccessGroups}
          onAddClient={(client) => {
            setDiscoveryVisible(false);
            vendorClient.open(client);
          }}
        />
        <Tabs
          value={controlPlane && tab !== "toolsets" ? "servers" : tab}
          onValueChange={setTab}
          className="w-full gap-6"
        >
          {renderTabList()}
          <TabsContent value="servers" keepMounted>
            {selectedServer ? (
              <MCPServerView
                key={selectedServer.server_id}
                mcpServer={selectedServer}
                onBack={handleBack}
                isProxyAdmin={isAdmin}
                permissions={permissions}
                isEditing={editServer}
                accessToken={accessToken}
                userID={userID}
                userRole={userRole}
                isViewOnly={isViewOnly}
                availableAccessGroups={uniqueMcpAccessGroups}
                existingServers={mcpServers}
                stdioEnabled={stdioEnabled}
              />
            ) : (
              <div className="w-full h-full">
                <div className="w-full">
                  <div className="flex flex-col space-y-4">
                    <div className="flex items-center gap-6 rounded-lg border border-border bg-card px-4 py-3">
                      <div className="flex items-center gap-2">
                        <p className="text-sm font-medium whitespace-nowrap text-muted-foreground">
                          {t("mcpServers.servers.filters.team.label")}
                        </p>
                        <Select
                          items={teamSelectItems}
                          value={selectedTeam}
                          onValueChange={(v: string | null) => setTeam(v)}
                        >
                          <SelectTrigger className="w-55" aria-label={t("mcpServers.servers.filters.team.label")}>
                            <SelectValue />
                          </SelectTrigger>
                          <SelectContent>
                            <SelectItem value="all">{teamSelectItems.all}</SelectItem>
                            <SelectItem value="personal">{t("mcpServers.servers.filters.team.personal")}</SelectItem>
                            {uniqueTeams.map((team) => (
                              <SelectItem key={team.team_id} value={team.team_id}>
                                {team.team_alias || team.team_id}
                              </SelectItem>
                            ))}
                          </SelectContent>
                        </Select>
                      </div>
                      <div className="h-6 w-px bg-border" />
                      <div className="flex items-center gap-2">
                        <p className="flex items-center text-sm font-medium whitespace-nowrap text-muted-foreground">
                          {t("mcpServers.servers.filters.accessGroup.label")}
                          <Tooltip>
                            <TooltipTrigger
                              render={
                                <CircleHelp
                                  className="ml-1 size-3.5 text-muted-foreground"
                                  aria-label={t("mcpServers.servers.filters.accessGroup.helpLabel")}
                                />
                              }
                            />
                            <TooltipContent>{t("mcpServers.servers.filters.accessGroup.help")}</TooltipContent>
                          </Tooltip>
                        </p>
                        <Select
                          items={accessGroupSelectItems}
                          value={selectedMcpAccessGroup}
                          onValueChange={(v: string | null) => setAccessGroup(v)}
                        >
                          <SelectTrigger
                            className="w-55"
                            aria-label={t("mcpServers.servers.filters.accessGroup.label")}
                          >
                            <SelectValue />
                          </SelectTrigger>
                          <SelectContent>
                            <SelectItem value="all">{t("mcpServers.servers.filters.accessGroup.all")}</SelectItem>
                            {uniqueMcpAccessGroups.map((group) => (
                              <SelectItem key={group} value={group}>
                                {group}
                              </SelectItem>
                            ))}
                          </SelectContent>
                        </Select>
                      </div>
                    </div>
                  </div>
                </div>
                <div className="mt-4 flex flex-wrap items-center gap-3">
                  <InputGroup className="max-w-80">
                    <InputGroupAddon>
                      <Search className="size-4 text-muted-foreground" />
                    </InputGroupAddon>
                    <InputGroupInput
                      placeholder={t("mcpServers.servers.searchPlaceholder")}
                      value={searchQuery}
                      onChange={(e) => setSearch(e.target.value)}
                    />
                  </InputGroup>
                  <div className="flex items-center gap-2">
                    <p className="text-sm font-medium whitespace-nowrap text-muted-foreground">
                      {t("mcpServers.servers.sort.label")}
                    </p>
                    <Select items={sortOptions} value={sortKey} onValueChange={(v: string | null) => setSort(v)}>
                      <SelectTrigger className="w-55">
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent>
                        {sortOptions.map((opt) => (
                          <SelectItem key={opt.value} value={opt.value}>
                            {opt.label}
                          </SelectItem>
                        ))}
                      </SelectContent>
                    </Select>
                  </div>
                  <div className="ml-auto text-xs text-muted-foreground">
                    {t("mcpServers.servers.resultCount", {
                      shown: displayedServers.length,
                      total: filteredServers.length,
                    })}
                  </div>
                </div>
                <div className="mt-4 w-full">
                  {isLoadingServers ? (
                    <div className="flex items-center justify-center gap-3 rounded-lg border border-dashed border-border bg-card p-12">
                      <UiLoadingSpinner className="size-6 text-muted-foreground" />
                      <p className="text-sm text-muted-foreground">{t("mcpServers.servers.loading")}</p>
                    </div>
                  ) : displayedServers.length === 0 ? (
                    <div className="rounded-lg border border-dashed border-border bg-card p-12 text-center">
                      <p className="text-sm text-muted-foreground">
                        {filteredServers.length === 0
                          ? t("mcpServers.servers.empty.noServers")
                          : t("mcpServers.servers.empty.noMatches")}
                      </p>
                    </div>
                  ) : (
                    <div
                      data-testid="mcp-servers-grid"
                      className="grid auto-rows-fr grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3"
                    >
                      {displayedServers.map((server) => (
                        <MCPServerCard
                          key={server.server_id}
                          server={server}
                          missingUserFields={missingFieldsByServer[server.server_id]}
                          hasUserFields={serversWithUserFields.has(server.server_id)}
                          isLoadingHealth={isLoadingHealth}
                          isRechecking={recheckingServerIds?.has(server.server_id)}
                          onClick={() => openServer(server.server_id)}
                          onRecheckHealth={recheckFor(server.server_id)}
                          onByokConnect={!controlPlane && server.is_byok ? () => setByokModalServer(server) : undefined}
                          onOpenFillFields={() => setEnvVarsModalServer(server)}
                          onDelete={access.offersDelete(server) ? () => handleDelete(server.server_id) : undefined}
                          onAddOAuthClient={vendorClient.addClientFor(server)}
                          stdioEnabled={stdioEnabled}
                        />
                      ))}
                    </div>
                  )}
                </div>
              </div>
            )}
          </TabsContent>
          {controlPlane ? (
            <TabsContent value="toolsets">
              <MCPToolsetsTab accessToken={accessToken} userRole={userRole} />
            </TabsContent>
          ) : (
            <MCPManagementTabPanels
              accessToken={accessToken}
              userRole={userRole}
              isViewOnly={isViewOnly}
              access={access}
              userId={userID}
            />
          )}
        </Tabs>

        {byokModalServer && (
          <ByokCredentialModal
            server={byokModalServer}
            open={!!byokModalServer}
            onClose={() => setByokModalServer(null)}
            onSuccess={(_serverId) => {
              refetch();
              setByokModalServer(null);
            }}
          />
        )}

        {vendorClient.dialog}
        {/* Per-user env-var fill modal — backed by /v1/mcp/server/{id}/user-env-vars */}
        <UserEnvVarsModal
          server={activeEnvVarsServer}
          open={!!activeEnvVarsServer}
          accessToken={accessToken}
          onClose={() => {
            setEnvVarsModalServer(null);
            clearEnvVarsDeepLink();
          }}
          onSaved={() => {
            // Refresh the bulk status so the red "N user fields missing" footer
            // on each card clears once the user has filled in their values.
            refetchEnvVarStatus();
          }}
        />
      </PageContent>
    </TooltipProvider>
  );
};

export default MCPServers;
