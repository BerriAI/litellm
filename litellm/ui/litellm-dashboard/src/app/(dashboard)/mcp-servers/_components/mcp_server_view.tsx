import React, { useState } from "react";
import { useTranslation } from "react-i18next";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { mcpServersKeys } from "@/app/(dashboard)/hooks/mcpServers/useMCPServers";
import { ArrowLeft, Eye, EyeOff } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Switch } from "@/components/ui/switch";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { setMCPServerDisabled } from "@/components/networking";
import { toast } from "@/lib/toast";

import { MCPServer, TRANSPORT, handleTransport, handleAuth } from "@/components/mcp_tools/types";
// TODO: Move Tools viewer from index file
import { MCPToolsViewer } from ".";
import { useControlPlane } from "@/contexts/ControlPlaneContext";
import { ControlPlaneActionTooltip } from "@/components/ControlPlaneShared";
import MCPServerEdit, { EDIT_OAUTH_UI_STATE_KEY } from "./mcp_server_edit";
import { MCPServerUserCredentialsPanel } from "./MCPServerUserCredentialsPanel";
import { getSecureItem } from "@/utils/secureStorage";
import { isProxyAdminRole, isProxyAdminTierRole } from "@/utils/roles";
import MCPServerCostDisplay from "./mcp_server_cost_display";
import { StdioDisabledBanner } from "./StdioAvailability";
import { getMaskedAndFullUrl, getMCPNetworkAccess } from "./utils";
import { copyToClipboard as utilCopyToClipboard } from "@/utils/dataUtils";
import { CheckIcon, CopyIcon } from "lucide-react";
import { useMcpServerTab } from "./useMcpServersUrlState";

interface MCPServerViewProps {
  mcpServer: MCPServer;
  onBack: () => void;
  isProxyAdmin: boolean;
  isEditing: boolean;
  accessToken: string | null;
  userRole: string | null;
  userID: string | null;
  isViewOnly?: boolean;
  availableAccessGroups: string[];
  existingServers?: MCPServer[];
  stdioEnabled?: boolean;
}

function isReturningFromEditOAuth(isProxyAdmin: boolean, serverId: string): boolean {
  if (typeof window === "undefined" || !isProxyAdmin) {
    return false;
  }
  const stored = getSecureItem(EDIT_OAUTH_UI_STATE_KEY);
  if (!stored) {
    return false;
  }
  try {
    return JSON.parse(stored)?.serverId === serverId;
  } catch {
    return false;
  }
}

export const MCPServerView: React.FC<MCPServerViewProps> = ({
  mcpServer,
  onBack,
  isEditing,
  isProxyAdmin,
  accessToken,
  userRole,
  userID,
  isViewOnly = false,
  availableAccessGroups,
  existingServers,
  stdioEnabled = true,
}) => {
  const { t } = useTranslation();
  const controlPlane = useControlPlane();
  const queryClient = useQueryClient();
  const canChangeAvailability = isProxyAdmin && !isViewOnly;
  const availabilityEditable = !mcpServer.is_config || mcpServer.config_availability_editable === true;
  const canEdit = canChangeAvailability && !mcpServer.is_config;
  const [editing, setEditing] = useState(() => isEditing || isReturningFromEditOAuth(canEdit, mcpServer.server_id));
  const [showFullUrl, setShowFullUrl] = useState(false);
  const networkAccess = getMCPNetworkAccess(mcpServer, t);
  const [copiedStates, setCopiedStates] = useState<Record<string, boolean>>({});
  const canViewUserCredentials = !controlPlane && userRole !== null && isProxyAdminTierRole(userRole);
  const [serverTab, setServerTab] = useMcpServerTab({
    isProxyAdmin,
    canViewUserCredentials,
    canViewTools: !controlPlane,
  });
  const editFormShowsStdioBanner = serverTab === "settings" && editing && canEdit;
  const showStdioBanner = mcpServer.transport === TRANSPORT.STDIO && !stdioEnabled && !editFormShowsStdioBanner;
  const canRevokeUserCredentials = userRole !== null && isProxyAdminRole(userRole) && !isViewOnly;
  const disabled = mcpServer.mcp_info?.disabled === true;
  const availabilityMutation = useMutation({
    mutationFn: ({ token, nextDisabled }: { token: string; nextDisabled: boolean }) =>
      setMCPServerDisabled(token, mcpServer.server_id, nextDisabled),
    onSuccess: async (_, { nextDisabled }) => {
      queryClient.setQueriesData<MCPServer[]>({ queryKey: mcpServersKeys.lists() }, (servers) =>
        servers?.map((server) =>
          server.server_id === mcpServer.server_id
            ? {
                ...server,
                mcp_info: {
                  server_name: server.server_name ?? server.alias ?? server.server_id,
                  ...server.mcp_info,
                  disabled: nextDisabled,
                },
              }
            : server,
        ),
      );
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: mcpServersKeys.all }),
        queryClient.invalidateQueries({ queryKey: ["mcpTools", mcpServer.server_id] }),
      ]);
    },
    onError: () => toast.error(t("mcpServers.serverView.availability.error")),
  });

  const handleSuccess = (updated: MCPServer) => {
    void queryClient.invalidateQueries({ queryKey: mcpServersKeys.all });
    void queryClient.invalidateQueries({ queryKey: ["mcpTools", updated.server_id] });
    setEditing(false);
    onBack();
  };

  const urlValue = mcpServer.url ?? "";
  const { maskedUrl, hasToken } = urlValue ? getMaskedAndFullUrl(urlValue) : { maskedUrl: "—", hasToken: false };

  const renderUrlWithToggle = (url: string | null | undefined, showFull: boolean) => {
    if (!url) return "—";
    if (!hasToken) return url;
    return showFull ? url : maskedUrl;
  };

  const copyToClipboard = async (text: string | null | undefined, key: string) => {
    const success = await utilCopyToClipboard(text);
    if (success) {
      setCopiedStates((prev) => ({ ...prev, [key]: true }));
      setTimeout(() => {
        setCopiedStates((prev) => ({ ...prev, [key]: false }));
      }, 2000);
    }
  };

  const getTransportBadge = (transport: string) => <Badge variant="outline">{transport.toUpperCase()}</Badge>;

  const getAuthBadge = (authType: string) => <Badge variant="outline">{authType}</Badge>;

  return (
    <div className="max-w-full p-4">
      <div className="mb-6">
        <Button variant="ghost" className="mb-4" onClick={onBack}>
          <ArrowLeft />
          {t("mcpServers.serverView.backToServers")}
        </Button>
        <div className="flex items-center gap-2">
          <h1 className="text-2xl font-semibold">
            {mcpServer.server_name || mcpServer.alias || t("mcpServers.serverView.unnamedServer")}
          </h1>
          <Button
            variant="ghost"
            size="icon-sm"
            aria-label={t("mcpServers.serverView.copyServerName")}
            onClick={() => copyToClipboard(mcpServer.server_name || mcpServer.alias, "mcp-server_name")}
          >
            {copiedStates["mcp-server_name"] ? <CheckIcon size={12} /> : <CopyIcon size={12} />}
          </Button>
          {mcpServer.alias && mcpServer.server_name && mcpServer.alias !== mcpServer.server_name && (
            <Badge variant="secondary" className="ml-2 font-mono">
              {mcpServer.alias}
            </Badge>
          )}
          {disabled && <Badge variant="destructive">{t("mcpServers.serverView.availability.disabled")}</Badge>}
        </div>
        <div className="mt-1 flex items-center gap-1.5">
          <p className="font-mono text-xs text-muted-foreground">{mcpServer.server_id}</p>
          <Button
            variant="ghost"
            size="icon-sm"
            aria-label={t("mcpServers.serverView.copyServerId")}
            onClick={() => copyToClipboard(mcpServer.server_id, "mcp-server-id")}
          >
            {copiedStates["mcp-server-id"] ? <CheckIcon size={10} /> : <CopyIcon size={10} />}
          </Button>
        </div>
        {mcpServer.description && <p className="mt-2 text-sm text-muted-foreground">{mcpServer.description}</p>}
      </div>

      {showStdioBanner && <StdioDisabledBanner />}

      <Tabs value={serverTab} onValueChange={setServerTab}>
        <TabsList variant="line" className="mb-4 h-auto w-full justify-start rounded-none border-b p-0">
          <TabsTrigger value="overview" className="flex-none rounded-none px-4 py-2">
            {t("mcpServers.serverView.tabs.overview")}
          </TabsTrigger>
          <ControlPlaneActionTooltip reason={controlPlane ? t("controlPlane.actionUnavailable") : undefined}>
            <TabsTrigger value="tools" className="flex-none rounded-none px-4 py-2" disabled={Boolean(controlPlane)}>
              {t("mcpServers.serverView.tabs.tools")}
            </TabsTrigger>
          </ControlPlaneActionTooltip>
          {isProxyAdmin && (
            <TabsTrigger value="settings" className="flex-none rounded-none px-4 py-2">
              {t("mcpServers.serverView.tabs.settings")}
            </TabsTrigger>
          )}
          {canViewUserCredentials && (
            <TabsTrigger value="user-credentials" className="flex-none rounded-none px-4 py-2">
              {t("mcpServers.serverView.tabs.userCredentials")}
            </TabsTrigger>
          )}
        </TabsList>

        {/* Overview Panel */}
        <TabsContent value="overview" keepMounted>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
            <Card className="p-4">
              <p className="text-xs font-medium tracking-wide text-muted-foreground uppercase">
                {t("mcpServers.serverView.overview.transport")}
              </p>
              <div className="mt-3">
                {getTransportBadge(handleTransport(mcpServer.transport ?? undefined, mcpServer.spec_path ?? undefined))}
              </div>
            </Card>

            <Card className="p-4">
              <p className="text-xs font-medium tracking-wide text-muted-foreground uppercase">
                {t("mcpServers.serverView.overview.authentication")}
              </p>
              <div className="mt-3">{getAuthBadge(handleAuth(mcpServer.auth_type ?? undefined))}</div>
            </Card>

            <Card className="p-4">
              <p className="text-xs font-medium tracking-wide text-muted-foreground uppercase">
                {t("mcpServers.serverView.overview.hostUrl")}
              </p>
              <div className="mt-3 flex items-center gap-2">
                <p className="overflow-wrap-anywhere font-mono text-sm break-all">
                  {renderUrlWithToggle(mcpServer.url, showFullUrl)}
                </p>
                {/* Only proxy admins may reveal the raw URL — non-admins
                    receive a sanitized server object from the backend
                    with `url=null`, but hide the toggle anyway as
                    defense-in-depth in case the URL ever leaks back
                    into the response. */}
                {hasToken && isProxyAdmin && (
                  <Button
                    variant="ghost"
                    size="icon-sm"
                    aria-label={
                      showFullUrl ? t("mcpServers.serverView.hideFullUrl") : t("mcpServers.serverView.showFullUrl")
                    }
                    onClick={() => setShowFullUrl(!showFullUrl)}
                  >
                    {showFullUrl ? <EyeOff /> : <Eye />}
                  </Button>
                )}
              </div>
            </Card>
          </div>
          <Card className="mt-4 p-4">
            <p className="text-xs font-medium tracking-wide text-muted-foreground uppercase">
              {t("mcpServers.serverView.overview.costConfiguration")}
            </p>
            <div className="mt-3">
              <MCPServerCostDisplay costConfig={mcpServer.mcp_info?.mcp_server_cost_info} />
            </div>
          </Card>
        </TabsContent>

        {/* Tool Panel */}
        {!controlPlane && (
          <TabsContent value="tools" keepMounted>
            {disabled ? (
              <p className="text-sm text-muted-foreground">{t("mcpServers.serverView.availability.description")}</p>
            ) : (
              <MCPToolsViewer
                serverId={mcpServer.server_id}
                accessToken={accessToken}
                auth_type={mcpServer.auth_type}
                oauth2_flow={mcpServer.oauth2_flow}
                delegate_auth_to_upstream={mcpServer.delegate_auth_to_upstream}
                dcr_bridge={mcpServer.dcr_bridge}
                tokenUrl={mcpServer.token_url}
                userRole={userRole}
                userID={userID}
                serverAlias={mcpServer.alias}
                extraHeaders={mcpServer.extra_headers}
              />
            )}
          </TabsContent>
        )}

        {/* Settings Panel */}
        <TabsContent value="settings" keepMounted>
          <Card className="p-6">
            <div className="mb-4 flex items-center justify-between">
              <h2 className="text-lg font-medium">{t("mcpServers.serverView.settings.title")}</h2>
              {editing && canEdit ? null : (
                <Button variant="outline" disabled={!canEdit} onClick={() => setEditing(true)}>
                  {t("mcpServers.serverView.settings.edit")}
                </Button>
              )}
            </div>
            {mcpServer.is_config && (
              <p className="mb-4 text-sm text-muted-foreground">
                {t("mcpServers.serverView.settings.definedInConfig")}
              </p>
            )}
            {canChangeAvailability && (
              <div className="mb-4 flex items-center justify-between gap-4 border-b pb-4">
                <div>
                  <label htmlFor="mcp-server-enabled" className="text-sm font-medium">
                    {t("mcpServers.serverView.availability.enabled")}
                  </label>
                  <p id="mcp-server-availability-description" className="text-sm text-muted-foreground">
                    {availabilityEditable
                      ? t("mcpServers.serverView.availability.description")
                      : t("mcpServers.serverView.availability.requiresMcpDatabase")}
                  </p>
                </div>
                <Switch
                  id="mcp-server-enabled"
                  aria-describedby="mcp-server-availability-description"
                  checked={!disabled}
                  disabled={!availabilityEditable || !accessToken || availabilityMutation.isPending}
                  onCheckedChange={(enabled) => {
                    if (accessToken) availabilityMutation.mutate({ token: accessToken, nextDisabled: !enabled });
                  }}
                />
              </div>
            )}
            {editing && canEdit ? (
              <MCPServerEdit
                mcpServer={mcpServer}
                accessToken={accessToken}
                userID={userID}
                onCancel={() => setEditing(false)}
                onSuccess={handleSuccess}
                availableAccessGroups={availableAccessGroups}
                existingServers={existingServers}
                stdioEnabled={stdioEnabled}
              />
            ) : (
              <div className="divide-y divide-border">
                <div className="grid grid-cols-3 gap-4 py-3">
                  <p className="text-sm font-medium text-muted-foreground">
                    {t("mcpServers.serverView.settings.fields.serverName")}
                  </p>
                  <div className="col-span-2 text-sm">
                    {mcpServer.server_name || <span className="text-muted-foreground">—</span>}
                  </div>
                </div>
                <div className="grid grid-cols-3 gap-4 py-3">
                  <p className="text-sm font-medium text-muted-foreground">
                    {t("mcpServers.serverView.settings.fields.alias")}
                  </p>
                  <div className="col-span-2 font-mono text-sm">
                    {mcpServer.alias || <span className="text-muted-foreground">—</span>}
                  </div>
                </div>
                <div className="grid grid-cols-3 gap-4 py-3">
                  <p className="text-sm font-medium text-muted-foreground">
                    {t("mcpServers.serverView.settings.fields.description")}
                  </p>
                  <div className="col-span-2 text-sm">
                    {mcpServer.description || <span className="text-muted-foreground">—</span>}
                  </div>
                </div>
                <div className="grid grid-cols-3 gap-4 py-3">
                  <p className="text-sm font-medium text-muted-foreground">
                    {t("mcpServers.serverView.settings.fields.url")}
                  </p>
                  <div className="col-span-2 flex items-center gap-2 font-mono text-sm break-all">
                    {renderUrlWithToggle(mcpServer.url, showFullUrl)}
                    {hasToken && (
                      <Button
                        variant="ghost"
                        size="icon-sm"
                        aria-label={
                          showFullUrl ? t("mcpServers.serverView.hideFullUrl") : t("mcpServers.serverView.showFullUrl")
                        }
                        onClick={() => setShowFullUrl(!showFullUrl)}
                      >
                        {showFullUrl ? <EyeOff /> : <Eye />}
                      </Button>
                    )}
                  </div>
                </div>
                <div className="grid grid-cols-3 gap-4 py-3">
                  <p className="text-sm font-medium text-muted-foreground">
                    {t("mcpServers.serverView.settings.fields.transport")}
                  </p>
                  <div className="col-span-2">
                    {getTransportBadge(handleTransport(mcpServer.transport, mcpServer.spec_path))}
                  </div>
                </div>
                <div className="grid grid-cols-3 gap-4 py-3">
                  <p className="text-sm font-medium text-muted-foreground">
                    {t("mcpServers.serverView.settings.fields.authentication")}
                  </p>
                  <div className="col-span-2">{getAuthBadge(handleAuth(mcpServer.auth_type))}</div>
                </div>
                <div className="grid grid-cols-3 gap-4 py-3">
                  <p className="text-sm font-medium text-muted-foreground">
                    {t("mcpServers.serverView.settings.fields.extraHeaders")}
                  </p>
                  <div className="col-span-2 text-sm">
                    {mcpServer.extra_headers && mcpServer.extra_headers.length > 0 ? (
                      mcpServer.extra_headers.join(", ")
                    ) : (
                      <span className="text-muted-foreground">—</span>
                    )}
                  </div>
                </div>
                <div className="grid grid-cols-3 gap-4 py-3">
                  <p className="text-sm font-medium text-muted-foreground">
                    {t("mcpServers.serverView.settings.fields.allowAllKeys")}
                  </p>
                  <div className="col-span-2">
                    {mcpServer.allow_all_keys ? (
                      <Badge variant="outline">
                        <span className="h-1.5 w-1.5 rounded-full bg-success" />
                        {t("mcpServers.serverView.settings.status.enabled")}
                      </Badge>
                    ) : (
                      <Badge variant="outline">{t("mcpServers.serverView.settings.status.disabled")}</Badge>
                    )}
                  </div>
                </div>
                <div className="grid grid-cols-3 gap-4 py-3">
                  <p className="text-sm font-medium text-muted-foreground">
                    {t("mcpServers.serverView.settings.fields.networkAccess")}
                  </p>
                  <div className="col-span-2">
                    <Badge variant="outline">
                      <span className={`h-1.5 w-1.5 rounded-full ${networkAccess.dotClassName}`} />
                      {networkAccess.label}
                    </Badge>
                    <p className="mt-2 text-xs text-muted-foreground">{networkAccess.description}</p>
                  </div>
                </div>
                {handleAuth(mcpServer.auth_type) === "oauth2" && (
                  <div className="grid grid-cols-3 gap-4 py-3">
                    <p className="text-sm font-medium text-muted-foreground">
                      {t("mcpServers.serverView.settings.fields.delegateAuth")}
                    </p>
                    <div className="col-span-2">
                      {mcpServer.delegate_auth_to_upstream ? (
                        <Badge variant="outline">
                          <span className="h-1.5 w-1.5 rounded-full bg-success" />
                          {t("mcpServers.serverView.settings.status.enabledPkcePassthrough")}
                        </Badge>
                      ) : (
                        <Badge variant="outline">{t("mcpServers.serverView.settings.status.disabled")}</Badge>
                      )}
                    </div>
                  </div>
                )}
                {handleAuth(mcpServer.auth_type) !== "oauth2" &&
                  Array.isArray(mcpServer.extra_headers) &&
                  mcpServer.extra_headers.some((h) => typeof h === "string" && h.toLowerCase() === "authorization") && (
                    <div className="grid grid-cols-3 gap-4 py-3">
                      <p className="text-sm font-medium text-muted-foreground">
                        {t("mcpServers.serverView.settings.fields.oauthPassthrough")}
                      </p>
                      <div className="col-span-2">
                        {mcpServer.oauth_passthrough ? (
                          <Badge variant="outline">
                            <span className="h-1.5 w-1.5 rounded-full bg-success" />
                            {t("mcpServers.serverView.settings.status.enabled")}
                          </Badge>
                        ) : (
                          <Badge variant="outline">{t("mcpServers.serverView.settings.status.disabled")}</Badge>
                        )}
                      </div>
                    </div>
                  )}
                <div className="grid grid-cols-3 gap-4 py-3">
                  <p className="text-sm font-medium text-muted-foreground">
                    {t("mcpServers.serverView.settings.fields.accessGroups")}
                  </p>
                  <div className="col-span-2">
                    {mcpServer.mcp_access_groups && mcpServer.mcp_access_groups.length > 0 ? (
                      <div className="flex flex-wrap gap-1.5">
                        {mcpServer.mcp_access_groups.map((group: any, index: number) => (
                          <Badge key={index} variant="secondary">
                            {typeof group === "string" ? group : group?.name ?? ""}
                          </Badge>
                        ))}
                      </div>
                    ) : (
                      <span className="text-sm text-muted-foreground">—</span>
                    )}
                  </div>
                </div>
                <div className="grid grid-cols-3 gap-4 py-3">
                  <p className="text-sm font-medium text-muted-foreground">
                    {t("mcpServers.serverView.settings.fields.allowedTools")}
                  </p>
                  <div className="col-span-2">
                    {mcpServer.allowed_tools && mcpServer.allowed_tools.length > 0 ? (
                      <div className="flex flex-wrap gap-1.5">
                        {mcpServer.allowed_tools.map((tool: string, index: number) => (
                          <Badge key={index} variant="secondary" className="font-mono">
                            {tool}
                          </Badge>
                        ))}
                      </div>
                    ) : (
                      <Badge variant="outline">{t("mcpServers.serverView.settings.status.allToolsEnabled")}</Badge>
                    )}
                  </div>
                </div>
                <div className="grid grid-cols-3 gap-4 py-3">
                  <p className="text-sm font-medium text-muted-foreground">
                    {t("mcpServers.serverView.settings.fields.cost")}
                  </p>
                  <div className="col-span-2">
                    <MCPServerCostDisplay costConfig={mcpServer.mcp_info?.mcp_server_cost_info} />
                  </div>
                </div>
              </div>
            )}
          </Card>
        </TabsContent>

        {canViewUserCredentials && (
          <TabsContent value="user-credentials">
            <Card className="p-6">
              <MCPServerUserCredentialsPanel
                serverId={mcpServer.server_id}
                accessToken={accessToken}
                canRevoke={canRevokeUserCredentials}
              />
            </Card>
          </TabsContent>
        )}
      </Tabs>
    </div>
  );
};
