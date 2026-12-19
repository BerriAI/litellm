import MCPSemanticFilterSettings from "@/components/Settings/AdminSettings/MCPSemanticFilterSettings/MCPSemanticFilterSettings";
import MCPToolSearchSettings from "@/components/Settings/AdminSettings/MCPToolSearchSettings/MCPToolSearchSettings";
import { TabsContent } from "@/components/ui/tabs";
import { isProxyAdminRole } from "@/utils/roles";
import { MCPActivityTab } from "./MCPActivityTab";
import { MCPGatewaySessionsTab } from "./MCPGatewaySessionsTab";
import MCPNetworkSettings from "./MCPNetworkSettings";
import { MCPSubmissionsTab } from "./MCPSubmissionsTab";
import { MCPToolsetsTab } from "./MCPToolsetsTab";
import type { McpPageAccess } from "./mcpAccess";
import MCPConnect from "./mcp_connect";

interface MCPManagementTabPanelsProps {
  accessToken: string;
  userID: string | null;
  userRole: string;
  isViewOnly: boolean;
  access: McpPageAccess;
}

export function MCPManagementTabPanels({
  accessToken,
  userID,
  userRole,
  isViewOnly,
  access,
}: MCPManagementTabPanelsProps) {
  return (
    <>
      <TabsContent value="toolsets" keepMounted>
        <MCPToolsetsTab
          accessToken={accessToken}
          canWrite={access.canWriteToolsets}
          managesServers={access.canReadServers}
        />
      </TabsContent>
      <TabsContent value="connect" keepMounted>
        <MCPConnect accessToken={accessToken} />
      </TabsContent>
      {access.isAdmin && (
        <>
          <TabsContent value="semantic-filter" keepMounted>
            <MCPSemanticFilterSettings accessToken={accessToken} />
          </TabsContent>
          <TabsContent value="tool-search" keepMounted>
            <MCPToolSearchSettings accessToken={accessToken} />
          </TabsContent>
          <TabsContent value="network-settings" keepMounted>
            <MCPNetworkSettings accessToken={accessToken} />
          </TabsContent>
        </>
      )}
      {access.canReadSubmissions && (
        <TabsContent value="submitted" keepMounted>
          <MCPSubmissionsTab accessToken={accessToken} userID={userID} access={access} />
        </TabsContent>
      )}
      {access.canViewLiveConnections && (
        <TabsContent value="connections">
          <MCPGatewaySessionsTab accessToken={accessToken} canTerminate={isProxyAdminRole(userRole) && !isViewOnly} />
        </TabsContent>
      )}
      {access.canViewActivity && (
        <TabsContent value="activity">
          <MCPActivityTab />
        </TabsContent>
      )}
    </>
  );
}
