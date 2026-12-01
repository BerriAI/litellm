import { apiClient } from "@/components/networking";

export const MCP_CAPABILITIES = {
  WORKSPACE_READ: "mcp.workspace.read",
  INVENTORY_READ: "mcp.inventory.read",
  CONFIG_READ: "mcp.config.read",
  HEALTH_READ: "mcp.health.read",
  DIAGNOSTICS_RUN: "mcp.diagnostics.run",
  REGISTRY_WRITE: "mcp.registry.write",
  SUBMISSION_READ: "mcp.submission.read",
  SUBMISSION_DECIDE: "mcp.submission.decide",
  TOOLSET_READ: "mcp.toolset.read",
  AUDIT_READ: "mcp.audit.read",
} as const;

export type MCPCapabilityName = (typeof MCP_CAPABILITIES)[keyof typeof MCP_CAPABILITIES];

export interface MCPManagementCapabilitiesResponse {
  role: string | null;
  is_scoped_role: boolean;
  mcp_rbac_enabled: boolean;
  strict_audit: boolean;
  capabilities: MCPCapabilityName[];
  allowed_destinations: string[];
  assignable_roles?: Record<string, { description: string; ui_label: string }>;
}

export const BUILTIN_SCOPED_MCP_ROLES = new Set<string>([
  "mcp_admin",
  "mcp_operator",
  "mcp_security_reviewer",
  "mcp_auditor",
]);

export function hasMcpCapability(
  payload: MCPManagementCapabilitiesResponse | null | undefined,
  capability: MCPCapabilityName,
): boolean {
  if (!payload) {
    return false;
  }
  return payload.capabilities.includes(capability);
}

export function deriveMcpUiPermissions(payload: MCPManagementCapabilitiesResponse | null | undefined) {
  const isScoped = Boolean(payload?.is_scoped_role);
  return {
    isScopedRole: isScoped,
    canAccessWorkspace: hasMcpCapability(payload, MCP_CAPABILITIES.WORKSPACE_READ),
    canReadInventory: hasMcpCapability(payload, MCP_CAPABILITIES.INVENTORY_READ),
    canReadConfig: hasMcpCapability(payload, MCP_CAPABILITIES.CONFIG_READ),
    canReadHealth: hasMcpCapability(payload, MCP_CAPABILITIES.HEALTH_READ),
    canRunDiagnostics: hasMcpCapability(payload, MCP_CAPABILITIES.DIAGNOSTICS_RUN),
    canWriteRegistry: hasMcpCapability(payload, MCP_CAPABILITIES.REGISTRY_WRITE),
    canReadSubmissions: hasMcpCapability(payload, MCP_CAPABILITIES.SUBMISSION_READ),
    canDecideSubmissions: hasMcpCapability(payload, MCP_CAPABILITIES.SUBMISSION_DECIDE),
    canReadToolsets: hasMcpCapability(payload, MCP_CAPABILITIES.TOOLSET_READ),
    canReadAudit: hasMcpCapability(payload, MCP_CAPABILITIES.AUDIT_READ),
    shouldPollUserEnvVars: !isScoped,
  };
}

export async function fetchMcpManagementCapabilities(
  accessToken: string,
): Promise<MCPManagementCapabilitiesResponse> {
  return apiClient.get<MCPManagementCapabilitiesResponse>("/v1/mcp/management/capabilities", {
    accessToken,
  });
}
