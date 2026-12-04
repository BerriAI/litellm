import { describe, expect, it } from "vitest";
import {
  deriveMcpUiPermissions,
  hasMcpCapability,
  MCP_CAPABILITIES,
  type MCPManagementCapabilitiesResponse,
} from "./mcpCapabilities";

describe("mcpCapabilities", () => {
  it("fails closed when capabilities payload is missing", () => {
    expect(hasMcpCapability(null, MCP_CAPABILITIES.INVENTORY_READ)).toBe(false);
    const perms = deriveMcpUiPermissions(undefined);
    expect(perms.canAccessWorkspace).toBe(false);
    expect(perms.canWriteRegistry).toBe(false);
    expect(perms.canDecideSubmissions).toBe(false);
    expect(perms.canReadAudit).toBe(false);
  });

  it("derives scoped mcp_operator permissions without registry writes or env-var polling", () => {
    const payload: MCPManagementCapabilitiesResponse = {
      role: "mcp_operator",
      is_scoped_role: true,
      mcp_rbac_enabled: true,
      strict_audit: true,
      capabilities: [
        MCP_CAPABILITIES.WORKSPACE_READ,
        MCP_CAPABILITIES.INVENTORY_READ,
        MCP_CAPABILITIES.HEALTH_READ,
        MCP_CAPABILITIES.DIAGNOSTICS_RUN,
        MCP_CAPABILITIES.TOOLSET_READ,
      ],
      allowed_destinations: [],
    };
    const perms = deriveMcpUiPermissions(payload);
    expect(perms.isScopedRole).toBe(true);
    expect(perms.canReadInventory).toBe(true);
    expect(perms.canReadHealth).toBe(true);
    expect(perms.canRunDiagnostics).toBe(true);
    expect(perms.canWriteRegistry).toBe(false);
    expect(perms.canDecideSubmissions).toBe(false);
    expect(perms.canReadAudit).toBe(false);
    expect(perms.shouldPollUserEnvVars).toBe(false);
  });

  it("supports custom config-defined roles with arbitrary capability subsets", () => {
    const payload: MCPManagementCapabilitiesResponse = {
      role: "mcp_custom_triage",
      is_scoped_role: true,
      mcp_rbac_enabled: true,
      strict_audit: true,
      capabilities: [
        MCP_CAPABILITIES.WORKSPACE_READ,
        MCP_CAPABILITIES.SUBMISSION_READ,
        MCP_CAPABILITIES.AUDIT_READ,
      ],
      allowed_destinations: ["mcp.internal.example.com"],
    };
    const perms = deriveMcpUiPermissions(payload);
    expect(perms.canReadSubmissions).toBe(true);
    expect(perms.canReadAudit).toBe(true);
    expect(perms.canDecideSubmissions).toBe(false);
    expect(perms.canWriteRegistry).toBe(false);
    expect(perms.shouldPollUserEnvVars).toBe(false);
  });
});
