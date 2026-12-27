import React, { useEffect, useRef } from "react";

import { useMCPServers } from "@/app/(dashboard)/hooks/mcpServers/useMCPServers";
import { useMCPToolsets } from "@/app/(dashboard)/hooks/mcpServers/useMCPToolsets";
import { listMCPTools } from "@/components/networking";
import type { MCPTool } from "@/components/mcp_tools/types";
import { classifyToolOp } from "@/utils/mcpToolCrudClassification";

import { applyToolPermissionWrite, resolveEffectiveMcpServers } from "./effectiveMcpServers";
import MCPServerSelector from "./MCPServerSelector";
import MCPToolPermissions from "./MCPToolPermissions";
import { extractMcpEntitlement } from "./mcpEntitlement";

export interface McpAccess {
  servers: string[];
  accessGroups: string[];
  toolsets: string[];
  tools: Record<string, string[]>;
}

interface McpAccessFieldProps {
  value: McpAccess;
  onChange: (next: McpAccess) => void;
  accessToken: string;
  userId?: string | null;
  placeholder?: string;
}

export const McpAccessField = ({ value, onChange, accessToken, userId, placeholder }: McpAccessFieldProps) => {
  const { data: allServers = [] } = useMCPServers();
  const { data: toolsets = [], isError: toolsetsFailed } = useMCPToolsets();
  const latest = useRef(value);
  useEffect(() => {
    latest.current = value;
  }, [value]);

  const write = (next: McpAccess) => {
    latest.current = next;
    onChange(next);
  };

  const reachableKeys = (access: Omit<McpAccess, "tools">, tools: McpAccess["tools"]) =>
    Object.keys(
      extractMcpEntitlement({ mcp_servers_and_groups: access, mcp_tool_permissions: tools }, allServers, toolsets)
        ?.mcp_tool_permissions ?? {},
    );

  const blockDeleteTools = async (serverId: string) => {
    const response = await listMCPTools(accessToken, serverId);
    const access = latest.current;
    const reachable = {
      allServers,
      toolsets,
      selectedServers: access.servers,
      selectedAccessGroups: access.accessGroups,
      selectedToolsets: access.toolsets,
      toolPermissions: access.tools,
    };
    const entry = resolveEffectiveMcpServers(reachable).find(
      ({ server, source }) => server.server_id === serverId && source.kind === "direct",
    );
    const tools: MCPTool[] = response.error ? [] : response.tools ?? [];
    const toolsetsUnknown = access.toolsets.length > 0 && toolsetsFailed;
    if (!entry || entry.allowedTools !== undefined) return;
    if (tools.length === 0 || toolsetsUnknown) return;
    const allowed = tools.filter((tool) => classifyToolOp(tool.name, tool.description || "") !== "delete");
    write({
      ...access,
      tools: applyToolPermissionWrite({
        toolPermissions: access.tools,
        entry,
        allowed: allowed.map(({ name }) => name),
      }),
    });
  };

  const select = (selection: Omit<McpAccess, "tools">) => {
    const { tools, ...before } = latest.current;
    const kept = reachableKeys(selection, tools);
    const revoked = reachableKeys(before, tools).filter((key) => !kept.includes(key));
    write({ ...selection, tools: Object.fromEntries(Object.entries(tools).filter(([key]) => !revoked.includes(key))) });
    selection.servers
      .filter((id) => !before.servers.includes(id) && allServers.some(({ server_id }) => server_id === id))
      .forEach(
        (id) => void blockDeleteTools(id).catch((error) => console.error(`Error fetching tools for ${id}:`, error)),
      );
  };

  return (
    <>
      <MCPServerSelector
        value={value}
        onChange={select}
        accessToken={accessToken}
        userId={userId}
        placeholder={placeholder}
      />
      <MCPToolPermissions
        accessToken={accessToken}
        selectedServers={value.servers}
        selectedAccessGroups={value.accessGroups}
        selectedToolsets={value.toolsets}
        toolPermissions={value.tools}
        preserveUnrestrictedServers={value.servers}
        onChange={(tools) => write({ ...latest.current, tools })}
      />
    </>
  );
};
