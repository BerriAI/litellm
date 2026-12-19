import type { DiscoverableMCPServer } from "@/components/mcp_tools/types";
import type { MountedFormValues } from "@/components/common_components/MountedFormField";

export function catalogServerDraft(server: DiscoverableMCPServer): MountedFormValues {
  const name = server.name
    .replace(/[^a-zA-Z0-9_]/g, "_")
    .replace(/_+/g, "_")
    .replace(/^_|_$/g, "");
  const draft: MountedFormValues = {
    server_name: name,
    alias: name,
    description: server.description,
    transport: server.transport,
  };
  if (server.transport !== "stdio") {
    draft.url = server.self_hosted ? undefined : server.url;
    draft.auth_type = server.auth_type || null;
    const authMethod = server.oauth_client?.token_endpoint_auth_method;
    if (server.upstream_resource || authMethod) {
      draft.credentials = {
        ...(server.upstream_resource && { upstream_resource: server.upstream_resource }),
        ...(authMethod && { token_endpoint_auth_method: authMethod }),
      };
    }
  }
  if (server.command || server.transport === "stdio") {
    const variables = server.env_vars ?? [];
    draft.stdio_config = JSON.stringify(
      {
        command: server.command || "<Command to start your MCP server>",
        args: server.args?.length ? server.args : ["<Startup argument>"],
        ...(variables.length > 0 && {
          env: Object.fromEntries(variables.map((v) => [v.name, `<${v.description || v.name}>`])),
        }),
      },
      null,
      2,
    );
  }
  return draft;
}
