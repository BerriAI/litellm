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
    if (server.oauth_client || server.upstream_resource) {
      draft.credentials = {
        ...(server.oauth_client && { scopes: server.oauth_client.scopes }),
        ...(server.upstream_resource && { upstream_resource: server.upstream_resource }),
      };
    }
  }
  if (server.command) {
    const variables = server.env_vars ?? [];
    draft.stdio_config = JSON.stringify(
      {
        command: server.command,
        args: server.args,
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
