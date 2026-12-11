export const AGENTS = {
  codex: "Codex CLI",
  desktop: "Codex desktop",
  claude: "Claude Code",
  cursor: "Cursor",
} as const;

export type AgentClient = keyof typeof AGENTS;

export function agentConfiguration(client: AgentClient, endpoint: string, virtualKey = false) {
  const quotedUrl = "'" + endpoint.replaceAll("'", "%27") + "'";
  switch (client) {
    case "codex":
      return "codex mcp add litellm --url " + quotedUrl + (virtualKey ? " --bearer-token-env-var LITELLM_MCP_KEY" : "");
    case "desktop":
      return (
        "[mcp_servers.litellm]\nurl = " +
        JSON.stringify(endpoint) +
        (virtualKey ? '\nbearer_token_env_var = "LITELLM_MCP_KEY"' : "")
      );
    case "claude":
      return virtualKey
        ? JSON.stringify(
            { type: "http", url: endpoint, headers: { Authorization: "Bearer ${LITELLM_MCP_KEY}" } },
            null,
            2,
          )
        : "claude mcp add --scope local --transport http litellm " + quotedUrl;
    case "cursor":
      return JSON.stringify(
        {
          mcpServers: {
            litellm: {
              url: endpoint,
              ...(virtualKey && { headers: { Authorization: "Bearer ${env:LITELLM_MCP_KEY}" } }),
            },
          },
        },
        null,
        2,
      );
  }
}

export function buildAgentSetupPrompt(
  client: AgentClient,
  endpoint: string,
  { connections, catalog }: { connections: string; catalog: string },
  virtualKey = false,
) {
  const instructions = {
    codex: "Register the server with my Codex CLI.",
    desktop: "Merge this entry into my Codex desktop config.",
    claude: virtualKey
      ? "Merge this entry under mcpServers.litellm in my project’s .mcp.json."
      : "Run this in my Claude Code project.",
    cursor: "Merge this entry into my project’s .cursor/mcp.json.",
  };
  return [
    "Connect " + AGENTS[client] + " to my LiteLLM MCP gateway. " + instructions[client] + " Keep my other MCP servers.",
    agentConfiguration(client, endpoint, virtualKey),
    virtualKey
      ? "Guide me through setting LITELLM_MCP_KEY securely with my scoped LiteLLM virtual key. Keep the key out of chat and config files."
      : "Walk me through browser sign-in to LiteLLM.",
    "Help me reload the client, list my tools and try one read-only call. If a provider needs my sign-in, send me to " +
      connections +
      ".",
    "If I need a new server, open " + catalog + " followed by its URL-encoded name.",
  ].join("\n\n");
}
