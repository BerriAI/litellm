export const AGENTS = {
  codex: "Codex CLI",
  desktop: "Codex desktop",
  claude: "Claude Code",
  cursor: "Cursor",
} as const;

export type AgentClient = keyof typeof AGENTS | "http";

export function agentConfiguration(client: AgentClient, endpoint: string) {
  const quotedUrl = "'" + endpoint.replaceAll("'", "%27") + "'";
  switch (client) {
    case "codex":
      return "codex mcp add litellm --url " + quotedUrl + " --bearer-token-env-var LITELLM_MCP_KEY";
    case "desktop":
      return "[mcp_servers.litellm]\nurl = " + JSON.stringify(endpoint) + '\nbearer_token_env_var = "LITELLM_MCP_KEY"';
    case "http":
      return endpoint;
    case "claude":
      return (
        "claude mcp add --scope local --transport http litellm " +
        quotedUrl +
        " --header 'Authorization: Bearer ${LITELLM_MCP_KEY}'"
      );
    case "cursor":
      return JSON.stringify(
        {
          mcpServers: {
            litellm: {
              url: endpoint,
              headers: { Authorization: "Bearer ${env:LITELLM_MCP_KEY}" },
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
  { connections, servers, canAddPreset }: { connections: string; servers: string; canAddPreset: boolean },
) {
  const instructions = {
    http: "Set up the MCP client I’m using with this Streamable HTTP endpoint.",
    codex: "Register the server with my Codex CLI.",
    desktop: "Merge this entry into my Codex desktop config.",
    claude: "Run this in my Claude Code project.",
    cursor: "Merge this entry into my project’s .cursor/mcp.json.",
  };
  return [
    instructions[client] + " Connect it to my LiteLLM MCP gateway and keep my existing servers.",
    agentConfiguration(client, endpoint),
    "Use my LiteLLM virtual key from LITELLM_MCP_KEY for bearer authentication. If it’s missing, help me set it locally without sharing its value.",
    "Help me reload the client, list my tools and try one read-only call. If a provider needs my sign-in, send me to " +
      connections +
      ".",
    canAddPreset
      ? "If I need a new server, open " + servers + "?preset= followed by its URL-encoded name."
      : "If I need a new server, open " + servers + " and choose Submit MCP Server to request it.",
  ].join("\n\n");
}
