export const slackAppUrl = (gatewayCallback: string, scopes: string[]): string => {
  const manifest = {
    display_information: { name: "LiteLLM MCP" },
    oauth_config: { redirect_urls: [gatewayCallback], scopes: { user: scopes } },
    settings: { is_mcp_enabled: true, token_rotation_enabled: false },
  };
  return `https://api.slack.com/apps?new_app=1&manifest_json=${encodeURIComponent(JSON.stringify(manifest))}`;
};
