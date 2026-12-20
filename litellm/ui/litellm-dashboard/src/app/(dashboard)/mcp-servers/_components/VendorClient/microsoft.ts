import type { VendorEndpoints } from "./saveVendorClient";

interface MicrosoftResource {
  appId: string;
  permissions: string[];
}

// Checked 2026-12-18 against learn.microsoft.com: azure/devops/mcp-server/remote-mcp-server,
// graph/mcp-server/get-started and microsoft-365/copilot/extensibility/work-iq/claude
const RESOURCES: Record<string, MicrosoftResource> = {
  azure_devops: {
    appId: "2a72489c-aab2-4b65-b93a-a91edccf33b8",
    permissions: ["repos.read", "wit.read", "wiki.read", "pipelines.read"],
  },
  microsoft_admin: {
    appId: "00000003-0000-0000-c000-000000000000",
    permissions: ["MCP.Server.Access", "User.Read", "User.Read.All", "Group.Read.All", "Device.Read.All"],
  },
  microsoft_work_iq: {
    appId: "fdcc1f02-fc51-4226-8753-f668596af7f7",
    permissions: ["WorkIQAgent.Ask"],
  },
};

const shellQuoted = (value: string): string => `'${value.replaceAll("'", `'\\''`)}'`;

/** The app belongs to one tenant, and Entra refuses it on the shared endpoint that discovery finds. */
export const microsoftEndpoints = (tenantId: string): VendorEndpoints => {
  const base = `https://login.microsoftonline.com/${encodeURIComponent(tenantId.trim())}/oauth2/v2.0`;
  return { authorization_url: `${base}/authorize`, token_url: `${base}/token` };
};

/** Permissions are approved by link, because Azure Cloud Shell refuses `az ad app permission admin-consent`. */
export const microsoftAppScript = (gatewayCallback: string, catalogNames: string[]): string => {
  const grants = catalogNames
    .flatMap((name) => RESOURCES[name] ?? [])
    .flatMap(({ appId, permissions }) => permissions.map((permission) => `grant ${appId} ${permission}`));
  return [
    "(",
    "set -euo pipefail",
    "TENANT=$(az account show --query tenantId -o tsv)",
    `APP=$(az ad app create --display-name "LiteLLM MCP $(date +%s)" --sign-in-audience AzureADMyOrg --web-redirect-uris ${shellQuoted(gatewayCallback)} --query appId -o tsv)`,
    'az ad sp create --id "$APP" -o none',
    "grant() {",
    '  az ad sp show --id "$1" -o none 2>/dev/null || az ad sp create --id "$1" -o none',
    `  ID=$(az ad sp show --id "$1" --query "oauth2PermissionScopes[?value=='$2'].id" -o tsv)`,
    '  [ -n "$ID" ] || { echo "Permission $2 was not found on $1" >&2; exit 1; }',
    '  az ad app permission add --id "$APP" --api "$1" --api-permissions "$ID=Scope" -o none',
    "}",
    ...grants,
    'SECRET=$(az ad app credential reset --id "$APP" --display-name litellm --query password -o tsv)',
    'echo "Tenant ID: $TENANT"',
    'echo "Client ID: $APP"',
    'echo "Client secret: $SECRET"',
    'echo "Approve the permissions: https://login.microsoftonline.com/$TENANT/adminconsent?client_id=$APP"',
    ")",
  ].join("\n");
};
