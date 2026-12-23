import React, { useState } from "react";
import { useTranslation } from "react-i18next";
import CopyButton from "@/components/shared/CopyButton";
import type { DiscoverableMCPServer } from "@/components/mcp_tools/types";
import { Button, buttonVariants } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { openGitHubAppForm } from "./githubApp";

interface VendorSetupStepProps {
  vendor: string;
  vendorName: string;
  callbackUrl: string;
  presets: DiscoverableMCPServer[];
}

const slackAppUrl = (gatewayCallback: string, scopes: string[]): string => {
  const manifest = {
    display_information: { name: "LiteLLM MCP" },
    oauth_config: { redirect_urls: [gatewayCallback], scopes: { user: scopes } },
    settings: { is_mcp_enabled: true, token_rotation_enabled: false },
  };
  return `https://api.slack.com/apps?new_app=1&manifest_json=${encodeURIComponent(JSON.stringify(manifest))}`;
};

// Checked 2026-12-18 against learn.microsoft.com/azure/devops/mcp-server/remote-mcp-server
const AZURE_DEVOPS_APP_ID = "2a72489c-aab2-4b65-b93a-a91edccf33b8";
const AZURE_DEVOPS_PERMISSIONS = ["repos.read", "wit.read", "wiki.read", "pipelines.read"];

const shellQuoted = (value: string): string => `'${value.replaceAll("'", `'\\''`)}'`;

/** Permissions are approved by link, because Azure Cloud Shell refuses `az ad app permission admin-consent`. */
const microsoftAppScript = (gatewayCallback: string): string =>
  [
    "(",
    "set -euo pipefail",
    "TENANT=$(az account show --query tenantId -o tsv)",
    `APP=$(az ad app create --display-name "LiteLLM MCP $(date +%s)" --sign-in-audience AzureADMyOrg --web-redirect-uris ${shellQuoted(gatewayCallback)} --query appId -o tsv)`,
    'az ad sp create --id "$APP" -o none',
    `API=${AZURE_DEVOPS_APP_ID}`,
    'az ad sp show --id "$API" -o none 2>/dev/null || az ad sp create --id "$API" -o none',
    `for PERMISSION in ${AZURE_DEVOPS_PERMISSIONS.join(" ")}; do`,
    `  ID=$(az ad sp show --id "$API" --query "oauth2PermissionScopes[?value=='$PERMISSION'].id" -o tsv)`,
    '  [ -n "$ID" ] || { echo "Permission $PERMISSION was not found in Azure DevOps" >&2; exit 1; }',
    '  az ad app permission add --id "$APP" --api "$API" --api-permissions "$ID=Scope" -o none',
    "done",
    'SECRET=$(az ad app credential reset --id "$APP" --display-name litellm --query password -o tsv)',
    'echo "Tenant ID: $TENANT"',
    'echo "Client ID: $APP"',
    'echo "Client secret: $SECRET"',
    'echo "The client secret stops working in one year. Add a new one to the app in Azure before then"',
    'echo "Approve the permissions: https://login.microsoftonline.com/$TENANT/adminconsent?client_id=$APP"',
    ")",
  ].join("\n");

const SetupGuides: React.FC<Pick<VendorSetupStepProps, "presets">> = ({ presets }) => {
  const { t } = useTranslation();
  const guides = [...new Set(presets.flatMap((preset) => preset.oauth_client?.setup_url ?? []))];
  const titlesFor = (guide: string) =>
    presets
      .filter((preset) => preset.oauth_client?.setup_url === guide)
      .map((preset) => preset.title)
      .join(", ");
  return (
    <div className="space-y-2">
      {guides.map((guide) => (
        <a key={guide} className="block text-sm text-primary underline" href={guide} target="_blank" rel="noreferrer">
          {guides.length === 1
            ? t("mcpServers.vendorClient.setupGuide")
            : t("mcpServers.vendorClient.setupGuideFor", { servers: titlesFor(guide) })}
        </a>
      ))}
    </div>
  );
};

const VendorStep: React.FC<VendorSetupStepProps> = ({ vendor, callbackUrl, presets }) => {
  const { t } = useTranslation();
  const [organization, setOrganization] = useState("");
  const scopes = [...new Set(presets.flatMap((preset) => preset.oauth_client?.scopes ?? []))];

  if (vendor === "github") {
    // The name becomes part of a github.com address
    const isName = /^[\w-]*$/.test(organization.trim());
    return (
      <div className="space-y-2">
        <p className="text-sm text-muted-foreground">{t("mcpServers.vendorClient.github.description")}</p>
        <div className="flex gap-2">
          <Input
            aria-label={t("mcpServers.vendorClient.github.organization")}
            placeholder={t("mcpServers.vendorClient.github.organization")}
            value={organization}
            onChange={(event) => setOrganization(event.target.value)}
          />
          <Button type="button" disabled={!isName} onClick={() => openGitHubAppForm(callbackUrl, organization)}>
            {t("mcpServers.vendorClient.github.create")}
          </Button>
        </div>
        {!isName && <p className="text-xs text-destructive">{t("mcpServers.vendorClient.github.nameOnly")}</p>}
      </div>
    );
  }
  if (vendor === "slack") {
    return (
      <div className="space-y-2">
        <p className="text-sm text-muted-foreground">{t("mcpServers.vendorClient.slack.description")}</p>
        <a className={buttonVariants()} href={slackAppUrl(callbackUrl, scopes)} target="_blank" rel="noreferrer">
          {t("mcpServers.vendorClient.slack.create")}
        </a>
      </div>
    );
  }
  if (vendor === "microsoft") {
    const script = microsoftAppScript(callbackUrl);
    return (
      <div className="space-y-2">
        <div className="flex items-start justify-between gap-2">
          <p className="text-sm text-muted-foreground">{t("mcpServers.vendorClient.microsoft.description")}</p>
          <CopyButton variant="action" value={script} label={t("mcpServers.vendorClient.microsoft.copy")} />
        </div>
        <pre className="max-h-40 overflow-auto rounded-md bg-muted p-3 text-xs">{script}</pre>
      </div>
    );
  }
  if (scopes.length === 0) return null;
  return (
    <p className="text-xs break-words text-muted-foreground">
      {t("mcpServers.vendorClient.scopes", { scopes: scopes.join(" ") })}
    </p>
  );
};

/** How to make this vendor's client, and the callback URL to register on it. */
export const VendorSetupStep: React.FC<VendorSetupStepProps> = (props) => {
  const { t } = useTranslation();
  const { vendorName, callbackUrl, presets } = props;
  const pattern = presets[0]?.oauth_client?.callback_pattern;
  return (
    <>
      <VendorStep {...props} />
      {pattern && !new RegExp(pattern).test(callbackUrl) && (
        <p className="text-xs text-warning">{t("mcpServers.vendorClient.httpsNeeded", { vendor: vendorName })}</p>
      )}
      <SetupGuides presets={presets} />
      <div className="space-y-1">
        <span className="text-sm font-medium">{t("mcpServers.vendorClient.callbackUrl")}</span>
        <div className="flex items-center gap-2">
          <code className="text-xs break-all select-all">{callbackUrl}</code>
          <CopyButton value={callbackUrl} label={t("mcpServers.vendorClient.copyCallback")} />
        </div>
      </div>
    </>
  );
};
