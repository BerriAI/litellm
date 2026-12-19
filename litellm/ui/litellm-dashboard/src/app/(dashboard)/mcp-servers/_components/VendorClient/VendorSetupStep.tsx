import React, { useState } from "react";
import { useTranslation } from "react-i18next";
import CopyButton from "@/components/shared/CopyButton";
import type { DiscoverableMCPServer } from "@/components/mcp_tools/types";
import { Button, buttonVariants } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { openGitHubAppForm } from "./github";
import { microsoftAppScript } from "./microsoft";
import { slackAppUrl } from "./slack";

interface VendorSetupStepProps {
  vendor: string;
  callbackUrl: string;
  presets: DiscoverableMCPServer[];
}

export const VendorSetupStep: React.FC<VendorSetupStepProps> = ({ vendor, callbackUrl, presets }) => {
  const { t } = useTranslation();
  const [organization, setOrganization] = useState("");
  const scopes = [...new Set(presets.flatMap((preset) => preset.oauth_client?.scopes ?? []))];
  const guides = [...new Set(presets.flatMap((preset) => preset.oauth_client?.setup_url ?? []))];

  if (vendor === "github") {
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
          <Button type="button" onClick={() => openGitHubAppForm(callbackUrl, organization)}>
            {t("mcpServers.vendorClient.github.create")}
          </Button>
        </div>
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
        {!callbackUrl.startsWith("https://") && (
          <p className="text-xs text-warning">{t("mcpServers.vendorClient.slack.httpsNeeded")}</p>
        )}
      </div>
    );
  }
  if (vendor === "microsoft") {
    const script = microsoftAppScript(
      callbackUrl,
      presets.map((preset) => preset.name),
    );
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
  if (guides.length === 0) return null;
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
      {scopes.length > 0 && (
        <p className="text-xs break-words text-muted-foreground">
          {t("mcpServers.vendorClient.scopes", { scopes: scopes.join(" ") })}
        </p>
      )}
    </div>
  );
};
