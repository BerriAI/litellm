import React from "react";
import { useTranslation } from "react-i18next";
import CopyButton from "@/components/shared/CopyButton";
import type { DiscoverableMCPServer } from "@/components/mcp_tools/types";
import { buttonVariants } from "@/components/ui/button";
import { mcpVendorNames } from "@/i18n/untranslated/productNames";
import { microsoftAppScript } from "./microsoft";
import { slackAppUrl } from "./slack";

interface VendorSetupStepProps {
  vendor: string;
  callbackUrl: string;
  presets: DiscoverableMCPServer[];
}

const ACCEPTED_CALLBACK = new Map([
  ["slack", /^https:/],
  ["microsoft", /^(https:|http:\/\/localhost[:/])/],
  ["google", /^(https:|http:\/\/(localhost|127\.0\.0\.1)[:/])/],
]);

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
  const scopes = [...new Set(presets.flatMap((preset) => preset.oauth_client?.scopes ?? []))];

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
  if (scopes.length === 0) return null;
  return (
    <p className="text-xs break-words text-muted-foreground">
      {t("mcpServers.vendorClient.scopes", { scopes: scopes.join(" ") })}
    </p>
  );
};

export const VendorSetupStep: React.FC<VendorSetupStepProps> = (props) => {
  const { t } = useTranslation();
  const { vendor, callbackUrl, presets } = props;
  return (
    <>
      <VendorStep {...props} />
      {ACCEPTED_CALLBACK.get(vendor)?.test(callbackUrl) === false && (
        <p className="text-xs text-warning">
          {t("mcpServers.vendorClient.httpsNeeded", { vendor: mcpVendorNames[vendor] ?? vendor })}
        </p>
      )}
      <SetupGuides presets={presets} />
    </>
  );
};
