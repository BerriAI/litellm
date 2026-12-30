import React, { useId, useState } from "react";
import { CopyToClipboard } from "react-copy-to-clipboard";
import { ChevronDown, ChevronUp } from "lucide-react";
import { Trans, useTranslation } from "react-i18next";
import anthropicLogo from "../../../public/assets/logos/anthropic.svg";
import openaiLogo from "../../../public/assets/logos/openai_small.svg";
import { useUISettings } from "@/app/(dashboard)/hooks/uiSettings/useUISettings";
import { getGatewayBaseUrl, isGatewayPinnedByControlPlane } from "@/components/networking";
import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";
import { parseGatewayUrls, selectedGatewayUrlIndex, type GatewayUrl } from "@/lib/gatewayUrls";
import { toast } from "@/lib/toast";
import { productNames } from "@/i18n/untranslated/productNames";

interface CreatedKeyDisplayProps {
  apiKey: string;
}

export const buildAgentInstructions = (baseUrl: string, apiKey: string): string => {
  const normalizedBaseUrl = baseUrl.replace(/\/+$/, "");
  const endpointIntroduction =
    "LiteLLM is a gateway that exposes OpenAI and Anthropic compatible APIs. " +
    `Send the Virtual Key as a Bearer token (Authorization: Bearer ${apiKey}) to:`;

  return [
    "Use this LiteLLM AI gateway for model inference.",
    "",
    `Gateway URL: ${normalizedBaseUrl}`,
    `Virtual Key: ${apiKey}`,
    "",
    endpointIntroduction,
    `- POST ${normalizedBaseUrl}/v1/chat/completions (OpenAI Chat Completions)`,
    `- POST ${normalizedBaseUrl}/v1/responses (OpenAI Responses)`,
    `- POST ${normalizedBaseUrl}/v1/messages (Anthropic Messages)`,
    `- GET ${normalizedBaseUrl}/v1/models (models this key can use)`,
    "",
    `To run Claude Code through this gateway, set ANTHROPIC_BASE_URL=${normalizedBaseUrl} and ANTHROPIC_AUTH_TOKEN=${apiKey}.`,
    `To run Codex through this gateway, set OPENAI_BASE_URL=${normalizedBaseUrl}/v1 and OPENAI_API_KEY=${apiKey}.`,
    "",
    "Docs for everything else LiteLLM supports: https://docs.litellm.ai/docs/",
  ].join("\n");
};

/**
 * Shared component for displaying a newly-created virtual key.
 * Used on the Virtual Keys page and in the Add Agent wizard.
 */
const CreatedKeyDisplay: React.FC<CreatedKeyDisplayProps> = ({ apiKey }) => {
  const { t } = useTranslation();
  const [copied, setCopied] = useState(false);
  const [instructionsCopied, setInstructionsCopied] = useState(false);
  const [showInstructions, setShowInstructions] = useState(false);
  const [pickedGateway, setPickedGateway] = useState<GatewayUrl | null>(null);
  const regionSelectId = useId();
  const { data: uiSettings, isLoading, isFetched, failureCount } = useUISettings();
  const defaultBaseUrl = getGatewayBaseUrl().replace(/\/+$/, "");
  const isPinned = isGatewayPinnedByControlPlane();
  const isFirstAttempt = !isFetched && failureCount === 0;
  const isGatewayPending = isLoading && isFirstAttempt && !isPinned;
  const gatewayUrls = isPinned ? [] : parseGatewayUrls(uiSettings?.values);
  const selectedIndex = selectedGatewayUrlIndex(gatewayUrls, pickedGateway, defaultBaseUrl);
  const baseUrl = gatewayUrls[selectedIndex]?.url ?? defaultBaseUrl;
  const instructions = buildAgentInstructions(baseUrl, apiKey);

  const handleCopy = () => {
    setCopied(true);
    toast.success(t("shared.createdKeyDisplay.toasts.keyCopied"));
    setTimeout(() => setCopied(false), 2000);
  };

  const handleCopyInstructions = () => {
    setInstructionsCopied(true);
    toast.success(t("shared.createdKeyDisplay.toasts.instructionsCopied"));
    setTimeout(() => setInstructionsCopied(false), 2000);
  };

  return (
    <div>
      <p className="mb-2">
        <Trans i18nKey="shared.createdKeyDisplay.saveWarning" components={{ bold: <b /> }} />
      </p>

      <p className="text-sm text-muted-foreground mt-3 mb-1">{t("shared.createdKeyDisplay.virtualKey")}</p>
      <div className="bg-muted rounded-md p-2.5 mb-2.5">
        <pre className="m-0 whitespace-normal break-words text-foreground">{apiKey}</pre>
      </div>

      <CopyToClipboard text={apiKey} onCopy={handleCopy}>
        <Button className="mt-3">
          {copied ? t("shared.createdKeyDisplay.copied") : t("shared.createdKeyDisplay.copyVirtualKey")}
        </Button>
      </CopyToClipboard>

      {gatewayUrls.length > 0 && (
        <div className="mt-4">
          <Label htmlFor={regionSelectId} className="mb-1 font-normal text-muted-foreground">
            {t("shared.createdKeyDisplay.region")}
          </Label>
          <Select
            value={selectedIndex}
            items={gatewayUrls.map((gateway, index) => ({ value: index, label: gateway.name }))}
            onValueChange={(index) => setPickedGateway(index === null ? null : gatewayUrls[index])}
          >
            <SelectTrigger id={regionSelectId} className="w-full">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {gatewayUrls.map((gateway, index) => (
                <SelectItem key={index} value={index}>
                  {gateway.name}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>
      )}

      <p className="text-sm text-muted-foreground mt-4 mb-1">{t("shared.createdKeyDisplay.gatewayUrl")}</p>
      <div className="bg-muted rounded-md p-2.5 mb-2.5 flex items-center justify-between gap-2">
        {isGatewayPending ? (
          <Skeleton className="h-5 w-64" />
        ) : (
          <pre className="m-0 whitespace-normal break-words text-foreground">{baseUrl}</pre>
        )}
        <CopyToClipboard
          text={baseUrl}
          onCopy={() => toast.success(t("shared.createdKeyDisplay.toasts.gatewayUrlCopied"))}
        >
          <Button type="button" variant="outline" className="shrink-0" disabled={isGatewayPending}>
            {t("shared.createdKeyDisplay.copyUrl")}
          </Button>
        </CopyToClipboard>
      </div>

      <div className="mt-4 rounded-md border border-border p-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <p className="text-sm font-medium">{t("shared.createdKeyDisplay.agentInstructions")}</p>
            <img
              src={anthropicLogo.src}
              alt={productNames.claudeCode}
              title={productNames.claudeCode}
              className="size-5 object-contain"
            />
            <img
              src={openaiLogo.src}
              alt={productNames.codex}
              title={productNames.codex}
              className="size-5 object-contain"
            />
          </div>
          <div className="flex items-center gap-2">
            <CopyToClipboard text={instructions} onCopy={handleCopyInstructions}>
              <Button type="button" disabled={isGatewayPending}>
                {instructionsCopied
                  ? t("shared.createdKeyDisplay.copied")
                  : t("shared.createdKeyDisplay.copyInstructions")}
              </Button>
            </CopyToClipboard>
            <Button
              type="button"
              variant="outline"
              disabled={isGatewayPending}
              aria-expanded={showInstructions}
              onClick={() => setShowInstructions((expanded) => !expanded)}
            >
              {showInstructions ? t("shared.createdKeyDisplay.hide") : t("shared.createdKeyDisplay.show")}
              {showInstructions ? (
                <ChevronUp aria-hidden="true" className="size-4" />
              ) : (
                <ChevronDown aria-hidden="true" className="size-4" />
              )}
            </Button>
          </div>
        </div>
        {showInstructions && (
          <pre className="mt-3 whitespace-pre-wrap break-words text-sm text-foreground">{instructions}</pre>
        )}
      </div>
    </div>
  );
};

export default CreatedKeyDisplay;
