import React, { useState } from "react";
import { CopyToClipboard } from "react-copy-to-clipboard";
import { ChevronDown, ChevronUp } from "lucide-react";
import { Trans, useTranslation } from "react-i18next";
import anthropicLogo from "../../../public/assets/logos/anthropic.svg";
import openaiLogo from "../../../public/assets/logos/openai_small.svg";
import { useUISettings } from "@/app/(dashboard)/hooks/uiSettings/useUISettings";
import { getGatewayBaseUrl } from "@/components/networking";
import { Button } from "@/components/ui/button";
import { toast } from "@/lib/toast";
import { productNames } from "@/i18n/untranslated/productNames";
import { hasCustomAgentInstructionsTemplate, renderAgentInstructions } from "./agentInstructionsTemplate";

interface CreatedKeyDisplayProps {
  apiKey: string;
}

export const buildAgentInstructions = (baseUrl: string, apiKey: string, customTemplate?: string | null): string =>
  renderAgentInstructions(baseUrl, apiKey, customTemplate);

/**
 * Shared component for displaying a newly-created virtual key.
 * Used on the Virtual Keys page and in the Add Agent wizard.
 */
const CreatedKeyDisplay: React.FC<CreatedKeyDisplayProps> = ({ apiKey }) => {
  const { t } = useTranslation();
  const { data: uiSettings } = useUISettings();
  const [copied, setCopied] = useState(false);
  const [instructionsCopied, setInstructionsCopied] = useState(false);
  const [showInstructions, setShowInstructions] = useState(false);
  const baseUrl = getGatewayBaseUrl().replace(/\/+$/, "");
  const customTemplate = uiSettings?.values?.agent_instructions_template;
  const isCustomized = hasCustomAgentInstructionsTemplate(customTemplate);
  const instructions = buildAgentInstructions(baseUrl, apiKey, customTemplate);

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

      <p className="text-sm text-muted-foreground mt-4 mb-1">{t("shared.createdKeyDisplay.gatewayUrl")}</p>
      <div className="bg-muted rounded-md p-2.5 mb-2.5 flex items-center justify-between gap-2">
        <pre className="m-0 whitespace-normal break-words text-foreground">{baseUrl}</pre>
        <CopyToClipboard
          text={baseUrl}
          onCopy={() => toast.success(t("shared.createdKeyDisplay.toasts.gatewayUrlCopied"))}
        >
          <Button type="button" variant="outline" className="shrink-0">
            {t("shared.createdKeyDisplay.copyUrl")}
          </Button>
        </CopyToClipboard>
      </div>

      <div className="mt-4 rounded-md border border-border p-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <p className="text-sm font-medium">{t("shared.createdKeyDisplay.agentInstructions")}</p>
            {!isCustomized && (
              <>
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
              </>
            )}
          </div>
          <div className="flex items-center gap-2">
            <CopyToClipboard text={instructions} onCopy={handleCopyInstructions}>
              <Button type="button">
                {instructionsCopied
                  ? t("shared.createdKeyDisplay.copied")
                  : t("shared.createdKeyDisplay.copyInstructions")}
              </Button>
            </CopyToClipboard>
            <Button
              type="button"
              variant="outline"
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
