"use client";

import { useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import anthropicLogo from "../../../../../public/assets/logos/anthropic.svg";
import openaiLogo from "../../../../../public/assets/logos/openai_small.svg";
import { useUISettings } from "@/app/(dashboard)/hooks/uiSettings/useUISettings";
import { useUpdateUISettings } from "@/app/(dashboard)/hooks/uiSettings/useUpdateUISettings";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { getGatewayBaseUrl } from "@/components/networking";
import {
  AGENT_INSTRUCTIONS_MAX_LENGTH,
  AGENT_INSTRUCTIONS_VARIABLES,
  DEFAULT_AGENT_INSTRUCTIONS_TEMPLATE,
  PREVIEW_VIRTUAL_KEY_PLACEHOLDER,
  hasCustomAgentInstructionsTemplate,
  insertTemplateVariable,
  isDefaultAgentInstructionsTemplate,
  renderAgentInstructions,
} from "@/components/shared/agentInstructionsTemplate";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Label } from "@/components/ui/label";
import { Skeleton } from "@/components/ui/skeleton";
import { Textarea } from "@/components/ui/textarea";
import { productNames } from "@/i18n/untranslated/productNames";
import { toast } from "@/lib/toast";

type SaveUISettings = ReturnType<typeof useUpdateUISettings>["mutate"];

export default function AgentInstructionsSettings() {
  const { t } = useTranslation();
  const { accessToken } = useAuthorized();
  const { data, isLoading } = useUISettings();
  const { mutate: saveSettings, isPending } = useUpdateUISettings(accessToken);

  const rawSaved = data?.values?.agent_instructions_template;
  const savedTemplate = hasCustomAgentInstructionsTemplate(rawSaved) ? rawSaved : null;
  const isConfigOwned = data?.source?.agent_instructions_template === "config";
  const isCustomized = savedTemplate !== null;

  return (
    <Card>
      <CardHeader>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <CardTitle>{t("adminPanel.agentInstructionsSettings.title")}</CardTitle>
          <Badge variant={isCustomized ? "secondary" : "outline"}>
            {isCustomized
              ? t("adminPanel.agentInstructionsSettings.status.custom")
              : t("adminPanel.agentInstructionsSettings.status.default")}
          </Badge>
        </div>
        <CardDescription>{t("adminPanel.agentInstructionsSettings.description")}</CardDescription>
      </CardHeader>
      <CardContent>
        {isLoading ? (
          <Skeleton className="h-56 w-full" />
        ) : (
          <AgentInstructionsSettingsForm
            key={savedTemplate ?? "__default__"}
            savedTemplate={savedTemplate}
            isConfigOwned={isConfigOwned}
            isPending={isPending}
            saveSettings={saveSettings}
          />
        )}
      </CardContent>
    </Card>
  );
}

interface AgentInstructionsSettingsFormProps {
  savedTemplate: string | null;
  isConfigOwned: boolean;
  isPending: boolean;
  saveSettings: SaveUISettings;
}

function AgentInstructionsSettingsForm({
  savedTemplate,
  isConfigOwned,
  isPending,
  saveSettings,
}: AgentInstructionsSettingsFormProps) {
  const { t } = useTranslation();
  const [draft, setDraft] = useState(savedTemplate ?? DEFAULT_AGENT_INSTRUCTIONS_TEMPLATE);
  const [showPreview, setShowPreview] = useState(false);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  const isCustomized = savedTemplate !== null;
  const draftIsCustom = !isDefaultAgentInstructionsTemplate(draft);
  const effectiveDraft = draftIsCustom ? draft : null;
  const isDirty = effectiveDraft !== savedTemplate;
  const isOverLimit = draft.length > AGENT_INSTRUCTIONS_MAX_LENGTH;
  const canReset = isCustomized || draft !== DEFAULT_AGENT_INSTRUCTIONS_TEMPLATE;
  const controlsDisabled = isPending || isConfigOwned;

  const baseUrl = getGatewayBaseUrl().replace(/\/+$/, "");
  const previewText = renderAgentInstructions(baseUrl, PREVIEW_VIRTUAL_KEY_PLACEHOLDER, effectiveDraft);

  const handleInsertVariable = (variable: string) => {
    const textarea = textareaRef.current;
    const { nextValue, cursorPosition } = insertTemplateVariable(
      draft,
      variable,
      textarea?.selectionStart ?? null,
      textarea?.selectionEnd ?? null,
    );
    setDraft(nextValue);
    requestAnimationFrame(() => {
      if (!textarea) return;
      textarea.focus();
      textarea.setSelectionRange(cursorPosition, cursorPosition);
    });
  };

  const handleSave = () => {
    if (isOverLimit || !isDirty) return;
    saveSettings(
      { agent_instructions_template: effectiveDraft },
      {
        onSuccess: () => {
          toast.success(t("adminPanel.agentInstructionsSettings.toasts.updated"));
        },
        onError: (error) => {
          toast.fromError(error);
        },
      },
    );
  };

  const handleReset = () => {
    if (!isCustomized) {
      setDraft(DEFAULT_AGENT_INSTRUCTIONS_TEMPLATE);
      return;
    }
    saveSettings(
      { agent_instructions_template: null },
      {
        onSuccess: () => {
          setDraft(DEFAULT_AGENT_INSTRUCTIONS_TEMPLATE);
          toast.success(t("adminPanel.agentInstructionsSettings.toasts.reset"));
        },
        onError: (error) => {
          toast.fromError(error);
        },
      },
    );
  };

  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-col gap-2">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <Label htmlFor="agent-instructions-template">
            {t("adminPanel.agentInstructionsSettings.template.label")}
          </Label>
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="text-xs text-muted-foreground">
              {t("adminPanel.agentInstructionsSettings.template.insertVariable")}
            </span>
            {AGENT_INSTRUCTIONS_VARIABLES.map((variable) => (
              <Button
                key={variable}
                type="button"
                variant="outline"
                size="xs"
                className="font-mono"
                disabled={controlsDisabled}
                onClick={() => handleInsertVariable(variable)}
              >
                {variable}
              </Button>
            ))}
          </div>
        </div>

        <Textarea
          id="agent-instructions-template"
          ref={textareaRef}
          value={draft}
          onChange={(event) => setDraft(event.target.value)}
          rows={12}
          maxLength={AGENT_INSTRUCTIONS_MAX_LENGTH}
          disabled={controlsDisabled}
          className="font-mono text-sm"
        />

        <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-muted-foreground">
          <span>{t("adminPanel.agentInstructionsSettings.template.publicNote")}</span>
          <span className={isOverLimit ? "text-destructive" : undefined}>
            {t("adminPanel.agentInstructionsSettings.template.charCount", {
              count: draft.length,
              max: AGENT_INSTRUCTIONS_MAX_LENGTH,
            })}
          </span>
        </div>

        {isConfigOwned && (
          <p className="text-sm text-muted-foreground">{t("adminPanel.agentInstructionsSettings.managedByConfig")}</p>
        )}
      </div>

      {showPreview && (
        <div className="flex flex-col gap-2">
          <Label>{t("adminPanel.agentInstructionsSettings.preview.label")}</Label>
          <div className="rounded-md border border-border bg-muted/30 p-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <p className="text-sm font-medium">{t("shared.createdKeyDisplay.agentInstructions")}</p>
                {draftIsCustom ? (
                  <span className="text-xs text-muted-foreground">
                    {t("adminPanel.agentInstructionsSettings.preview.iconsHiddenNote")}
                  </span>
                ) : (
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
            </div>
            <pre className="mt-3 whitespace-pre-wrap break-words text-sm text-foreground">{previewText}</pre>
          </div>
        </div>
      )}

      <div className="flex flex-wrap items-center justify-between gap-2">
        <Button
          type="button"
          variant="outline"
          aria-expanded={showPreview}
          onClick={() => setShowPreview((visible) => !visible)}
        >
          {showPreview
            ? t("adminPanel.agentInstructionsSettings.preview.hide")
            : t("adminPanel.agentInstructionsSettings.preview.show")}
        </Button>

        <div className="flex items-center gap-2">
          <Button type="button" variant="outline" onClick={handleReset} disabled={controlsDisabled || !canReset}>
            {t("adminPanel.agentInstructionsSettings.actions.reset")}
          </Button>
          <Button type="button" onClick={handleSave} disabled={controlsDisabled || !isDirty || isOverLimit}>
            {isPending
              ? t("adminPanel.agentInstructionsSettings.actions.saving")
              : t("adminPanel.agentInstructionsSettings.actions.save")}
          </Button>
        </div>
      </div>
    </div>
  );
}
