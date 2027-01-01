import React from "react";
import { useTranslation } from "react-i18next";
import { Info } from "lucide-react";
import { SimpleTooltip } from "@/components/ui/tooltip";
import { Label } from "@/components/ui/label";
import { RadioGroup, RadioGroupItem } from "@/components/ui/radio-group";
import {
  CLASSIFIER_CALLER_SYSTEM_PROMPT_MODES,
  DEFAULT_CLASSIFIER_CALLER_SYSTEM_PROMPT,
  type ClassifierCallerSystemPrompt,
} from "./ComplexityRouterConfig";

interface Props {
  value: ClassifierCallerSystemPrompt | undefined;
  onChange: (mode: ClassifierCallerSystemPrompt) => void;
}

const CallerSystemPromptSetting = ({ value, onChange }: Props) => {
  const { t } = useTranslation();
  const label = t("addModel.classificationMethodConfig.callerSystemPrompt.label");
  return (
    <div>
      <div className="flex items-center gap-2 mb-1">
        <strong className="font-semibold">{label}</strong>
        <SimpleTooltip content={t("addModel.classificationMethodConfig.callerSystemPrompt.tooltip")}>
          <Info className="size-4 text-muted-foreground" />
        </SimpleTooltip>
      </div>
      <RadioGroup
        value={value ?? DEFAULT_CLASSIFIER_CALLER_SYSTEM_PROMPT}
        onValueChange={(mode: unknown) => {
          const picked = CLASSIFIER_CALLER_SYSTEM_PROMPT_MODES.find((candidate) => candidate === mode);
          if (picked) onChange(picked);
        }}
        aria-label={label}
      >
        <div className="inline-flex flex-col gap-2">
          {CLASSIFIER_CALLER_SYSTEM_PROMPT_MODES.map((mode) => (
            <Label key={mode} className="items-start font-normal leading-normal">
              <RadioGroupItem value={mode} className="mt-0.5" />
              <span>
                <span>{t(`addModel.classificationMethodConfig.callerSystemPrompt.${mode}`)}</span>
                <span className="block text-xs text-muted-foreground">
                  {t(`addModel.classificationMethodConfig.callerSystemPrompt.${mode}Hint`)}
                </span>
              </span>
            </Label>
          ))}
        </div>
      </RadioGroup>
    </div>
  );
};

export default CallerSystemPromptSetting;
