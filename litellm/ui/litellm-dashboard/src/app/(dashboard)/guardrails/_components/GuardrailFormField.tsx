"use client";

import type { ParseKeys } from "i18next";
import { CircleHelp } from "lucide-react";
import React, { useEffect, useId } from "react";
import { useTranslation } from "react-i18next";
import {
  useController,
  useWatch,
  type Control,
  type ControllerRenderProps,
  type RegisterOptions,
} from "react-hook-form";
import { Field, FieldDescription, FieldError, FieldLabel } from "@/components/ui/field";
import { MultiSelect } from "@/components/shared/MultiSelect";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import {
  getLoggingOnlyScopeOptions,
  modeIncludesLoggingOnly,
  normalizeLoggingOnlyScopeChoice,
  type LoggingOnlyScopeChoice,
} from "./guardrail_info_helpers";

export interface GuardrailCriterion {
  name: string;
  weight: number | string;
  description?: string;
}

export interface GuardrailFormValues extends Record<string, unknown> {
  criteria?: GuardrailCriterion[];
  logging_only_scope_choice?: LoggingOnlyScopeChoice;
  logging_only_continue_on_input_failure?: boolean;
}
export type GuardrailFormControl = Control<GuardrailFormValues>;
export type GuardrailFieldRules = Pick<RegisterOptions<GuardrailFormValues, string>, "validate">;

export type GuardrailFieldControlProps = ControllerRenderProps<GuardrailFormValues, string> & {
  id: string;
  "aria-invalid": true | undefined;
  "aria-describedby": string | undefined;
};

const isBlank = (value: unknown): boolean =>
  value === undefined || value === null || value === "" || (Array.isArray(value) && value.length === 0);

export const requiredRule = (message: string): GuardrailFieldRules => ({
  validate: (value: unknown) => (isBlank(value) ? message : true),
});

export const asText = (value: unknown): string => {
  if (typeof value === "string") return value;
  if (typeof value === "number") return String(value);
  return "";
};

const LOGGING_ONLY_SCOPE_CHOICES: ReadonlySet<string> = new Set(
  getLoggingOnlyScopeOptions(true).map(({ value }) => value),
);

const isLoggingOnlyScopeChoice = (value: unknown): value is LoggingOnlyScopeChoice =>
  typeof value === "string" && LOGGING_ONLY_SCOPE_CHOICES.has(value);

export const asStringArray = (value: unknown): string[] => {
  if (Array.isArray(value)) return value.filter((entry): entry is string => typeof entry === "string");
  if (typeof value === "string" && value !== "") return [value];
  return [];
};

export const readRecord = (source: unknown, key: string): unknown =>
  source !== null && typeof source === "object" ? (source as Record<string, unknown>)[key] : undefined;

export const labelWithHint = (label: React.ReactNode, hint: string): React.ReactNode => (
  <>
    {label}
    <Tooltip>
      <TooltipTrigger render={<CircleHelp className="size-3.5 shrink-0 cursor-help text-muted-foreground" />} />
      <TooltipContent className="max-w-xs">{hint}</TooltipContent>
    </Tooltip>
  </>
);

export interface GuardrailFieldProps {
  control: GuardrailFormControl;
  name: string;
  label?: React.ReactNode;
  description?: React.ReactNode;
  rules?: GuardrailFieldRules;
  defaultValue?: unknown;
  className?: string;
  children: (control: GuardrailFieldControlProps) => React.ReactNode;
}

export const GuardrailField: React.FC<GuardrailFieldProps> = ({
  control,
  name,
  label,
  description,
  rules,
  defaultValue,
  className,
  children,
}) => {
  const reactId = useId();
  const controlId = `${reactId}-control`;
  const descriptionId = `${reactId}-description`;
  const errorId = `${reactId}-error`;
  const { field, fieldState } = useController({ control, name, rules, defaultValue });
  const invalid = fieldState.error !== undefined;
  const describedBy =
    [description !== undefined ? descriptionId : undefined, invalid ? errorId : undefined]
      .filter((id): id is string => id !== undefined)
      .join(" ") || undefined;

  return (
    <Field data-invalid={invalid || undefined} className={className}>
      {label !== undefined && <FieldLabel htmlFor={controlId}>{label}</FieldLabel>}
      {children({ ...field, id: controlId, "aria-invalid": invalid || undefined, "aria-describedby": describedBy })}
      {description !== undefined && <FieldDescription id={descriptionId}>{description}</FieldDescription>}
      <FieldError id={errorId} errors={[fieldState.error]} />
    </Field>
  );
};

const MODE_DESCRIPTION_KEYS: Record<string, ParseKeys> = {
  pre_call: "guardrails.addForm.modeDescriptions.preCall",
  during_call: "guardrails.addForm.modeDescriptions.duringCall",
  post_call: "guardrails.addForm.modeDescriptions.postCall",
  logging_only: "guardrails.addForm.modeDescriptions.loggingOnly",
  pre_mcp_call: "guardrails.addForm.modeDescriptions.preMcpCall",
  during_mcp_call: "guardrails.addForm.modeDescriptions.duringMcpCall",
  post_mcp_call: "guardrails.addForm.modeDescriptions.postMcpCall",
};

export const GuardrailModeField = ({ control, modes }: { control: GuardrailFormControl; modes: string[] }) => {
  const { t } = useTranslation();
  return (
    <GuardrailField
      control={control}
      name="mode"
      label={labelWithHint(t("guardrails.addForm.fields.mode.label"), t("guardrails.addForm.fields.mode.hint"))}
    >
      {({ id, value, onChange, "aria-describedby": describedBy }) => (
        <MultiSelect
          id={id}
          aria-describedby={describedBy}
          options={modes.map((mode) => ({
            label: mode,
            value: mode,
            description: MODE_DESCRIPTION_KEYS[mode] ? t(MODE_DESCRIPTION_KEYS[mode]) : undefined,
          }))}
          value={asStringArray(value)}
          onValueChange={onChange}
          placeholder=""
        />
      )}
    </GuardrailField>
  );
};

const SKIP_MESSAGE_ITEMS: { labelKey: ParseKeys; value: string }[] = [
  { labelKey: "guardrails.formField.skipMessage.options.inherit", value: "inherit" },
  { labelKey: "guardrails.formField.skipMessage.options.yes", value: "yes" },
  { labelKey: "guardrails.formField.skipMessage.options.no", value: "no" },
];

export const SkipMessageSelect: React.FC<{ control: GuardrailFieldControlProps }> = ({ control }) => {
  const { t } = useTranslation();
  const { id, value, onChange, "aria-invalid": ariaInvalid, "aria-describedby": ariaDescribedBy } = control;
  const items = SKIP_MESSAGE_ITEMS.map(({ labelKey, value: itemValue }) => ({ label: t(labelKey), value: itemValue }));

  return (
    <Select items={items} value={asText(value) || null} onValueChange={onChange}>
      <SelectTrigger id={id} aria-invalid={ariaInvalid} aria-describedby={ariaDescribedBy} className="w-full">
        <SelectValue placeholder={t("guardrails.formField.skipMessage.placeholder")} />
      </SelectTrigger>
      <SelectContent>
        {items.map((item) => (
          <SelectItem key={item.value} value={item.value}>
            {item.label}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  );
};

export const LoggingOnlyScopeSelect: React.FC<{
  control: GuardrailFieldControlProps;
  directionalScopeSupported: boolean;
}> = ({ control, directionalScopeSupported }) => {
  const { t } = useTranslation();
  const { id, value, onChange, "aria-invalid": ariaInvalid, "aria-describedby": ariaDescribedBy } = control;
  const items = getLoggingOnlyScopeOptions(directionalScopeSupported, t);

  useEffect(() => {
    const currentChoice = isLoggingOnlyScopeChoice(value) ? value : "default";
    const choice = normalizeLoggingOnlyScopeChoice(currentChoice, directionalScopeSupported);
    if (choice !== value) onChange(choice);
  }, [value, directionalScopeSupported, onChange]);

  return (
    <Select items={items} value={asText(value) || "default"} onValueChange={onChange}>
      <SelectTrigger id={id} aria-invalid={ariaInvalid} aria-describedby={ariaDescribedBy} className="w-full">
        <SelectValue placeholder={t("guardrails.formField.loggingOnlyScope.placeholder")} />
      </SelectTrigger>
      <SelectContent>
        {items.map((item) => (
          <SelectItem key={item.value} value={item.value}>
            {item.label}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  );
};

export const LoggingOnlyScopeField: React.FC<{
  control: GuardrailFormControl;
  mode: unknown;
  directionalScopeSupported: boolean;
}> = ({ control, mode, directionalScopeSupported }) => {
  const { t } = useTranslation();
  const scopeChoice = useWatch({ control, name: "logging_only_scope_choice" });
  const continueDisabled = scopeChoice === "input" || scopeChoice === "output";
  if (!modeIncludesLoggingOnly(mode)) return null;

  return (
    <>
      <GuardrailField
        control={control}
        name="logging_only_scope_choice"
        label={labelWithHint(
          t("guardrails.formField.loggingOnlyScope.label"),
          t("guardrails.formField.loggingOnlyScope.hint"),
        )}
      >
        {(fieldControl) => (
          <LoggingOnlyScopeSelect control={fieldControl} directionalScopeSupported={directionalScopeSupported} />
        )}
      </GuardrailField>
      <GuardrailField
        control={control}
        name="logging_only_continue_on_input_failure"
        label={labelWithHint(
          t("guardrails.formField.continueOnInputFailure.label"),
          t("guardrails.formField.continueOnInputFailure.hint"),
        )}
      >
        {(fieldControl) => (
          <Switch
            id={fieldControl.id}
            checked={!continueDisabled && fieldControl.value === true}
            disabled={continueDisabled}
            onCheckedChange={fieldControl.onChange}
            aria-invalid={fieldControl["aria-invalid"]}
            aria-describedby={fieldControl["aria-describedby"]}
            aria-label={t("guardrails.formField.continueOnInputFailure.label")}
          />
        )}
      </GuardrailField>
    </>
  );
};
