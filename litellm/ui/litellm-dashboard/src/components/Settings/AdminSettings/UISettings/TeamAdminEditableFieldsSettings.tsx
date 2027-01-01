"use client";

import type { ParseKeys } from "i18next";
import { CircleHelp } from "lucide-react";
import { Fragment, type ReactNode, type Ref, useEffect, useId, useRef, useState } from "react";
import { Controller } from "react-hook-form";
import { useTranslation } from "react-i18next";
import { z } from "zod";

import { useUISettings } from "@/app/(dashboard)/hooks/uiSettings/useUISettings";
import {
  useUpdateUISettings,
  type UpdateUISettingsRequest,
  type UpdateUISettingsResponse,
} from "@/app/(dashboard)/hooks/uiSettings/useUpdateUISettings";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { parseErrorMessage } from "@/components/shared/errorUtils";
import { FormErrorAlert } from "@/components/shared/form/FormErrorAlert";
import { FormFooter } from "@/components/shared/form/FormFooter";
import {
  parseSupportedTeamAdminEditableFields,
  parseTeamAdminEditableFields,
  TEAM_ADMIN_METADATA_FIELD,
  TEAM_ADMIN_RAISE_MAX_BUDGET_PERMISSION,
  teamAdminFieldLabel,
  type TeamAdminSettingsField,
} from "@/components/team/teamAdminEditAccess";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Checkbox } from "@/components/ui/checkbox";
import { FieldError, FieldLegend, FieldSet } from "@/components/ui/field";
import { Skeleton } from "@/components/ui/skeleton";
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from "@/components/ui/tooltip";
import { cn } from "@/lib/cva.config";
import { applyServerErrors } from "@/lib/forms/applyServerErrors";
import { useFormSubmitLock } from "@/lib/forms/useFormSubmitLock";
import { useZodForm } from "@/lib/forms/useZodForm";

const editableFieldsSchema = z.object({ team_admin_editable_team_fields: z.array(z.string()) });

const SERVER_FIELD_MAP = {
  team_admin_editable_team_fields: "team_admin_editable_team_fields",
} as const;

type SaveEditableFieldsAsync = (settings: UpdateUISettingsRequest) => Promise<UpdateUISettingsResponse>;

const MAX_BUDGET_FIELD: TeamAdminSettingsField = "max_budget";

const RAISE_MAX_BUDGET_HELP_LABEL: ParseKeys = "adminPanel.teamAdminEditableFields.raiseMaxBudgetHelp.ariaLabel";
const RAISE_MAX_BUDGET_TOOLTIP: ParseKeys = "adminPanel.teamAdminEditableFields.raiseMaxBudgetHelp.tooltip";
const METADATA_HELP_LABEL: ParseKeys = "adminPanel.teamAdminEditableFields.metadataHelp.ariaLabel";
const METADATA_TOOLTIP: ParseKeys = "adminPanel.teamAdminEditableFields.metadataHelp.tooltip";
const TEAM_ADMIN_FIELDS_DOCS_URL =
  "https://docs.litellm.ai/docs/proxy/access_control#choosing-what-team-admins-can-edit";

const toggleEditableField = (
  supportedFields: readonly string[],
  draft: readonly string[],
  name: string,
  checked: boolean,
): string[] => {
  const selected = supportedFields.filter((item) => (item === name ? checked : draft.includes(item)));
  return selected.includes(MAX_BUDGET_FIELD)
    ? selected
    : selected.filter((item) => item !== TEAM_ADMIN_RAISE_MAX_BUDGET_PERMISSION);
};

export default function TeamAdminEditableFieldsSettings() {
  const { t } = useTranslation();
  const { accessToken } = useAuthorized();
  const { data, isLoading } = useUISettings();
  const { mutateAsync: saveSettingsAsync } = useUpdateUISettings(accessToken);
  const supportedFields = parseSupportedTeamAdminEditableFields(data?.field_schema);
  const savedFields = parseTeamAdminEditableFields(data?.values);
  const enabledFields = supportedFields.filter((field) => savedFields.includes(field));

  return (
    <Card>
      <CardHeader>
        <div className="flex items-center gap-2">
          <CardTitle>{t("adminPanel.teamAdminEditableFields.title")}</CardTitle>
          <Badge variant={enabledFields.length > 0 ? "secondary" : "outline"}>
            {enabledFields.length > 0
              ? t("adminPanel.teamAdminEditableFields.enabledCount", { count: enabledFields.length })
              : t("adminPanel.teamAdminEditableFields.noneEnabled")}
          </Badge>
        </div>
        <CardDescription>
          {data?.field_schema?.properties?.team_admin_editable_team_fields?.description ??
            t("adminPanel.teamAdminEditableFields.defaultDescription")}
        </CardDescription>
      </CardHeader>
      <CardContent>
        {isLoading ? (
          <Skeleton className="h-16 w-full" />
        ) : (
          <TeamAdminEditableFieldsForm
            enabledFields={enabledFields}
            supportedFields={supportedFields}
            saveSettingsAsync={saveSettingsAsync}
          />
        )}
      </CardContent>
    </Card>
  );
}

interface TeamAdminEditableFieldsFormProps {
  enabledFields: readonly string[];
  supportedFields: readonly string[];
  saveSettingsAsync: SaveEditableFieldsAsync;
}

function TeamAdminEditableFieldsForm({
  enabledFields,
  supportedFields,
  saveSettingsAsync,
}: TeamAdminEditableFieldsFormProps) {
  const { t } = useTranslation();
  const errorId = useId();
  const form = useZodForm(editableFieldsSchema, {
    mode: "onTouched",
    defaultValues: { team_admin_editable_team_fields: [...enabledFields] },
  });
  const [saved, setSaved] = useState(false);
  const lastEnabledKeyRef = useRef(enabledFields.join(","));

  useEffect(() => {
    const nextKey = enabledFields.join(",");
    if (nextKey === lastEnabledKeyRef.current) {
      return;
    }
    lastEnabledKeyRef.current = nextKey;
    if (!form.formState.isDirty) {
      form.reset({ team_admin_editable_team_fields: [...enabledFields] });
    }
  }, [enabledFields, form]);

  useEffect(() => {
    const subscription = form.watch((_values, { type }) => {
      if (type === "change") {
        setSaved(false);
      }
    });
    return () => subscription.unsubscribe();
  }, [form]);

  const { isSubmitting, onSubmit: submit } = useFormSubmitLock(form, async (values) => {
    setSaved(false);
    form.clearErrors("root");
    try {
      await saveSettingsAsync(values);
      form.reset(values);
      setSaved(true);
    } catch (error) {
      applyServerErrors(error, form, {
        fieldMap: SERVER_FIELD_MAP,
        fallbackMessage: parseErrorMessage(error),
      });
    }
  });

  if (supportedFields.length === 0) {
    return (
      <p className="text-sm italic text-muted-foreground">{t("adminPanel.teamAdminEditableFields.unsupported")}</p>
    );
  }

  const raiseMaxBudgetSupported = supportedFields.includes(TEAM_ADMIN_RAISE_MAX_BUDGET_PERMISSION);
  const listedFields = supportedFields.filter((name) => name !== TEAM_ADMIN_RAISE_MAX_BUDGET_PERMISSION);

  const renderFieldGroup = ({
    field,
    fieldState,
  }: {
    field: { value: string[]; onChange: (value: string[]) => void; ref: Ref<HTMLButtonElement> };
    fieldState: { error?: { message?: string } };
  }) => {
    const toggle = (name: string) => (checked: boolean) =>
      field.onChange(toggleEditableField(supportedFields, field.value, name, checked));
    const hasError = Boolean(fieldState.error);
    return (
      <FieldSet
        aria-invalid={hasError || undefined}
        aria-describedby={hasError ? errorId : undefined}
        className="gap-2"
      >
        <FieldLegend className="sr-only">{t("adminPanel.teamAdminEditableFields.title")}</FieldLegend>
        {listedFields.map((name, index) => (
          <Fragment key={name}>
            <EditableFieldCheckbox
              name={name}
              checkboxRef={index === 0 ? field.ref : undefined}
              checked={field.value.includes(name)}
              disabled={isSubmitting}
              onCheckedChange={toggle(name)}
              help={
                name === TEAM_ADMIN_METADATA_FIELD ? (
                  <FieldHelp label={t(METADATA_HELP_LABEL)} text={t(METADATA_TOOLTIP)} />
                ) : undefined
              }
            />
            {name === MAX_BUDGET_FIELD && raiseMaxBudgetSupported && (
              <EditableFieldCheckbox
                name={TEAM_ADMIN_RAISE_MAX_BUDGET_PERMISSION}
                checked={field.value.includes(TEAM_ADMIN_RAISE_MAX_BUDGET_PERMISSION)}
                disabled={isSubmitting || !field.value.includes(MAX_BUDGET_FIELD)}
                onCheckedChange={toggle(TEAM_ADMIN_RAISE_MAX_BUDGET_PERMISSION)}
                className="ml-6"
                help={<FieldHelp label={t(RAISE_MAX_BUDGET_HELP_LABEL)} text={t(RAISE_MAX_BUDGET_TOOLTIP)} />}
              />
            )}
          </Fragment>
        ))}
        <FieldError id={errorId} errors={fieldState.error ? [fieldState.error] : undefined} />
      </FieldSet>
    );
  };

  return (
    <form onSubmit={(event) => void submit(event)} noValidate className="space-y-4">
      <Controller control={form.control} name="team_admin_editable_team_fields" render={renderFieldGroup} />

      <FormErrorAlert message={form.formState.errors.root?.serverError?.message} />

      <FormFooter
        submitLabel={t("adminPanel.teamAdminEditableFields.save")}
        submittingLabel={t("adminPanel.teamAdminEditableFields.saving")}
        isSubmitting={isSubmitting}
        savedMessage={saved ? t("adminPanel.teamAdminEditableFields.saved") : undefined}
      />
    </form>
  );
}

interface EditableFieldCheckboxProps {
  name: string;
  checkboxRef?: Ref<HTMLButtonElement>;
  checked: boolean;
  disabled: boolean;
  onCheckedChange: (checked: boolean) => void;
  className?: string;
  help?: ReactNode;
}

function EditableFieldCheckbox({
  name,
  checkboxRef,
  checked,
  disabled,
  onCheckedChange,
  className,
  help,
}: EditableFieldCheckboxProps) {
  const checkboxId = `team-admin-editable-${name}`;
  return (
    <div className={cn("flex items-center gap-2", className)}>
      <label htmlFor={checkboxId} className="flex cursor-pointer items-center gap-2">
        <Checkbox
          id={checkboxId}
          ref={checkboxRef}
          checked={checked}
          disabled={disabled}
          onCheckedChange={onCheckedChange}
        />
        <span className="text-sm text-foreground">{teamAdminFieldLabel(name)}</span>
      </label>
      {help}
    </div>
  );
}

interface FieldHelpProps {
  label: string;
  text: string;
}

function FieldHelp({ label, text }: FieldHelpProps) {
  const { t } = useTranslation();
  return (
    <TooltipProvider>
      <Tooltip>
        <TooltipTrigger
          type="button"
          aria-label={label}
          className="inline-flex cursor-help items-center rounded-sm text-muted-foreground focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none"
        >
          <CircleHelp className="size-3.5" />
        </TooltipTrigger>
        <TooltipContent>
          <span>
            {text}{" "}
            <a href={TEAM_ADMIN_FIELDS_DOCS_URL} target="_blank" rel="noopener noreferrer" className="underline">
              {t("adminPanel.teamAdminEditableFields.learnMore")}
            </a>
          </span>
        </TooltipContent>
      </Tooltip>
    </TooltipProvider>
  );
}
