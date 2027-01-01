"use client";

import {
  ConfigType,
  GeneralSettingsFieldName,
  useDeleteProxyConfigField,
  useProxyConfig,
} from "@/app/(dashboard)/hooks/proxyConfig/useProxyConfig";
import { useStoreRequestInSpendLogs } from "@/app/(dashboard)/hooks/storeRequestInSpendLogs/useStoreRequestInSpendLogs";
import { applyServerErrors } from "@/lib/forms/applyServerErrors";
import { useFormSubmitLock } from "@/lib/forms/useFormSubmitLock";
import { useZodForm } from "@/lib/forms/useZodForm";
import { parseErrorMessage } from "@/components/shared/errorUtils";
import { FieldGroup } from "@/components/ui/field";
import { FormErrorAlert } from "@/components/shared/form/FormErrorAlert";
import { FormField } from "@/components/shared/form/FormField";
import { FormFooter } from "@/components/shared/form/FormFooter";
import { Input } from "@/components/ui/input";
import { InputGroup, InputGroupAddon, InputGroupInput } from "@/components/ui/input-group";
import { Switch } from "@/components/ui/switch";
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from "@/components/ui/tooltip";
import { Skeleton } from "@/components/ui/skeleton";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { CircleHelp, Clock } from "lucide-react";
import type { ParseKeys } from "i18next";
import React, { useCallback, useEffect, useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { countDisplay, formToPayload, omittedFieldNames, storedValuesToForm } from "./mapper";
import { loggingSettingsSchema, type LoggingSettingsFormValues } from "./schema";

const STORE_PROMPTS_FIELD_NAME = "store_prompts_in_spend_logs";

const SERVER_FIELD_MAP: Record<string, keyof LoggingSettingsFormValues> = {
  [STORE_PROMPTS_FIELD_NAME]: STORE_PROMPTS_FIELD_NAME,
  [GeneralSettingsFieldName.MAXIMUM_SPEND_LOGS_RETENTION_PERIOD]:
    GeneralSettingsFieldName.MAXIMUM_SPEND_LOGS_RETENTION_PERIOD,
  [GeneralSettingsFieldName.MAXIMUM_SPEND_LOGS_CLEANUP_BATCH_SIZE]:
    GeneralSettingsFieldName.MAXIMUM_SPEND_LOGS_CLEANUP_BATCH_SIZE,
  [GeneralSettingsFieldName.MAXIMUM_SPEND_LOGS_CLEANUP_MAX_BATCHES]:
    GeneralSettingsFieldName.MAXIMUM_SPEND_LOGS_CLEANUP_MAX_BATCHES,
  [GeneralSettingsFieldName.MAXIMUM_SPEND_LOGS_CLEANUP_RUN_BUDGET]:
    GeneralSettingsFieldName.MAXIMUM_SPEND_LOGS_CLEANUP_RUN_BUDGET,
  [GeneralSettingsFieldName.MAXIMUM_SPEND_LOGS_CLEANUP_BATCH_TIMEOUT]:
    GeneralSettingsFieldName.MAXIMUM_SPEND_LOGS_CLEANUP_BATCH_TIMEOUT,
  [`general_settings.${STORE_PROMPTS_FIELD_NAME}`]: STORE_PROMPTS_FIELD_NAME,
  [`general_settings.${GeneralSettingsFieldName.MAXIMUM_SPEND_LOGS_RETENTION_PERIOD}`]:
    GeneralSettingsFieldName.MAXIMUM_SPEND_LOGS_RETENTION_PERIOD,
  [`general_settings.${GeneralSettingsFieldName.MAXIMUM_SPEND_LOGS_CLEANUP_BATCH_SIZE}`]:
    GeneralSettingsFieldName.MAXIMUM_SPEND_LOGS_CLEANUP_BATCH_SIZE,
  [`general_settings.${GeneralSettingsFieldName.MAXIMUM_SPEND_LOGS_CLEANUP_MAX_BATCHES}`]:
    GeneralSettingsFieldName.MAXIMUM_SPEND_LOGS_CLEANUP_MAX_BATCHES,
  [`general_settings.${GeneralSettingsFieldName.MAXIMUM_SPEND_LOGS_CLEANUP_RUN_BUDGET}`]:
    GeneralSettingsFieldName.MAXIMUM_SPEND_LOGS_CLEANUP_RUN_BUDGET,
  [`general_settings.${GeneralSettingsFieldName.MAXIMUM_SPEND_LOGS_CLEANUP_BATCH_TIMEOUT}`]:
    GeneralSettingsFieldName.MAXIMUM_SPEND_LOGS_CLEANUP_BATCH_TIMEOUT,
};

interface OptionalField {
  readonly name: GeneralSettingsFieldName;
  readonly kind: "duration" | "count";
  readonly label: ParseKeys;
  readonly placeholder: ParseKeys;
  readonly fallbackTooltip: ParseKeys;
}

const OPTIONAL_FIELDS: readonly OptionalField[] = [
  {
    name: GeneralSettingsFieldName.MAXIMUM_SPEND_LOGS_RETENTION_PERIOD,
    kind: "duration",
    label: "adminPanel.loggingSettings.fields.retentionPeriod.label",
    placeholder: "adminPanel.loggingSettings.fields.retentionPeriod.placeholder",
    fallbackTooltip: "adminPanel.loggingSettings.fields.retentionPeriod.hint",
  },
  {
    name: GeneralSettingsFieldName.MAXIMUM_SPEND_LOGS_CLEANUP_BATCH_SIZE,
    kind: "count",
    label: "adminPanel.loggingSettings.fields.cleanupBatchSize.label",
    placeholder: "adminPanel.loggingSettings.fields.cleanupBatchSize.placeholder",
    fallbackTooltip: "adminPanel.loggingSettings.fields.cleanupBatchSize.hint",
  },
  {
    name: GeneralSettingsFieldName.MAXIMUM_SPEND_LOGS_CLEANUP_MAX_BATCHES,
    kind: "count",
    label: "adminPanel.loggingSettings.fields.cleanupMaxBatches.label",
    placeholder: "adminPanel.loggingSettings.fields.cleanupMaxBatches.placeholder",
    fallbackTooltip: "adminPanel.loggingSettings.fields.cleanupMaxBatches.hint",
  },
  {
    name: GeneralSettingsFieldName.MAXIMUM_SPEND_LOGS_CLEANUP_RUN_BUDGET,
    kind: "duration",
    label: "adminPanel.loggingSettings.fields.cleanupRunBudget.label",
    placeholder: "adminPanel.loggingSettings.fields.cleanupRunBudget.placeholder",
    fallbackTooltip: "adminPanel.loggingSettings.fields.cleanupRunBudget.hint",
  },
  {
    name: GeneralSettingsFieldName.MAXIMUM_SPEND_LOGS_CLEANUP_BATCH_TIMEOUT,
    kind: "duration",
    label: "adminPanel.loggingSettings.fields.cleanupBatchTimeout.label",
    placeholder: "adminPanel.loggingSettings.fields.cleanupBatchTimeout.placeholder",
    fallbackTooltip: "adminPanel.loggingSettings.fields.cleanupBatchTimeout.hint",
  },
];

const labelWithHint = (label: string, hint: string): React.ReactNode => (
  <>
    {label}
    <Tooltip>
      <TooltipTrigger render={<CircleHelp className="size-3.5 shrink-0 cursor-help text-muted-foreground" />} />
      <TooltipContent>{hint}</TooltipContent>
    </Tooltip>
  </>
);

interface LoggingSettingsFormProps {
  initialValues: LoggingSettingsFormValues;
  describeField: (name: string, fallback: string) => string;
  onSubmit: (formValues: LoggingSettingsFormValues) => Promise<void>;
}

const LoggingSettingsForm: React.FC<LoggingSettingsFormProps> = ({ initialValues, describeField, onSubmit }) => {
  const { t } = useTranslation();
  const form = useZodForm(loggingSettingsSchema, {
    mode: "onTouched",
    defaultValues: initialValues,
  });
  const [saved, setSaved] = useState(false);

  useEffect(() => {
    const subscription = form.watch((_values, { type }) => {
      if (type === "change") {
        setSaved(false);
      }
    });
    return () => subscription.unsubscribe();
  }, [form]);

  const { isSubmitting, onSubmit: handleSubmit } = useFormSubmitLock(form, async (values) => {
    setSaved(false);
    form.clearErrors("root");
    try {
      await onSubmit(values);
      if (JSON.stringify(form.getValues()) === JSON.stringify(values)) {
        form.reset(values);
        setSaved(true);
      } else {
        form.reset(values, { keepValues: true });
      }
    } catch (error) {
      applyServerErrors(error, form, {
        fieldMap: SERVER_FIELD_MAP,
        fallbackMessage: t("adminPanel.loggingSettings.toasts.saveFailed", {
          error: parseErrorMessage(error),
        }),
      });
    }
  });

  return (
    <TooltipProvider>
      <form onSubmit={handleSubmit} noValidate>
        <FieldGroup>
          <FormField
            control={form.control}
            name={STORE_PROMPTS_FIELD_NAME}
            label={labelWithHint(
              t("adminPanel.loggingSettings.fields.storePrompts.label"),
              describeField(STORE_PROMPTS_FIELD_NAME, t("adminPanel.loggingSettings.fields.storePrompts.hint")),
            )}
          >
            {({ id, value, onChange, onBlur, "aria-invalid": ariaInvalid, "aria-describedby": ariaDescribedBy }) => (
              <Switch
                id={id}
                checked={Boolean(value)}
                onCheckedChange={onChange}
                onBlur={onBlur}
                aria-invalid={ariaInvalid}
                aria-describedby={ariaDescribedBy}
                className="w-fit"
              />
            )}
          </FormField>

          {OPTIONAL_FIELDS.map((field) => (
            <FormField
              key={field.name}
              control={form.control}
              name={field.name}
              label={labelWithHint(t(field.label), describeField(field.name, t(field.fallbackTooltip)))}
            >
              {({ ref, onChange, onBlur, ...control }) =>
                field.kind === "duration" ? (
                  <InputGroup>
                    <InputGroupInput
                      {...control}
                      ref={ref}
                      onChange={(event) => onChange(event.target.value)}
                      onBlur={onBlur}
                      placeholder={t(field.placeholder)}
                    />
                    <InputGroupAddon>
                      <Clock />
                    </InputGroupAddon>
                  </InputGroup>
                ) : (
                  <Input
                    {...control}
                    ref={ref}
                    type="number"
                    onChange={(event) => onChange(event.target.value)}
                    onBlur={(event) => {
                      onChange(countDisplay(event.target.value));
                      onBlur();
                    }}
                    placeholder={t(field.placeholder)}
                  />
                )
              }
            </FormField>
          ))}
        </FieldGroup>

        <FormErrorAlert message={form.formState.errors.root?.serverError?.message} className="mt-4" />

        <FormFooter
          submitLabel={t("adminPanel.loggingSettings.save")}
          submittingLabel={t("adminPanel.loggingSettings.saving")}
          isSubmitting={isSubmitting}
          savedMessage={saved ? t("adminPanel.loggingSettings.saved") : undefined}
          className="mt-6"
        />
      </form>
    </TooltipProvider>
  );
};

const LoggingSettings: React.FC = () => {
  const { t } = useTranslation();
  const { mutateAsync } = useStoreRequestInSpendLogs();
  const { mutateAsync: deleteFieldAsync } = useDeleteProxyConfigField();
  const { data: proxyConfigData, isLoading: isLoadingConfig } = useProxyConfig(ConfigType.GENERAL_SETTINGS);

  const describeField = (name: string, fallback: string) =>
    proxyConfigData?.find((field) => field.field_name === name)?.field_description || fallback;

  const storedValue = useCallback(
    (name: string) => proxyConfigData?.find((field) => field.field_name === name)?.field_value,
    [proxyConfigData],
  );

  const isStored = (name: GeneralSettingsFieldName) => {
    const value = storedValue(name);
    return value !== null && value !== undefined;
  };

  const initialValues = useMemo(() => storedValuesToForm(storedValue), [storedValue]);

  // Clearing a field rewrites the whole stored general_settings object server
  // side, so these must run one at a time: in parallel the last write back wins
  // and silently restores the fields the earlier ones just cleared.
  const clearStoredFieldsInSequence = async (
    fieldNames: readonly GeneralSettingsFieldName[],
  ): Promise<readonly GeneralSettingsFieldName[]> => {
    const failed: GeneralSettingsFieldName[] = [];
    for (const fieldName of fieldNames) {
      try {
        await deleteFieldAsync({
          config_type: ConfigType.GENERAL_SETTINGS,
          field_name: fieldName,
        });
      } catch {
        failed.push(fieldName);
      }
    }
    return failed;
  };

  const handleFormSubmit = async (formValues: LoggingSettingsFormValues) => {
    const updateParams = formToPayload(formValues);
    const fieldsToClear = omittedFieldNames(
      updateParams,
      OPTIONAL_FIELDS.map((field) => field.name),
      isStored,
    );

    if (fieldsToClear.length > 0) {
      const failed = await clearStoredFieldsInSequence(fieldsToClear);
      if (failed.length > 0) {
        // Reporting an unqualified success here would tell the admin a setting
        // was reset to its default while the old value is still in force.
        throw new Error(t("adminPanel.loggingSettings.toasts.clearFailed", { fields: failed.join(", ") }));
      }
    }

    await mutateAsync(updateParams);
  };

  return (
    <Card>
      <CardHeader className="border-b">
        <CardTitle>{t("adminPanel.loggingSettings.title")}</CardTitle>
      </CardHeader>
      <CardContent>
        <div className="flex w-full flex-col gap-6">
          <p className="mb-0 text-muted-foreground">{t("adminPanel.loggingSettings.description")}</p>

          {isLoadingConfig ? (
            <div className="flex flex-col gap-3">
              <Skeleton className="h-4 w-2/5" />
              <Skeleton className="h-4 w-full" />
              <Skeleton className="h-4 w-full" />
              <Skeleton className="h-4 w-full" />
              <Skeleton className="h-4 w-3/5" />
            </div>
          ) : (
            <LoggingSettingsForm
              initialValues={initialValues}
              describeField={describeField}
              onSubmit={handleFormSubmit}
            />
          )}
        </div>
      </CardContent>
    </Card>
  );
};

export default LoggingSettings;
