import React, { useEffect, useMemo, useRef, useState } from "react";
import { useController } from "react-hook-form";
import { useTranslation } from "react-i18next";
import { useCallbacks } from "@/app/(dashboard)/hooks/routerSettings/useCallbacks";
import { useRouterSettings, type RouterSettingsField } from "@/app/(dashboard)/hooks/routerSettings/useRouterSettings";
import { useUpdateConfig } from "@/app/(dashboard)/hooks/routerSettings/useUpdateConfig";
import { FormErrorAlert } from "@/components/shared/form/FormErrorAlert";
import { FormFooter } from "@/components/shared/form/FormFooter";
import { applyServerErrors } from "@/lib/forms/applyServerErrors";
import { useFormSubmitLock } from "@/lib/forms/useFormSubmitLock";
import { useZodForm } from "@/lib/forms/useZodForm";
import RouterSettingsForm, { RouterSettingsFormValue } from "./RouterSettingsForm";
import { RouterSettingsSource, SOURCE_UNKNOWN_HINT, isOwnedByConfig } from "./ConfigOwned";
import { toRouterSettingsPayload, validateRouterSettingInput, type RouterSettingInputError } from "./mapper";
import { routerSettingsSchema } from "./schema";

interface RouterSettingsProps {
  accessToken: string | null;
  userRole: string | null;
  userID: string | null;
}

type RouterFieldMetadata = Pick<RouterSettingsField, "ui_field_name" | "field_description" | "options" | "link">;

const RouterSettings: React.FC<RouterSettingsProps> = ({ accessToken, userRole, userID }) => {
  const { t } = useTranslation();
  const formRef = useRef<HTMLFormElement>(null);
  const form = useZodForm(routerSettingsSchema, {
    defaultValues: { selectedStrategy: null, enableTagFiltering: false },
    mode: "onTouched",
  });
  const { control, setValue, clearErrors } = form;
  const { field: strategy } = useController({ control, name: "selectedStrategy" });
  const { field: tagFiltering } = useController({ control, name: "enableTagFiltering" });
  const [fieldErrors, setFieldErrors] = useState<Record<string, string | undefined>>({});
  const [saved, setSaved] = useState(false);

  const canFetch = Boolean(accessToken && userRole && userID);
  const callbacksQuery = useCallbacks(accessToken, canFetch);
  const routerSettingsQuery = useRouterSettings(accessToken, canFetch);
  const updateConfig = useUpdateConfig(accessToken);

  const routerSettings = useMemo<RouterSettingsFormValue["routerSettings"]>(() => {
    const raw = callbacksQuery.data?.router_settings;
    if (!raw) return {};
    const { model_group_retry_policy: _omit, ...rest } = raw;
    return rest;
  }, [callbacksQuery.data]);

  const routerSettingsSource = useMemo<RouterSettingsSource | null>(() => {
    if (routerSettingsQuery.isError || !routerSettingsQuery.isSuccess) {
      return null;
    }
    return routerSettingsQuery.data?.source ?? {};
  }, [routerSettingsQuery.data, routerSettingsQuery.isError, routerSettingsQuery.isSuccess]);

  const { routerFieldsMetadata, availableRoutingStrategies, routingStrategyDescriptions } = useMemo(() => {
    const data = routerSettingsQuery.data;
    const fieldsMap: Record<string, RouterFieldMetadata> = {};
    let strategies: string[] = [];

    if (data?.fields) {
      data.fields.forEach((field) => {
        fieldsMap[field.field_name] = {
          ui_field_name: field.ui_field_name,
          field_description: field.field_description,
          options: field.options,
          link: field.link,
        };
      });
      const routingStrategyField = data.fields.find((field) => field.field_name === "routing_strategy");
      if (routingStrategyField?.options) {
        strategies = routingStrategyField.options;
      }
    }

    return {
      routerFieldsMetadata: fieldsMap,
      availableRoutingStrategies: strategies,
      routingStrategyDescriptions: data?.routing_strategy_descriptions ?? {},
    };
  }, [routerSettingsQuery.data]);

  useEffect(() => {
    const raw = callbacksQuery.data?.router_settings;
    if (!raw) return;
    setValue("selectedStrategy", raw.routing_strategy || null);
  }, [callbacksQuery.data, setValue]);

  useEffect(() => {
    const fields = routerSettingsQuery.data?.fields;
    if (!fields) return;
    const tagFilteringField = fields.find((field) => field.field_name === "enable_tag_filtering");
    if (typeof tagFilteringField?.field_value === "boolean") {
      setValue("enableTagFiltering", tagFilteringField.field_value);
    }
  }, [routerSettingsQuery.data, setValue]);

  const formatInputError = (code: RouterSettingInputError) =>
    code === "invalidJson"
      ? t("routerSettingsForm.validation.invalidJson")
      : t("routerSettingsForm.validation.invalidNumber");

  const handleFieldBlur = (name: string, rawValue: string) => {
    const errorCode = validateRouterSettingInput(name, rawValue);
    setFieldErrors((prev) => ({
      ...prev,
      [name]: errorCode ? formatInputError(errorCode) : undefined,
    }));
  };

  const handleFieldChange = (name: string, rawValue: string) => {
    setSaved(false);
    clearErrors("root.serverError");
    setFieldErrors((prev) => {
      if (!prev[name]) return prev;
      const errorCode = validateRouterSettingInput(name, rawValue);
      return {
        ...prev,
        [name]: errorCode ? formatInputError(errorCode) : undefined,
      };
    });
  };

  const readInput = (name: string) =>
    formRef.current?.querySelector<HTMLInputElement>(`input[name="${name}"]`)?.value ??
    document.querySelector<HTMLInputElement>(`input[name="${name}"]`)?.value;

  const { isSubmitting, onSubmit } = useFormSubmitLock(form, async (values) => {
    if (!accessToken || routerSettingsSource === null) {
      return;
    }

    setSaved(false);
    clearErrors("root.serverError");

    const nextFieldErrors: Record<string, string | undefined> = {};
    let firstInvalidName: string | null = null;

    const editableInputs = formRef.current?.querySelectorAll<HTMLInputElement>("input[name]") ?? [];
    editableInputs.forEach((input) => {
      const name = input.name;
      if (!name || input.disabled || isOwnedByConfig(routerSettingsSource, name)) {
        return;
      }
      const errorCode = validateRouterSettingInput(name, input.value);
      if (errorCode) {
        nextFieldErrors[name] = formatInputError(errorCode);
        if (!firstInvalidName) {
          firstInvalidName = name;
        }
      }
    });

    if (firstInvalidName) {
      setFieldErrors(nextFieldErrors);
      formRef.current?.querySelector<HTMLInputElement>(`input[name="${firstInvalidName}"]`)?.focus();
      return;
    }

    setFieldErrors({});
    const payload = toRouterSettingsPayload({ ...values, routerSettings }, routerSettingsSource, readInput);

    try {
      await updateConfig.mutateAsync(payload);
      setSaved(true);
    } catch (error) {
      applyServerErrors(error, form, {
        fallbackMessage: t("routerSettingsForm.page.updateFailed"),
      });
    }
  });

  const handleFormChange = ({ selectedStrategy, enableTagFiltering }: RouterSettingsFormValue) => {
    setSaved(false);
    clearErrors("root.serverError");
    setValue(strategy.name, selectedStrategy);
    setValue(tagFiltering.name, enableTagFiltering);
  };

  if (!accessToken) {
    return null;
  }

  return (
    <form ref={formRef} onSubmit={onSubmit} noValidate className="w-full">
      <RouterSettingsForm
        value={{ routerSettings, selectedStrategy: strategy.value, enableTagFiltering: tagFiltering.value }}
        onChange={handleFormChange}
        routerFieldsMetadata={routerFieldsMetadata}
        availableRoutingStrategies={availableRoutingStrategies}
        routingStrategyDescriptions={routingStrategyDescriptions}
        routerSettingsSource={routerSettingsSource ?? {}}
        fieldErrors={fieldErrors}
        onFieldBlur={handleFieldBlur}
        onFieldChange={handleFieldChange}
      />

      <FormErrorAlert message={form.formState.errors.root?.serverError?.message} className="mt-4" />

      <FormFooter
        isSubmitting={isSubmitting}
        submitLabel={t("routerSettingsForm.page.save")}
        submittingLabel={t("routerSettingsForm.page.saving")}
        submitDisabled={routerSettingsSource === null}
        submitTitle={routerSettingsSource === null ? t(SOURCE_UNKNOWN_HINT) : undefined}
        cancelLabel={t("routerSettingsForm.page.reset")}
        onCancel={() => window.location.reload()}
        savedMessage={saved ? t("routerSettingsForm.page.saved") : undefined}
        bordered
        className="mt-6"
      />
    </form>
  );
};

export default RouterSettings;
export { RouterSettingsForm };
export type { RouterSettingsFormValue };
