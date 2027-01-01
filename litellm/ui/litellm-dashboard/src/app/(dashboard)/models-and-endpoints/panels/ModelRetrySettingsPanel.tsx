"use client";

import { useEffect, useState, type Dispatch, type SetStateAction } from "react";
import { useController } from "react-hook-form";
import { useTranslation } from "react-i18next";
import { useCallbacks } from "@/app/(dashboard)/hooks/routerSettings/useCallbacks";
import { useUpdateRetryPolicy } from "@/app/(dashboard)/hooks/routerSettings/useUpdateRetryPolicy";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import ModelRetrySettingsTab from "@/app/(dashboard)/models-and-endpoints/components/ModelRetrySettingsTab";
import { useModelDashboardData } from "@/app/(dashboard)/models-and-endpoints/useModelDashboardData";
import { applyServerErrors } from "@/lib/forms/applyServerErrors";
import { useFormSubmitLock } from "@/lib/forms/useFormSubmitLock";
import { useZodForm } from "@/lib/forms/useZodForm";
import { toRetryPolicyPayload, toRetrySettings } from "./model-retry-settings/mapper";
import { RetryPolicyDraft, retrySettingsSchema } from "./model-retry-settings/schema";

const initialDraft = toRetrySettings({}).draft;

export default function ModelRetrySettingsPanel() {
  const { t } = useTranslation();
  const { accessToken, userId: userID, userRole } = useAuthorized();
  const { availableModelGroups } = useModelDashboardData();
  const canFetch = Boolean(accessToken && userID && userRole);
  const callbacksQuery = useCallbacks(accessToken, canFetch);
  const updateRetryPolicy = useUpdateRetryPolicy(accessToken);

  const form = useZodForm(retrySettingsSchema, {
    defaultValues: { scope: "global", draft: initialDraft },
    mode: "onTouched",
  });
  const { control, getValues, setValue, clearErrors } = form;
  const { field: scope } = useController({ control, name: "scope" });
  const {
    field: {
      value: { policies },
    },
  } = useController({ control, name: "draft" });
  const [saved, setSaved] = useState(false);

  const defaultRetry = callbacksQuery.data?.router_settings?.num_retries ?? 2;

  const setPolicy = <Key extends keyof typeof policies>(key: Key, update: SetStateAction<(typeof policies)[Key]>) => {
    setSaved(false);
    clearErrors("root.serverError");
    const current = getValues("draft").policies;
    setValue(
      "draft",
      new RetryPolicyDraft({
        ...current,
        [key]: typeof update === "function" ? update(current[key]) : update,
      }),
    );
  };
  const setGlobalRetryPolicy: Dispatch<SetStateAction<typeof policies.retry_policy>> = (update) =>
    setPolicy("retry_policy", update);
  const setModelGroupRetryPolicy: Dispatch<SetStateAction<typeof policies.model_group_retry_policy>> = (update) =>
    setPolicy("model_group_retry_policy", update);

  useEffect(() => {
    const routerSettings = callbacksQuery.data?.router_settings;
    if (!routerSettings) {
      return;
    }
    const { draft } = toRetrySettings(routerSettings);
    setValue("draft", draft);
  }, [callbacksQuery.data, setValue]);

  const handleScopeChange = (value: string | null) => {
    setSaved(false);
    clearErrors("root.serverError");
    scope.onChange(value);
  };

  const { isSubmitting, onSubmit } = useFormSubmitLock(form, async (values) => {
    setSaved(false);
    clearErrors("root.serverError");
    try {
      await updateRetryPolicy.mutateAsync(toRetryPolicyPayload(values.draft));
      setSaved(true);
    } catch (error) {
      applyServerErrors(error, form, {
        fallbackMessage: t("modelsAndEndpoints.modelRetrySettingsPanel.toasts.saveFailed"),
      });
    }
  });

  return (
    <ModelRetrySettingsTab
      selectedModelGroup={scope.value}
      setSelectedModelGroup={handleScopeChange}
      availableModelGroups={availableModelGroups}
      globalRetryPolicy={policies.retry_policy}
      setGlobalRetryPolicy={setGlobalRetryPolicy}
      defaultRetry={defaultRetry}
      modelGroupRetryPolicy={policies.model_group_retry_policy}
      setModelGroupRetryPolicy={setModelGroupRetryPolicy}
      handleSaveRetrySettings={() => void onSubmit()}
      onSubmit={onSubmit}
      isSaving={isSubmitting}
      serverError={form.formState.errors.root?.serverError?.message}
      savedMessage={saved ? t("modelsAndEndpoints.modelRetrySettingsPanel.saved") : undefined}
    />
  );
}
