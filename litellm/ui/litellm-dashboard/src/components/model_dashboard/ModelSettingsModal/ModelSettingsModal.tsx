"use client";

import { ConfigType, useProxyConfig } from "@/app/(dashboard)/hooks/proxyConfig/useProxyConfig";
import { useStoreModelInDB } from "@/app/(dashboard)/hooks/storeModelInDB/useStoreModelInDB";
import { toast } from "@/lib/toast";
import { FieldGroup } from "@/components/ui/field";
import { FormDialog } from "@/components/shared/form/FormDialog";
import { FormErrorAlert } from "@/components/shared/form/FormErrorAlert";
import { FormField } from "@/components/shared/form/FormField";
import { FormFooter } from "@/components/shared/form/FormFooter";
import { labelWithHint } from "@/components/shared/form/LabelWithHint";
import { Switch } from "@/components/ui/switch";
import { TooltipProvider } from "@/components/ui/tooltip";
import { Skeleton } from "@/components/ui/skeleton";
import React, { useEffect, useMemo } from "react";
import { useTranslation } from "react-i18next";
import { applyServerErrors } from "@/lib/forms/applyServerErrors";
import { useFormSubmitLock } from "@/lib/forms/useFormSubmitLock";
import { useZodForm } from "@/lib/forms/useZodForm";
import { configToModelSettings } from "./mapper";
import { modelSettingsSchema, type ModelSettingsFields } from "./schema";

interface ModelSettingsModalProps {
  isVisible: boolean;
  onCancel: () => void;
  onSuccess?: () => void;
}

const MODEL_SETTINGS_SERVER_FIELD_MAP: Record<string, keyof ModelSettingsFields> = {
  field_value: "store_model_in_db",
  store_model_in_db: "store_model_in_db",
};

const ModelSettingsModal: React.FC<ModelSettingsModalProps> = ({ isVisible, onCancel, onSuccess }) => {
  const { t } = useTranslation();
  const { mutateAsync, isPending } = useStoreModelInDB();
  const { data: proxyConfigData, isLoading: isLoadingConfig, refetch } = useProxyConfig(ConfigType.GENERAL_SETTINGS);

  useEffect(() => {
    if (isVisible) {
      refetch();
    }
  }, [isVisible, refetch]);

  const initialValues = useMemo(() => configToModelSettings(proxyConfigData), [proxyConfigData]);
  const formOptions = {
    defaultValues: initialValues,
    values: initialValues,
    resetOptions: {
      keepDirtyValues: true,
      keepErrors: true,
    },
    mode: "onTouched" as const,
  };
  const form = useZodForm(modelSettingsSchema, formOptions);

  const resetForm = () => {
    form.reset(initialValues, { keepDirtyValues: false, keepErrors: false });
  };

  const { isSubmitting, onSubmit } = useFormSubmitLock(form, async (formValues: ModelSettingsFields) => {
    form.clearErrors("root.serverError");
    try {
      await mutateAsync(formValues);
      form.reset(formValues, { keepDirtyValues: false, keepErrors: false });
      toast.success(t("modelDashboard.modelSettingsModal.toasts.saveSuccess"));
      onSuccess?.();
    } catch (error) {
      applyServerErrors(error, form, {
        fieldMap: MODEL_SETTINGS_SERVER_FIELD_MAP,
        fallbackMessage: t("modelDashboard.modelSettingsModal.saveFailedFallback"),
      });
    }
  });

  const submitting = isSubmitting || isPending;

  const handleCancel = () => {
    if (submitting) return;
    resetForm();
    onCancel();
  };

  return (
    <FormDialog
      open={isVisible}
      onOpenChange={(open) => {
        if (!open) onCancel();
      }}
      onReset={resetForm}
      isSubmitting={submitting}
      title={t("modelDashboard.modelSettingsModal.title")}
      titleClassName="text-base"
      contentClassName="max-h-[calc(100dvh-2rem)] overflow-y-auto"
    >
      <TooltipProvider>
        <form onSubmit={onSubmit} noValidate>
          <FieldGroup>
            <FormField
              control={form.control}
              name="store_model_in_db"
              label={labelWithHint(
                t("modelDashboard.modelSettingsModal.storeModelInDb.label"),
                proxyConfigData?.find((f) => f.field_name === "store_model_in_db")?.field_description ||
                  t("modelDashboard.modelSettingsModal.storeModelInDb.hint"),
              )}
            >
              {({
                id,
                ref,
                value,
                onChange,
                onBlur,
                "aria-invalid": ariaInvalid,
                "aria-describedby": ariaDescribedBy,
              }) =>
                isLoadingConfig ? (
                  <Skeleton
                    role="status"
                    aria-label={t("modelDashboard.modelSettingsModal.loading")}
                    className="h-[18.4px] w-8 rounded-full"
                  />
                ) : (
                  <Switch
                    id={id}
                    ref={ref}
                    checked={Boolean(value)}
                    onCheckedChange={onChange}
                    onBlur={onBlur}
                    aria-invalid={ariaInvalid}
                    aria-describedby={ariaDescribedBy}
                    className="w-fit"
                  />
                )
              }
            </FormField>
          </FieldGroup>

          <FormErrorAlert message={form.formState.errors.root?.serverError?.message} className="mt-4" />

          <FormFooter
            isSubmitting={submitting}
            submitDisabled={isLoadingConfig}
            cancelLabel={t("modelDashboard.modelSettingsModal.cancel")}
            onCancel={handleCancel}
            submitLabel={t("modelDashboard.modelSettingsModal.save")}
            submittingLabel={t("modelDashboard.modelSettingsModal.saving")}
          />
        </form>
      </TooltipProvider>
    </FormDialog>
  );
};

export default ModelSettingsModal;
