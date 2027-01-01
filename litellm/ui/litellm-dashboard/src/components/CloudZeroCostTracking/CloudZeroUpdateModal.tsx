import { useTranslation } from "react-i18next";
import { z } from "zod";

import { useCloudZeroUpdateSettings } from "@/app/(dashboard)/hooks/cloudzero/useCloudZeroSettings";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { FieldGroup } from "@/components/ui/field";
import { FormDialog } from "@/components/shared/form/FormDialog";
import { FormErrorAlert } from "@/components/shared/form/FormErrorAlert";
import { FormField } from "@/components/shared/form/FormField";
import { FormFooter } from "@/components/shared/form/FormFooter";
import { labelWithHint } from "@/components/shared/form/LabelWithHint";
import { Input } from "@/components/ui/input";
import { TooltipProvider } from "@/components/ui/tooltip";
import i18n from "@/i18n/i18n";
import { applyServerErrors } from "@/lib/forms/applyServerErrors";
import { useFormSubmitLock } from "@/lib/forms/useFormSubmitLock";
import { useZodForm } from "@/lib/forms/useZodForm";
import { toast } from "@/lib/toast";

import { CloudZeroApiKeyInput } from "./CloudZeroFormControls";
import { buildCloudZeroUpdatePayload, CLOUDZERO_SERVER_FIELD_MAP, type CloudZeroFormValues } from "./cloudZeroPayload";
import { CloudZeroSettings } from "./types";

interface CloudZeroUpdateModalProps {
  open: boolean;
  onOk: () => void;
  onCancel: () => void;
  settings: CloudZeroSettings;
}

const updateSchema = z.object({
  api_key: z.string(),
  connection_id: z.string().min(1, { error: () => i18n.t("loggingAndAlerts.cloudZero.form.connectionIdRequired") }),
  timezone: z.string(),
});

export default function CloudZeroUpdateModal({ open, onOk, onCancel, settings }: CloudZeroUpdateModalProps) {
  const { t } = useTranslation();
  const { accessToken } = useAuthorized();
  const seededValues: CloudZeroFormValues = {
    api_key: "",
    connection_id: settings.connection_id ?? "",
    timezone: settings.timezone || "UTC",
  };
  const form = useZodForm(updateSchema, { values: seededValues, mode: "onTouched" });
  const { mutateAsync } = useCloudZeroUpdateSettings(accessToken || "");

  const resetForm = () => form.reset(seededValues);

  const { isSubmitting, onSubmit } = useFormSubmitLock(form, async (values) => {
    form.clearErrors("root.serverError");
    try {
      await mutateAsync(buildCloudZeroUpdatePayload(values));
      toast.success(t("loggingAndAlerts.cloudZero.updateModal.toasts.updated"));
      form.reset({ ...values, api_key: "", timezone: values.timezone || "UTC" });
      onOk();
    } catch (error) {
      applyServerErrors(error, form, {
        fallbackMessage: t("loggingAndAlerts.cloudZero.updateModal.toasts.updateFailed"),
        fieldMap: CLOUDZERO_SERVER_FIELD_MAP,
      });
    }
  });

  const handleCancel = () => {
    resetForm();
    onCancel();
  };

  return (
    <FormDialog
      open={open}
      onOpenChange={(nextOpen) => {
        if (!nextOpen) onCancel();
      }}
      onReset={resetForm}
      keepFocusOnButtonPress
      isSubmitting={isSubmitting}
      title={t("loggingAndAlerts.cloudZero.updateModal.title")}
      contentClassName="max-h-[calc(100dvh-2rem)] overflow-y-auto"
    >
      <TooltipProvider>
        <form onSubmit={onSubmit} noValidate>
          <FieldGroup>
            <FormField
              control={form.control}
              name="api_key"
              label={labelWithHint(
                t("loggingAndAlerts.cloudZero.form.apiKey"),
                t("loggingAndAlerts.cloudZero.updateModal.apiKeyHint"),
              )}
            >
              {(field) => (
                <CloudZeroApiKeyInput
                  {...field}
                  placeholder={t("loggingAndAlerts.cloudZero.updateModal.apiKeyPlaceholder")}
                />
              )}
            </FormField>
            <FormField
              control={form.control}
              name="connection_id"
              required
              label={t("loggingAndAlerts.cloudZero.form.connectionId")}
            >
              {(field) => (
                <Input {...field} placeholder={t("loggingAndAlerts.cloudZero.form.connectionIdPlaceholder")} />
              )}
            </FormField>
            <FormField
              control={form.control}
              name="timezone"
              label={labelWithHint(
                t("loggingAndAlerts.cloudZero.form.timezone"),
                t("loggingAndAlerts.cloudZero.form.timezoneHint"),
              )}
            >
              {(field) => <Input {...field} placeholder="UTC" />}
            </FormField>
          </FieldGroup>

          <FormErrorAlert message={form.formState.errors.root?.serverError?.message} className="mt-4" />

          <FormFooter
            isSubmitting={isSubmitting}
            cancelLabel={t("loggingAndAlerts.cloudZero.updateModal.cancel")}
            onCancel={handleCancel}
            submitLabel={t("loggingAndAlerts.cloudZero.updateModal.submit")}
            submittingLabel={t("loggingAndAlerts.cloudZero.updateModal.submitting")}
          />
        </form>
      </TooltipProvider>
    </FormDialog>
  );
}
