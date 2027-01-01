import { useTranslation } from "react-i18next";
import { z } from "zod";

import { useCloudZeroCreate } from "@/app/(dashboard)/hooks/cloudzero/useCloudZeroCreate";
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
import {
  buildCloudZeroCreatePayload,
  CLOUDZERO_SERVER_FIELD_MAP,
  EMPTY_CLOUDZERO_FORM_VALUES,
} from "./cloudZeroPayload";

interface CloudZeroCreationModalProps {
  open: boolean;
  onOk: () => void;
  onCancel: () => void;
}

const createSchema = z.object({
  api_key: z.string().min(1, { error: () => i18n.t("loggingAndAlerts.cloudZero.form.apiKeyRequired") }),
  connection_id: z.string().min(1, { error: () => i18n.t("loggingAndAlerts.cloudZero.form.connectionIdRequired") }),
  timezone: z.string(),
});

export default function CloudZeroCreationModal({ open, onOk, onCancel }: CloudZeroCreationModalProps) {
  const { t } = useTranslation();
  const { accessToken } = useAuthorized();
  const form = useZodForm(createSchema, { defaultValues: EMPTY_CLOUDZERO_FORM_VALUES, mode: "onTouched" });
  const { mutateAsync } = useCloudZeroCreate(accessToken || "");

  const resetForm = () => form.reset(EMPTY_CLOUDZERO_FORM_VALUES);

  const { isSubmitting, onSubmit } = useFormSubmitLock(form, async (values) => {
    form.clearErrors("root.serverError");
    try {
      await mutateAsync(buildCloudZeroCreatePayload(values));
      toast.success(t("loggingAndAlerts.cloudZero.createModal.toasts.created"));
      resetForm();
      onOk();
    } catch (error) {
      applyServerErrors(error, form, {
        fallbackMessage: t("loggingAndAlerts.cloudZero.createModal.toasts.createFailed"),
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
      title={t("loggingAndAlerts.cloudZero.createModal.title")}
      contentClassName="max-h-[calc(100dvh-2rem)] overflow-y-auto"
    >
      <TooltipProvider>
        <form onSubmit={onSubmit} noValidate>
          <FieldGroup>
            <FormField
              control={form.control}
              name="api_key"
              required
              label={t("loggingAndAlerts.cloudZero.form.apiKey")}
            >
              {(field) => (
                <CloudZeroApiKeyInput {...field} placeholder={t("loggingAndAlerts.cloudZero.form.apiKeyPlaceholder")} />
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
            cancelLabel={t("loggingAndAlerts.cloudZero.createModal.cancel")}
            onCancel={handleCancel}
            submitLabel={t("loggingAndAlerts.cloudZero.createModal.submit")}
            submittingLabel={t("loggingAndAlerts.cloudZero.createModal.submitting")}
          />
        </form>
      </TooltipProvider>
    </FormDialog>
  );
}
