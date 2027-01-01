import { TriangleAlert } from "lucide-react";
import { useTranslation } from "react-i18next";
import { z } from "zod";
import i18n from "@/i18n/i18n";
import { usePatchModel } from "@/app/(dashboard)/hooks/models/usePatchModel";
import { toast } from "@/lib/toast";
import { FieldGroup } from "@/components/ui/field";
import { FormDialog } from "@/components/shared/form/FormDialog";
import { FormErrorAlert } from "@/components/shared/form/FormErrorAlert";
import { FormField } from "@/components/shared/form/FormField";
import { FormFooter } from "@/components/shared/form/FormFooter";
import { Alert, AlertTitle } from "@/components/shared/Alert";
import { PasswordInput } from "@/components/shared/PasswordInput";
import { applyServerErrors } from "@/lib/forms/applyServerErrors";
import { useFormSubmitLock } from "@/lib/forms/useFormSubmitLock";
import { useZodForm } from "@/lib/forms/useZodForm";

const updateCredentialsSchema = z.object({
  api_key: z
    .string()
    .trim()
    .min(1, { error: () => i18n.t("updateModelCredentialsModal.apiKeyRequired") }),
});

type UpdateCredentialsValues = z.infer<typeof updateCredentialsSchema>;

const EMPTY_VALUES: UpdateCredentialsValues = { api_key: "" };

const UPDATE_CREDENTIALS_SERVER_FIELD_MAP: Record<string, keyof UpdateCredentialsValues> = {
  api_key: "api_key",
  "litellm_params.api_key": "api_key",
};

interface UpdateModelCredentialsModalProps {
  open: boolean;
  onCancel: () => void;
  accessToken: string;
  modelId: string;
  onUpdated: () => void;
}

export default function UpdateModelCredentialsModal({
  open,
  onCancel,
  accessToken,
  modelId,
  onUpdated,
}: UpdateModelCredentialsModalProps) {
  const { t } = useTranslation();
  const form = useZodForm(updateCredentialsSchema, {
    defaultValues: EMPTY_VALUES,
    mode: "onTouched",
  });
  const patchModel = usePatchModel(accessToken);

  const resetForm = () => {
    form.reset(EMPTY_VALUES);
  };

  const { isSubmitting, onSubmit } = useFormSubmitLock(form, async (values: UpdateCredentialsValues) => {
    form.clearErrors("root.serverError");
    try {
      await patchModel.mutateAsync({
        modelId,
        body: { litellm_params: { api_key: values.api_key }, model_info: { id: modelId } },
      });
      toast.success(t("updateModelCredentialsModal.updated"));
      resetForm();
      onUpdated();
      onCancel();
    } catch (error) {
      applyServerErrors(error, form, {
        fieldMap: UPDATE_CREDENTIALS_SERVER_FIELD_MAP,
        fallbackMessage: t("updateModelCredentialsModal.updateFailed"),
      });
    }
  });

  const handleCancel = () => {
    if (isSubmitting) return;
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
      isSubmitting={isSubmitting}
      title={t("updateModelCredentialsModal.title")}
      description={t("updateModelCredentialsModal.description")}
      contentClassName="max-h-[calc(100dvh-2rem)] overflow-y-auto sm:max-w-[520px]"
    >
      <Alert variant="warning" className="mb-4">
        <TriangleAlert />
        <AlertTitle>{t("updateModelCredentialsModal.apiKeyOnlyWarning")}</AlertTitle>
      </Alert>
      <form onSubmit={onSubmit} noValidate>
        <FieldGroup>
          <FormField control={form.control} name="api_key" label={t("updateModelCredentialsModal.newApiKey")} required>
            {({ ref, ...field }) => (
              <PasswordInput
                {...field}
                ref={ref}
                placeholder={t("updateModelCredentialsModal.newApiKeyPlaceholder")}
                autoComplete="new-password"
              />
            )}
          </FormField>
        </FieldGroup>

        <FormErrorAlert message={form.formState.errors.root?.serverError?.message} className="mt-4" />

        <FormFooter
          isSubmitting={isSubmitting}
          cancelLabel={t("updateModelCredentialsModal.cancel")}
          onCancel={handleCancel}
          submitLabel={t("updateModelCredentialsModal.submit")}
        />
      </form>
    </FormDialog>
  );
}
