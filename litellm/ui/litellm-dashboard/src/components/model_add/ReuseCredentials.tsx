import React, { useMemo } from "react";
import { useTranslation } from "react-i18next";
import { z } from "zod";
import i18n from "@/i18n/i18n";
import { Field, FieldGroup, FieldLabel } from "@/components/ui/field";
import { FormDialog } from "@/components/shared/form/FormDialog";
import { FormErrorAlert } from "@/components/shared/form/FormErrorAlert";
import { FormField } from "@/components/shared/form/FormField";
import { FormFooter } from "@/components/shared/form/FormFooter";
import { Input } from "@/components/ui/input";
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from "@/components/ui/tooltip";
import { applyServerErrors } from "@/lib/forms/applyServerErrors";
import { useFormSubmitLock } from "@/lib/forms/useFormSubmitLock";
import { useZodForm } from "@/lib/forms/useZodForm";
import type { components } from "@/lib/http/schema";

export type CredentialItem = components["schemas"]["CredentialItem"];
export type ReuseCredentialsSubmitValues = CredentialItem["credential_values"] & {
  credential_name: CredentialItem["credential_name"];
};

interface ReuseCredentialsModalProps {
  isVisible: boolean;
  onCancel: () => void;
  onAddCredential: (values: ReuseCredentialsSubmitValues) => void | Promise<void>;
  existingCredential: CredentialItem | null;
  setIsCredentialModalOpen: (isVisible: boolean) => void;
}

const reuseCredentialsSchema = z.object({
  credential_name: z
    .string()
    .trim()
    .min(1, { error: () => i18n.t("modelAdd.reuseCredentials.credentialNameRequired") }),
});

type ReuseCredentialsFormValues = z.infer<typeof reuseCredentialsSchema>;

const REUSE_CREDENTIALS_SERVER_FIELD_MAP: Record<string, keyof ReuseCredentialsFormValues> = {
  credential_name: "credential_name",
};

const storedValuesOf = (existingCredential: CredentialItem | null): CredentialItem["credential_values"] => {
  const values = existingCredential?.credential_values;
  return typeof values === "object" && values !== null ? values : {};
};

const ReuseCredentialsModal: React.FC<ReuseCredentialsModalProps> = ({
  isVisible,
  onCancel,
  onAddCredential,
  existingCredential,
  setIsCredentialModalOpen,
}) => {
  const { t } = useTranslation();
  const fieldIdPrefix = React.useId();
  const storedValues = storedValuesOf(existingCredential);
  const initialValues = useMemo<ReuseCredentialsFormValues>(
    () => ({ credential_name: existingCredential?.credential_name ?? "" }),
    [existingCredential?.credential_name],
  );
  const formOptions = {
    defaultValues: initialValues,
    values: initialValues,
    resetOptions: {
      keepDirtyValues: true,
      keepErrors: true,
    },
    mode: "onTouched" as const,
  };
  const form = useZodForm(reuseCredentialsSchema, formOptions);

  const resetForm = () => {
    form.reset(initialValues, { keepDirtyValues: false, keepErrors: false });
  };

  const { isSubmitting, onSubmit } = useFormSubmitLock(form, async (values: ReuseCredentialsFormValues) => {
    form.clearErrors("root.serverError");
    try {
      await onAddCredential({ ...storedValues, ...values });
      resetForm();
      setIsCredentialModalOpen(false);
    } catch (error) {
      applyServerErrors(error, form, {
        fieldMap: REUSE_CREDENTIALS_SERVER_FIELD_MAP,
        fallbackMessage: t("modelAdd.reuseCredentials.saveFailed"),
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
      open={isVisible}
      onOpenChange={(open) => {
        if (!open) onCancel();
      }}
      onReset={resetForm}
      isSubmitting={isSubmitting}
      title={t("modelAdd.reuseCredentials.title")}
      contentClassName="max-h-[calc(100dvh-2rem)] overflow-y-auto sm:max-w-[600px]"
    >
      <TooltipProvider>
        <form onSubmit={onSubmit} noValidate>
          <FieldGroup>
            <FormField
              control={form.control}
              name="credential_name"
              label={t("modelAdd.reuseCredentials.credentialName")}
              required
            >
              {({ ref, ...field }) => (
                <Input {...field} ref={ref} placeholder={t("modelAdd.reuseCredentials.credentialNamePlaceholder")} />
              )}
            </FormField>

            {Object.entries(storedValues).map(([key, value]) => (
              <Field key={key}>
                <FieldLabel htmlFor={`${fieldIdPrefix}-${key}`}>{key}</FieldLabel>
                <Input
                  id={`${fieldIdPrefix}-${key}`}
                  value={String(value)}
                  placeholder={t("modelAdd.reuseCredentials.enterValue", { key })}
                  disabled
                  readOnly
                />
              </Field>
            ))}
          </FieldGroup>

          <FormErrorAlert message={form.formState.errors.root?.serverError?.message} className="mt-4" />

          <div className="mt-6 flex items-center justify-between gap-2">
            <Tooltip>
              <TooltipTrigger
                render={
                  <a
                    href="https://github.com/BerriAI/litellm/issues"
                    className="text-sm text-primary underline-offset-4 hover:underline"
                  >
                    {t("modelAdd.reuseCredentials.needHelp")}
                  </a>
                }
              />
              <TooltipContent>{t("modelAdd.reuseCredentials.helpTooltip")}</TooltipContent>
            </Tooltip>

            <FormFooter
              className="mt-0"
              isSubmitting={isSubmitting}
              cancelLabel={t("modelAdd.reuseCredentials.cancel")}
              onCancel={handleCancel}
              submitLabel={t("modelAdd.reuseCredentials.submit")}
            />
          </div>
        </form>
      </TooltipProvider>
    </FormDialog>
  );
};

export default ReuseCredentialsModal;
