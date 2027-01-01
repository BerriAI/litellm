"use client";

import type { CyberArkConfig } from "@/app/(dashboard)/hooks/configOverrides/cyberArkApi";
import { useCyberArkConfig } from "@/app/(dashboard)/hooks/configOverrides/useCyberArkConfig";
import { useUpdateCyberArkConfig } from "@/app/(dashboard)/hooks/configOverrides/useUpdateCyberArkConfig";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { toast } from "@/lib/toast";
import type { ParseKeys } from "i18next";
import React from "react";
import { useTranslation } from "react-i18next";
import { z } from "zod";
import { FieldGroup } from "@/components/ui/field";
import { FormDialog } from "@/components/shared/form/FormDialog";
import { FormErrorAlert } from "@/components/shared/form/FormErrorAlert";
import { FormField } from "@/components/shared/form/FormField";
import { FormFooter } from "@/components/shared/form/FormFooter";
import { PasswordInput } from "@/components/shared/PasswordInput";
import { Input } from "@/components/ui/input";
import { Separator } from "@/components/ui/separator";
import { applyServerErrors } from "@/lib/forms/applyServerErrors";
import { useFormSubmitLock } from "@/lib/forms/useFormSubmitLock";
import { useZodForm } from "@/lib/forms/useZodForm";
import i18n from "@/i18n/i18n";
import { SENSITIVE_FIELDS, FIELD_LABELS } from "./constants";

interface CyberArkFieldGroup {
  title: ParseKeys;
  subtitle?: ParseKeys;
  fields: (keyof CyberArkConfig)[];
}

const FIELD_GROUPS: CyberArkFieldGroup[] = [
  {
    title: "adminPanel.cyberArk.editModal.groups.connection.title",
    fields: ["cyberark_api_base", "cyberark_account", "cyberark_username"],
  },
  {
    title: "adminPanel.cyberArk.editModal.groups.apiKey.title",
    subtitle: "adminPanel.cyberArk.editModal.groups.apiKey.subtitle",
    fields: ["cyberark_api_key"],
  },
  {
    title: "adminPanel.cyberArk.editModal.groups.certificate.title",
    subtitle: "adminPanel.cyberArk.editModal.groups.certificate.subtitle",
    fields: ["client_cert", "client_key"],
  },
  {
    title: "adminPanel.cyberArk.editModal.groups.advanced.title",
    subtitle: "adminPanel.cyberArk.editModal.groups.advanced.subtitle",
    fields: ["ssl_verify", "refresh_interval"],
  },
];

const cyberArkFields = {
  cyberark_api_base: z
    .string()
    .min(1, { error: () => i18n.t("adminPanel.cyberArk.editModal.errors.apiBaseRequired") })
    .regex(/^https?:\/\/.+/, { error: () => i18n.t("adminPanel.cyberArk.editModal.errors.invalidUrl") }),
  cyberark_account: z.string(),
  cyberark_username: z.string(),
  cyberark_api_key: z.string(),
  client_cert: z.string(),
  client_key: z.string(),
  ssl_verify: z.string(),
  refresh_interval: z.string(),
};

const cyberArkSchema = z.object(cyberArkFields);

type CyberArkFormValues = z.infer<typeof cyberArkSchema>;

const isCyberArkField = (name: string): name is keyof CyberArkFormValues => Object.hasOwn(cyberArkSchema.shape, name);

const toFormValue = (values: CyberArkConfig | undefined, name: keyof CyberArkFormValues) =>
  SENSITIVE_FIELDS.has(name) ? "" : values?.[name] ?? "";

const toFormValues = (values: CyberArkConfig | undefined): CyberArkFormValues => ({
  cyberark_api_base: toFormValue(values, "cyberark_api_base"),
  cyberark_account: toFormValue(values, "cyberark_account"),
  cyberark_username: toFormValue(values, "cyberark_username"),
  cyberark_api_key: toFormValue(values, "cyberark_api_key"),
  client_cert: toFormValue(values, "client_cert"),
  client_key: toFormValue(values, "client_key"),
  ssl_verify: toFormValue(values, "ssl_verify"),
  refresh_interval: toFormValue(values, "refresh_interval"),
});

interface EditCyberArkModalProps {
  isVisible: boolean;
  onCancel: () => void;
  onSuccess: () => void;
}

const EditCyberArkModal: React.FC<EditCyberArkModalProps> = ({ isVisible, onCancel, onSuccess }) => {
  const { t } = useTranslation();
  const { accessToken } = useAuthorized();
  const { data } = useCyberArkConfig();
  const { mutateAsync } = useUpdateCyberArkConfig(accessToken);

  const properties = data?.field_schema?.properties ?? {};
  const isVisibleField = (name: string): name is keyof CyberArkFormValues =>
    isCyberArkField(name) && properties[name] !== undefined;
  const rawValues = data?.values;
  const seededValues = toFormValues(rawValues);
  const form = useZodForm(cyberArkSchema, { values: seededValues, mode: "onTouched" });

  const resetForm = () => form.reset(seededValues);

  const { isSubmitting, onSubmit } = useFormSubmitLock(form, async (formValues) => {
    form.clearErrors("root.serverError");
    const config: CyberArkConfig = Object.fromEntries(
      Object.entries(formValues)
        .filter(([name]) => isVisibleField(name))
        .filter(([name, value]) => value !== "" || !SENSITIVE_FIELDS.has(name)),
    );

    try {
      await mutateAsync(config);
      toast.success(t("adminPanel.cyberArk.toasts.updated"));
      form.reset({ ...formValues, cyberark_api_key: "", client_key: "" });
      onSuccess();
    } catch (error) {
      applyServerErrors(error, form, {
        fieldMap: (path) => (isVisibleField(path) ? path : undefined),
      });
    }
  });

  const handleCancel = () => {
    resetForm();
    onCancel();
  };

  const renderField = (fieldName: keyof CyberArkConfig) => {
    const fieldSchema = properties[fieldName];
    if (!fieldSchema) return null;

    const isSensitive = SENSITIVE_FIELDS.has(fieldName);
    const existingValue = rawValues?.[fieldName];
    const hasExistingValue = isSensitive && Boolean(existingValue);
    const placeholder = hasExistingValue
      ? t("adminPanel.cyberArk.editModal.keepExistingPlaceholder", { value: existingValue })
      : fieldSchema.description;

    return (
      <FormField
        key={fieldName}
        control={form.control}
        name={fieldName}
        label={t(FIELD_LABELS[fieldName])}
        required={fieldName === "cyberark_api_base"}
      >
        {(field) =>
          isSensitive ? (
            <PasswordInput placeholder={placeholder} {...field} />
          ) : (
            <Input placeholder={fieldSchema.description} {...field} />
          )
        }
      </FormField>
    );
  };

  return (
    <FormDialog
      open={isVisible}
      onOpenChange={(open) => {
        if (!open) onCancel();
      }}
      onReset={resetForm}
      keepFocusOnButtonPress
      isSubmitting={isSubmitting}
      title={t("adminPanel.cyberArk.editModal.title")}
      contentClassName="max-h-[calc(100dvh-2rem)] overflow-y-auto sm:max-w-[700px]"
    >
      <form onSubmit={onSubmit} noValidate>
        {FIELD_GROUPS.map((group, index) => (
          <div key={group.title}>
            {index > 0 && <Separator className="my-6" />}
            <h5 className="mb-1 text-base font-semibold text-foreground">{t(group.title)}</h5>
            {group.subtitle && <p className="mb-4 text-sm text-muted-foreground">{t(group.subtitle)}</p>}
            <FieldGroup>{group.fields.map(renderField)}</FieldGroup>
          </div>
        ))}

        <FormErrorAlert message={form.formState.errors.root?.serverError?.message} className="sticky bottom-0 mt-4" />

        <FormFooter
          isSubmitting={isSubmitting}
          cancelLabel={t("adminPanel.cyberArk.editModal.cancel")}
          onCancel={handleCancel}
          submitLabel={t("adminPanel.cyberArk.editModal.save")}
          submittingLabel={t("adminPanel.cyberArk.editModal.saving")}
        />
      </form>
    </FormDialog>
  );
};

export default EditCyberArkModal;
