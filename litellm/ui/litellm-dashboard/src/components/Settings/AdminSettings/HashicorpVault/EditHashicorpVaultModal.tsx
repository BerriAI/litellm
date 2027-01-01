"use client";

import type { HashicorpVaultConfig } from "@/app/(dashboard)/hooks/configOverrides/hashicorpVaultApi";
import { useHashicorpVaultConfig } from "@/app/(dashboard)/hooks/configOverrides/useHashicorpVaultConfig";
import { useUpdateHashicorpVaultConfig } from "@/app/(dashboard)/hooks/configOverrides/useUpdateHashicorpVaultConfig";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { toast } from "@/lib/toast";
import type { ParseKeys, TFunction } from "i18next";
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

interface VaultFieldGroup {
  title: (t: TFunction) => string;
  subtitle?: ParseKeys;
  fields: (keyof HashicorpVaultConfig)[];
}

const FIELD_GROUPS: VaultFieldGroup[] = [
  {
    title: (t) => t("adminPanel.hashicorpVault.editModal.groups.connection.title"),
    fields: [
      "vault_addr",
      "vault_namespace",
      "vault_login_namespace",
      "vault_secret_namespace",
      "vault_mount_name",
      "vault_path_prefix",
    ],
  },
  {
    title: (t) => t("adminPanel.hashicorpVault.editModal.groups.token.title"),
    subtitle: "adminPanel.hashicorpVault.editModal.groups.token.subtitle",
    fields: ["vault_token"],
  },
  {
    title: (t) => t("adminPanel.hashicorpVault.editModal.groups.appRole.title"),
    subtitle: "adminPanel.hashicorpVault.editModal.groups.appRole.subtitle",
    fields: ["approle_role_id", "approle_secret_id", "approle_mount_path"],
  },
  {
    title: () => "TLS",
    subtitle: "adminPanel.hashicorpVault.editModal.groups.tls.subtitle",
    fields: ["client_cert", "client_key", "vault_cert_role"],
  },
];

const vaultFields = {
  vault_addr: z
    .string()
    .min(1, { error: () => i18n.t("adminPanel.hashicorpVault.editModal.errors.vaultAddrRequired") })
    .regex(/^https?:\/\/.+/, { error: () => i18n.t("adminPanel.hashicorpVault.editModal.errors.invalidUrl") }),
  vault_namespace: z.string(),
  vault_login_namespace: z.string(),
  vault_secret_namespace: z.string(),
  vault_mount_name: z.string(),
  vault_path_prefix: z.string(),
  vault_token: z.string(),
  approle_role_id: z.string(),
  approle_secret_id: z.string(),
  approle_mount_path: z.string(),
  client_cert: z.string(),
  client_key: z.string(),
  vault_cert_role: z.string(),
};

const vaultSchema = z.object(vaultFields);

type VaultFormValues = z.infer<typeof vaultSchema>;

const isVaultField = (name: string): name is keyof VaultFormValues => Object.hasOwn(vaultSchema.shape, name);

const toFormValue = (values: HashicorpVaultConfig | undefined, name: keyof VaultFormValues) =>
  SENSITIVE_FIELDS.has(name) ? "" : values?.[name] ?? "";

const toFormValues = (values: HashicorpVaultConfig | undefined): VaultFormValues => ({
  vault_addr: toFormValue(values, "vault_addr"),
  vault_namespace: toFormValue(values, "vault_namespace"),
  vault_login_namespace: toFormValue(values, "vault_login_namespace"),
  vault_secret_namespace: toFormValue(values, "vault_secret_namespace"),
  vault_mount_name: toFormValue(values, "vault_mount_name"),
  vault_path_prefix: toFormValue(values, "vault_path_prefix"),
  vault_token: toFormValue(values, "vault_token"),
  approle_role_id: toFormValue(values, "approle_role_id"),
  approle_secret_id: toFormValue(values, "approle_secret_id"),
  approle_mount_path: toFormValue(values, "approle_mount_path"),
  client_cert: toFormValue(values, "client_cert"),
  client_key: toFormValue(values, "client_key"),
  vault_cert_role: toFormValue(values, "vault_cert_role"),
});

interface EditHashicorpVaultModalProps {
  isVisible: boolean;
  onCancel: () => void;
  onSuccess: () => void;
}

const EditHashicorpVaultModal: React.FC<EditHashicorpVaultModalProps> = ({ isVisible, onCancel, onSuccess }) => {
  const { t } = useTranslation();
  const { accessToken } = useAuthorized();
  const { data } = useHashicorpVaultConfig();
  const { mutateAsync } = useUpdateHashicorpVaultConfig(accessToken);

  const properties = data?.field_schema?.properties ?? {};
  const isVisibleField = (name: string): name is keyof VaultFormValues =>
    isVaultField(name) && properties[name] !== undefined;
  const rawValues = data?.values;
  const seededValues = toFormValues(rawValues);
  const form = useZodForm(vaultSchema, { values: seededValues, mode: "onTouched" });

  const resetForm = () => form.reset(seededValues);

  const { isSubmitting, onSubmit } = useFormSubmitLock(form, async (formValues) => {
    form.clearErrors("root.serverError");
    const config: HashicorpVaultConfig = Object.fromEntries(
      Object.entries(formValues)
        .filter(([name]) => isVisibleField(name))
        .filter(([name, value]) => value !== "" || !SENSITIVE_FIELDS.has(name)),
    );

    try {
      await mutateAsync(config);
      toast.success(t("adminPanel.hashicorpVault.toasts.updated"));
      const savedValues = { ...formValues, vault_token: "", approle_secret_id: "", client_key: "" };
      form.reset(savedValues);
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

  const renderField = (fieldName: keyof HashicorpVaultConfig) => {
    const fieldSchema = properties[fieldName];
    if (!fieldSchema) return null;

    const isSensitive = SENSITIVE_FIELDS.has(fieldName);
    const existingValue = rawValues?.[fieldName];
    const hasExistingValue = isSensitive && Boolean(existingValue);
    const placeholder = hasExistingValue
      ? t("adminPanel.hashicorpVault.editModal.keepExistingPlaceholder", { value: existingValue })
      : fieldSchema.description;

    return (
      <FormField
        key={fieldName}
        control={form.control}
        name={fieldName}
        label={t(FIELD_LABELS[fieldName])}
        required={fieldName === "vault_addr"}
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
      title={t("adminPanel.hashicorpVault.editModal.title")}
      contentClassName="max-h-[calc(100dvh-2rem)] overflow-y-auto sm:max-w-[700px]"
    >
      <form onSubmit={onSubmit} noValidate>
        {FIELD_GROUPS.map((group, index) => (
          <div key={group.fields[0]}>
            {index > 0 && <Separator className="my-6" />}
            <h5 className="mb-1 text-base font-semibold text-foreground">{group.title(t)}</h5>
            {group.subtitle && <p className="mb-4 text-sm text-muted-foreground">{t(group.subtitle)}</p>}
            <FieldGroup>{group.fields.map(renderField)}</FieldGroup>
          </div>
        ))}

        <FormErrorAlert message={form.formState.errors.root?.serverError?.message} className="sticky bottom-0 mt-4" />

        <FormFooter
          isSubmitting={isSubmitting}
          cancelLabel={t("adminPanel.hashicorpVault.editModal.cancel")}
          onCancel={handleCancel}
          submitLabel={t("adminPanel.hashicorpVault.editModal.save")}
          submittingLabel={t("adminPanel.hashicorpVault.editModal.saving")}
        />
      </form>
    </FormDialog>
  );
};

export default EditHashicorpVaultModal;
