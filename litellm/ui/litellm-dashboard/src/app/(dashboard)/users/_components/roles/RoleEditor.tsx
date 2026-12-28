import { useId, useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import { z } from "zod";

import { isProblem, useRoles, useSaveRole } from "@/app/(dashboard)/hooks/roles/useRoles";
import { Alert, AlertDescription } from "@/components/shared/Alert";
import { FormField } from "@/components/shared/form/FormField";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Field, FieldGroup, FieldLabel } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { useZodForm } from "@/lib/forms/useZodForm";
import type { PermissionOption, Role, RoleTemplate } from "@/lib/http/rolesPaths";
import { toast } from "@/lib/toast";

import { PermissionPicker } from "./PermissionPicker";

const MAX_NAME_LENGTH = 100;
const MAX_DESCRIPTION_LENGTH = 500;

const BLANK = "blank";

const toFormValues = (role: Role | RoleTemplate | undefined | null) => ({
  name: role?.name ?? "",
  description: role?.description ?? "",
  permissions: [...(role?.permissions ?? [])],
});

interface RoleEditorProps {
  readonly role: Role | null;
  readonly options: readonly PermissionOption[];
  readonly onClose: () => void;
}

export const RoleEditor = ({ role, options, onClose }: RoleEditorProps) => {
  const { t } = useTranslation();
  const [loaded, setLoaded] = useState(role);
  const [startFrom, setStartFrom] = useState(BLANK);
  const startFromId = useId();
  const { data, refetch } = useRoles();
  const templates = data?.templates ?? [];
  const startFromItems = [
    { value: BLANK, label: t("users.roles.editor.blank") },
    ...templates.map(({ name }) => ({ value: name, label: name })),
  ];
  const reload = useMutation({ mutationFn: () => refetch() });
  const save = useSaveRole();
  const busy = save.isPending || reload.isPending;
  const stale = isProblem(save.error, "role-changed");
  const unknown = loaded?.unknown_permissions ?? [];
  const schema = z.object({
    name: z.string().trim().min(1, t("users.roles.editor.nameRequired")),
    description: z.string(),
    permissions: z.array(z.string()).min(unknown.length > 0 ? 0 : 1, t("users.roles.editor.permissionsRequired")),
  });
  const form = useZodForm(schema, { defaultValues: toFormValues(role) });

  const applyReload = ({ data, error }: Awaited<ReturnType<typeof refetch>>) => {
    if (error) {
      toast.fromError(error);
      return;
    }
    const current = data?.roles.find(({ role_id }) => role_id === loaded?.role_id);
    if (current === undefined) {
      toast.error(t("users.roles.gone"));
      onClose();
      return;
    }
    setLoaded(current);
    form.reset(toFormValues(current));
    save.reset();
  };

  const fillFrom = (name: string | null) => {
    if (name === startFrom) return;
    setStartFrom(name ?? BLANK);
    form.reset(toFormValues(templates.find((template) => template.name === name)));
    save.reset();
  };

  const submit = form.handleSubmit((values) => {
    if (reload.isPending) return;
    const fields = { ...values, permissions: [...values.permissions, ...unknown] };
    const editing = loaded === null ? undefined : { roleId: loaded.role_id, version: loaded.version };
    save.mutate(
      { fields, editing },
      {
        onSuccess: () => {
          toast.success(t("users.roles.toasts.saved", { name: values.name }));
          onClose();
        },
      },
    );
  });

  return (
    <Dialog open onOpenChange={(open) => !open && !save.isPending && onClose()}>
      <DialogContent
        showCloseButton={!save.isPending}
        className="max-h-[calc(100dvh-2rem)] overflow-y-auto sm:max-w-2xl"
      >
        <DialogHeader>
          <DialogTitle>
            {t(loaded === null ? "users.roles.editor.createTitle" : "users.roles.editor.editTitle")}
          </DialogTitle>
        </DialogHeader>
        <form onSubmit={(event) => void submit(event)} className="space-y-4">
          {save.error && (
            <Alert variant="error">
              <AlertDescription>
                {stale ? t("users.roles.editor.changed") : save.error.message}
                {stale && (
                  <div className="mt-2">
                    <Button
                      type="button"
                      size="sm"
                      variant="outline"
                      disabled={busy}
                      onClick={() => reload.mutate(undefined, { onSuccess: applyReload })}
                    >
                      {t("users.roles.editor.reload")}
                    </Button>
                  </div>
                )}
              </AlertDescription>
            </Alert>
          )}
          <FieldGroup>
            {loaded === null && (
              <Field>
                <FieldLabel htmlFor={startFromId}>{t("users.roles.editor.startFrom")}</FieldLabel>
                <Select items={startFromItems} value={startFrom} onValueChange={fillFrom} disabled={busy}>
                  <SelectTrigger id={startFromId} className="w-full">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {startFromItems.map(({ value, label }) => (
                      <SelectItem key={value} value={value}>
                        {label}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </Field>
            )}
            <FormField control={form.control} name="name" label={t("users.roles.editor.name")}>
              {(control) => <Input {...control} maxLength={MAX_NAME_LENGTH} />}
            </FormField>
            <FormField control={form.control} name="description" label={t("users.roles.editor.description")}>
              {(control) => <Input {...control} maxLength={MAX_DESCRIPTION_LENGTH} />}
            </FormField>
            <FormField control={form.control} name="permissions" label={t("users.roles.editor.permissions")}>
              {({ id, ref, value, onChange, "aria-invalid": invalid, "aria-describedby": describedBy }) => (
                <PermissionPicker
                  id={id}
                  ref={ref}
                  aria-invalid={invalid}
                  aria-describedby={describedBy}
                  options={options}
                  value={value}
                  onChange={onChange}
                />
              )}
            </FormField>
          </FieldGroup>
          <DialogFooter>
            <Button type="button" variant="outline" onClick={onClose} disabled={save.isPending}>
              {t("users.roles.editor.cancel")}
            </Button>
            <Button type="submit" disabled={busy} aria-busy={save.isPending}>
              {t("users.roles.editor.save")}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
};
