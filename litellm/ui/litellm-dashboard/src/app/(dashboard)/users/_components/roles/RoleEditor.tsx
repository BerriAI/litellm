import { useState, type ComponentProps } from "react";
import { useTranslation } from "react-i18next";
import { z } from "zod";

import { useRoles, useSaveRole, type PermissionOption, type Role } from "@/app/(dashboard)/hooks/roles/useRoles";
import { Alert, AlertDescription } from "@/components/shared/Alert";
import { FormField } from "@/components/shared/form/FormField";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Dialog, DialogContent, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { FieldGroup } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { useZodForm } from "@/lib/forms/useZodForm";
import { ApiError } from "@/lib/http/client";
import { toast } from "@/lib/toast";

const MAX_NAME_LENGTH = 100;
const MAX_DESCRIPTION_LENGTH = 500;

const problemSchema = z.object({ type: z.string() });

const isStale = (error: unknown): boolean => {
  if (!(error instanceof ApiError)) return false;
  const problem = problemSchema.safeParse(error.body);
  return problem.success && problem.data.type.endsWith("role-changed");
};

const toFormValues = (role: Role | null) => ({
  name: role?.name ?? "",
  description: role?.description ?? "",
  permissions: [...(role?.permissions ?? [])],
});

interface PermissionPickerProps extends Pick<ComponentProps<"div">, "id" | "aria-invalid" | "aria-describedby"> {
  readonly options: readonly PermissionOption[];
  readonly value: readonly string[];
  readonly onChange: (next: string[]) => void;
}

const PermissionPicker = ({ options, value, onChange, ...group }: PermissionPickerProps) => {
  const { t } = useTranslation();
  const toggle = (name: string, checked: boolean) =>
    onChange(checked ? [...value, name] : value.filter((held) => held !== name));
  return (
    <div
      {...group}
      role="group"
      aria-label={t("users.roles.editor.permissions")}
      className="max-h-80 divide-y divide-border overflow-y-auto rounded-lg border border-border"
    >
      {options.map(({ name, description, trusted }) => (
        <div key={name} className="flex items-start gap-3 px-3 py-2">
          <Checkbox
            id={`${group.id}-${name}`}
            className="mt-0.5"
            aria-describedby={`${group.id}-${name}-about`}
            checked={value.includes(name)}
            onCheckedChange={(checked) => toggle(name, checked)}
          />
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <label htmlFor={`${group.id}-${name}`} className="cursor-pointer font-mono text-xs">
                {name}
              </label>
              {trusted && <Badge variant="outline">{t("users.roles.trusted")}</Badge>}
            </div>
            <p id={`${group.id}-${name}-about`} className="text-sm text-muted-foreground">
              {description}
            </p>
          </div>
        </div>
      ))}
    </div>
  );
};

interface RoleEditorProps {
  readonly role: Role | null;
  readonly options: readonly PermissionOption[];
  readonly onClose: () => void;
}

export const RoleEditor = ({ role, options, onClose }: RoleEditorProps) => {
  const { t } = useTranslation();
  const [loaded, setLoaded] = useState(role);
  const { refetch } = useRoles();
  const save = useSaveRole();
  const unknown = loaded?.unknown_permissions ?? [];
  const schema = z.object({
    name: z.string().trim().min(1, t("users.roles.editor.nameRequired")).max(MAX_NAME_LENGTH),
    description: z.string().max(MAX_DESCRIPTION_LENGTH),
    permissions: z.array(z.string()).min(unknown.length > 0 ? 0 : 1, t("users.roles.editor.permissionsRequired")),
  });
  const form = useZodForm(schema, { defaultValues: toFormValues(role) });

  const reload = async () => {
    const { data, error } = await refetch();
    if (error) {
      toast.fromError(error);
      return;
    }
    const current = data?.roles.find(({ role_id }) => role_id === loaded?.role_id);
    if (current === undefined) {
      toast.error(t("users.roles.editor.deleted"));
      onClose();
      return;
    }
    setLoaded(current);
    form.reset(toFormValues(current));
    save.reset();
  };

  const submit = form.handleSubmit((values) => {
    // Permissions from a newer release are not listed, so they are carried over rather than dropped.
    const fields = { ...values, permissions: [...values.permissions, ...unknown] };
    const editing = loaded === null ? undefined : { roleId: loaded.role_id, version: loaded.version ?? 0 };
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
      <DialogContent className="max-h-[calc(100dvh-2rem)] overflow-y-auto sm:max-w-2xl">
        <DialogHeader>
          <DialogTitle>
            {t(loaded === null ? "users.roles.editor.createTitle" : "users.roles.editor.editTitle")}
          </DialogTitle>
        </DialogHeader>
        <form onSubmit={(event) => void submit(event)} className="space-y-4">
          {save.error && (
            <Alert variant="error">
              <AlertDescription>{save.error.message}</AlertDescription>
              {isStale(save.error) && (
                <Button
                  type="button"
                  size="sm"
                  variant="outline"
                  className="mt-2 justify-self-start"
                  onClick={() => void reload()}
                >
                  {t("users.roles.editor.reload")}
                </Button>
              )}
            </Alert>
          )}
          <FieldGroup>
            <FormField control={form.control} name="name" label={t("users.roles.editor.name")}>
              {(control) => <Input {...control} maxLength={MAX_NAME_LENGTH} />}
            </FormField>
            <FormField control={form.control} name="description" label={t("users.roles.editor.description")}>
              {(control) => <Input {...control} maxLength={MAX_DESCRIPTION_LENGTH} />}
            </FormField>
            <FormField
              control={form.control}
              name="permissions"
              label={t("users.roles.editor.permissions")}
              description={t("users.roles.trustedHint")}
            >
              {({ id, value, onChange, "aria-invalid": invalid, "aria-describedby": describedBy }) => (
                <PermissionPicker
                  id={id}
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
            <Button type="button" variant="outline" disabled={save.isPending} onClick={onClose}>
              {t("users.roles.editor.cancel")}
            </Button>
            <Button type="submit" disabled={save.isPending || isStale(save.error)} aria-busy={save.isPending}>
              {t("users.roles.editor.save")}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
};
