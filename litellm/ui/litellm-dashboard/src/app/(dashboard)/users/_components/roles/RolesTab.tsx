import { useState } from "react";
import { useTranslation } from "react-i18next";
import { Pencil, Plus, Trash2 } from "lucide-react";

import { useDeleteRole, useRoles, type Role } from "@/app/(dashboard)/hooks/roles/useRoles";
import DeleteResourceModal from "@/components/common_components/DeleteResourceModal";
import { ErrorState } from "@/components/shared/ErrorState";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { toast } from "@/lib/toast";

import { RoleEditor } from "./RoleEditor";

interface RoleRowProps {
  readonly role: Role;
  readonly trusted: ReadonlySet<string>;
  readonly onEdit: () => void;
  readonly onDelete: () => void;
}

const RoleRow = ({ role, trusted, onEdit, onDelete }: RoleRowProps) => {
  const { t } = useTranslation();
  return (
    <TableRow>
      <TableCell className="align-top whitespace-normal">
        <div className="flex flex-wrap items-center gap-2 font-medium">
          {role.name}
          {role.built_in && <Badge variant="secondary">{t("users.roles.builtIn")}</Badge>}
        </div>
        <p className="text-sm text-muted-foreground">{role.description}</p>
      </TableCell>
      <TableCell className="align-top whitespace-normal">
        <div className="flex flex-wrap gap-1.5">
          {[...role.permissions, ...role.unknown_permissions].map((name) => (
            <Badge key={name} variant="outline" className="font-mono">
              {name}
              {trusted.has(name) && <span className="font-sans text-warning">{t("users.roles.trusted")}</span>}
            </Badge>
          ))}
        </div>
      </TableCell>
      <TableCell className="text-right align-top">
        {!role.built_in && (
          <>
            <Button
              variant="ghost"
              size="icon-sm"
              aria-label={t("users.roles.edit", { name: role.name })}
              onClick={onEdit}
            >
              <Pencil />
            </Button>
            <Button
              variant="ghost"
              size="icon-sm"
              aria-label={t("users.roles.delete", { name: role.name })}
              onClick={onDelete}
            >
              <Trash2 />
            </Button>
          </>
        )}
      </TableCell>
    </TableRow>
  );
};

export const RolesTab = () => {
  const { t } = useTranslation();
  const { data, error, refetch } = useRoles();
  const remove = useDeleteRole();
  const [editing, setEditing] = useState<{ readonly role: Role | null } | null>(null);
  const [deleting, setDeleting] = useState<Role | null>(null);

  if (error && data === undefined) return <ErrorState message={error.message} onRetry={() => void refetch()} />;
  if (data === undefined)
    return <Skeleton className="h-64 w-full" role="status" aria-label={t("users.roles.loading")} />;

  const trusted = new Set(data.permissions.filter((permission) => permission.trusted).map(({ name }) => name));
  const confirmDelete = () => {
    if (deleting === null) return;
    remove.mutate(deleting.role_id, {
      onSuccess: () => toast.success(t("users.roles.toasts.deleted", { name: deleting.name })),
      onSettled: () => setDeleting(null),
    });
  };

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <p className="max-w-prose text-sm text-muted-foreground">
          {t("users.roles.intro")} {t("users.roles.trustedHint")}
        </p>
        <Button onClick={() => setEditing({ role: null })}>
          <Plus />
          {t("users.roles.create")}
        </Button>
      </div>
      <Table>
        <TableHeader>
          <TableRow>
            <TableHead className="w-1/3">{t("users.roles.columns.role")}</TableHead>
            <TableHead>{t("users.roles.columns.permissions")}</TableHead>
            <TableHead className="w-24 text-right">{t("users.roles.columns.actions")}</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {data.roles.map((role) => (
            <RoleRow
              key={role.role_id}
              role={role}
              trusted={trusted}
              onEdit={() => setEditing({ role })}
              onDelete={() => setDeleting(role)}
            />
          ))}
        </TableBody>
      </Table>
      {editing && <RoleEditor role={editing.role} options={data.permissions} onClose={() => setEditing(null)} />}
      <DeleteResourceModal
        isOpen={deleting !== null}
        title={t("users.roles.deleteModal.title")}
        message={t("users.roles.deleteModal.message", { name: deleting?.name ?? "" })}
        onCancel={() => setDeleting(null)}
        onOk={confirmDelete}
        confirmLoading={remove.isPending}
      />
    </div>
  );
};
