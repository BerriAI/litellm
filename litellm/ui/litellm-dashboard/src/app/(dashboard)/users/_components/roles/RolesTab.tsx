import { useId, useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import type { SortingState } from "@tanstack/react-table";
import { Plus, ShieldCheck } from "lucide-react";

import { useDeleteRole, useRoles } from "@/app/(dashboard)/hooks/roles/useRoles";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import DeleteResourceModal from "@/components/common_components/DeleteResourceModal";
import { DataTable } from "@/components/shared/DataTable";
import { ErrorState } from "@/components/shared/ErrorState";
import { Button } from "@/components/ui/button";
import type { CustomRole, Role } from "@/app/(dashboard)/hooks/roles/types";
import { toast } from "@/lib/toast";

import { RoleEditor } from "./RoleEditor";
import { getRoleTableColumns } from "./RoleTableColumns";
import { RoleViewSheet } from "./RoleViewSheet";

const RolesEmptyState = () => {
  const { t } = useTranslation();
  return (
    <div className="flex flex-col items-center gap-1 py-6">
      <div className="mb-1 flex size-10 items-center justify-center rounded-lg bg-muted">
        <ShieldCheck className="size-5 text-muted-foreground" />
      </div>
      <div className="text-sm font-medium text-foreground">{t("users.roles.empty.title")}</div>
      <div className="text-sm text-muted-foreground">{t("users.roles.empty.body")}</div>
    </div>
  );
};

export const RolesTab = () => {
  const { t } = useTranslation();
  const { data, error, isPending, refetch } = useRoles();
  const remove = useDeleteRole();
  const licenseNoteId = useId();
  const licensed = useAuthorized().premiumUser === true;
  const [sorting, setSorting] = useState<SortingState>([]);
  const [viewingId, setViewingId] = useState<string | null>(null);
  const viewing = data?.roles.find(({ role_id }) => role_id === viewingId);
  const [editing, setEditing] = useState<{ readonly role: CustomRole | null } | null>(null);
  const [deleting, setDeleting] = useState<CustomRole | null>(null);
  const columns = useMemo(() => {
    const actions = {
      onView: (role: Role) => setViewingId(role.role_id),
      onEdit: (role: CustomRole) => setEditing({ role }),
      onDelete: setDeleting,
      t,
    };
    return getRoleTableColumns(actions);
  }, [t]);

  const confirmDelete = () => {
    if (deleting === null) return;
    remove.mutate(deleting.role_id, {
      onSuccess: () => toast.success(t("users.roles.toasts.deleted", { name: deleting.name })),
      onSettled: () => setDeleting(null),
    });
  };

  return (
    <div className="mt-4">
      <div className="mb-4 flex items-center justify-between gap-3">
        <div>
          <h3 className="text-lg font-medium text-foreground">{t("users.roles.title")}</h3>
          <p className="text-sm text-muted-foreground">{t("users.roles.intro")}</p>
        </div>
        <div className="flex flex-col items-end gap-1">
          <Button
            disabled={!licensed || data === undefined}
            aria-describedby={licensed ? undefined : licenseNoteId}
            onClick={() => setEditing({ role: null })}
          >
            <Plus />
            {t("users.roles.create")}
          </Button>
          {!licensed && (
            <p id={licenseNoteId} className="text-xs text-muted-foreground">
              {t("users.roles.licenseNeeded")}
            </p>
          )}
        </div>
      </div>

      {error && data && <ErrorState message={error.message} onRetry={() => void refetch()} />}
      <DataTable
        data={data?.roles ?? []}
        columns={columns}
        getRowId={(role) => role.role_id}
        paginationMode="client"
        sortingMode="client"
        sorting={sorting}
        onSortingChange={setSorting}
        isLoading={isPending}
        loadingMessage={t("users.roles.loading")}
        isError={error !== null && data === undefined}
        errorMessage={error?.message}
        onRetry={() => void refetch()}
        noDataMessage={<RolesEmptyState />}
        size="compact"
      />

      {viewing && <RoleViewSheet role={viewing} options={data?.permissions ?? []} onClose={() => setViewingId(null)} />}
      {editing && <RoleEditor role={editing.role} options={data?.permissions ?? []} onClose={() => setEditing(null)} />}
      <DeleteResourceModal
        isOpen={deleting !== null}
        title={t("users.roles.deleteModal.title")}
        message={t("users.roles.deleteModal.message")}
        resourceInformationTitle={t("users.roles.deleteModal.information")}
        resourceInformation={[
          { label: t("users.roles.editor.name"), value: deleting?.name },
          ...(deleting?.description
            ? [{ label: t("users.roles.editor.description"), value: deleting.description }]
            : []),
        ]}
        onCancel={() => setDeleting(null)}
        onOk={confirmDelete}
        confirmLoading={remove.isPending}
      />
    </div>
  );
};
