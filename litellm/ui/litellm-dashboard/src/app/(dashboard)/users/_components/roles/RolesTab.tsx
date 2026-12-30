import { useId, useMemo, useState, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import type { SortingState } from "@tanstack/react-table";
import { Plus, ShieldCheck } from "lucide-react";

import { useDeleteRole, useRoles } from "@/app/(dashboard)/hooks/roles/useRoles";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import DeleteResourceModal from "@/components/common_components/DeleteResourceModal";
import { DataTable } from "@/components/shared/DataTable";
import { ErrorState } from "@/components/shared/ErrorState";
import { Button } from "@/components/ui/button";
import { Empty, EmptyContent, EmptyDescription, EmptyHeader, EmptyMedia, EmptyTitle } from "@/components/ui/empty";
import type { Role } from "@/app/(dashboard)/hooks/roles/types";
import { cn } from "@/lib/cva.config";
import { toast } from "@/lib/toast";

import { RoleEditor } from "./RoleEditor";
import { getRoleTableColumns } from "./RoleTableColumns";
import { RoleViewSheet } from "./RoleViewSheet";

const RolesEmptyState = ({ action }: { readonly action: ReactNode }) => {
  const { t } = useTranslation();
  return (
    <Empty className="p-6">
      <EmptyHeader>
        <EmptyMedia variant="icon">
          <ShieldCheck />
        </EmptyMedia>
        <EmptyTitle>{t("users.roles.empty.title")}</EmptyTitle>
        <EmptyDescription>{t("users.roles.empty.body")}</EmptyDescription>
      </EmptyHeader>
      <EmptyContent>{action}</EmptyContent>
    </Empty>
  );
};

interface CreateRoleProps {
  readonly centered: boolean;
  readonly disabled: boolean;
  readonly onCreate: () => void;
}

const CreateRole = ({ centered, disabled, onCreate }: CreateRoleProps) => {
  const { t } = useTranslation();
  const licenseNoteId = useId();
  const licensed = useAuthorized().premiumUser === true;
  return (
    <div className={cn("flex flex-col gap-1", centered ? "items-center" : "items-end")}>
      <Button
        disabled={!licensed || disabled}
        aria-describedby={licensed ? undefined : licenseNoteId}
        onClick={onCreate}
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
  );
};

export const RolesTab = () => {
  const { t } = useTranslation();
  const { data, error, isPending, refetch } = useRoles();
  const remove = useDeleteRole();
  const [sorting, setSorting] = useState<SortingState>([]);
  const [viewingId, setViewingId] = useState<string | null>(null);
  const viewing = data?.roles.find(({ role_id }) => role_id === viewingId);
  const [editing, setEditing] = useState<{ readonly role: Role | null } | null>(null);
  const [deleting, setDeleting] = useState<Role | null>(null);
  const columns = useMemo(() => {
    const actions = {
      onView: (role: Role) => setViewingId(role.role_id),
      onEdit: (role: Role) => setEditing({ role }),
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

  const isEmpty = data?.roles.length === 0;
  const createRole = (
    <CreateRole centered={isEmpty} disabled={data === undefined} onCreate={() => setEditing({ role: null })} />
  );

  return (
    <div className="mt-4">
      <div className="mb-4 flex items-center justify-between gap-3">
        <div>
          <h3 className="text-lg font-medium text-foreground">{t("users.roles.title")}</h3>
          <p className="text-sm text-muted-foreground">{t("users.roles.intro")}</p>
        </div>
        {!isEmpty && createRole}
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
        noDataMessage={<RolesEmptyState action={createRole} />}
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
