import { useMemo, useState } from "react";
import type { SortingState } from "@tanstack/react-table";
import { Cable, Plus } from "lucide-react";
import { useTranslation } from "react-i18next";

import { useDeleteService, useServices, type ManagedService } from "@/app/(dashboard)/hooks/services/useServices";
import DeleteResourceModal from "@/components/common_components/DeleteResourceModal";
import { Alert, AlertDescription } from "@/components/shared/Alert";
import { DataTable } from "@/components/shared/DataTable";
import { ErrorState } from "@/components/shared/ErrorState";
import { PageContent } from "@/components/shared/Page";
import { PageHeader, PageHeaderDescription, PageHeaderTitle } from "@/components/shared/PageHeader";
import { Button } from "@/components/ui/button";
import { codeSamples } from "@/i18n/untranslated/codeSamples";
import { ApiError } from "@/lib/http/client";
import { toast } from "@/lib/toast";

import { ServiceEditor } from "./ServiceEditor";
import { getServiceTableColumns } from "./ServiceTableColumns";

const ServicesEmptyState = () => {
  const { t } = useTranslation();
  return (
    <div className="flex flex-col items-center gap-1 py-6">
      <div className="mb-1 flex size-10 items-center justify-center rounded-lg bg-muted">
        <Cable className="size-5 text-muted-foreground" />
      </div>
      <div className="text-sm font-medium text-foreground">{t("services.empty.title")}</div>
      <div className="text-sm text-muted-foreground">{t("services.empty.body")}</div>
    </div>
  );
};

export const ServicesView = () => {
  const { t } = useTranslation();
  const { data, error, isPending, refetch } = useServices();
  const remove = useDeleteService();
  const [sorting, setSorting] = useState<SortingState>([]);
  const [editing, setEditing] = useState<{ readonly service: ManagedService | null } | null>(null);
  const [deleting, setDeleting] = useState<ManagedService | null>(null);
  const columns = useMemo(
    () => getServiceTableColumns({ onOpen: (service) => setEditing({ service }), onDelete: setDeleting, t }),
    [t],
  );
  const refused = error instanceof ApiError && error.status === 403;

  const confirmDelete = () => {
    if (deleting === null) return;
    const { name } = deleting.definition;
    remove.mutate(name, {
      onSuccess: () => toast.success(t("services.toasts.deleted", { name })),
      onSettled: () => setDeleting(null),
    });
  };

  return (
    <PageContent>
      <PageHeader
        aside={
          <Button disabled={data === undefined} onClick={() => setEditing({ service: null })}>
            <Plus />
            {t("services.add")}
          </Button>
        }
      >
        <PageHeaderTitle>
          <Cable />
          {t("services.title")}
        </PageHeaderTitle>
        <PageHeaderDescription>{t("services.intro")}</PageHeaderDescription>
      </PageHeader>

      {refused ? (
        <Alert variant="info">
          <AlertDescription>
            {error.message}. {t("services.turnOn", { setting: codeSamples.services.setting })}
          </AlertDescription>
        </Alert>
      ) : (
        <>
          {error && data && <ErrorState message={error.message} onRetry={() => void refetch()} />}
          <DataTable
            data={data?.services ?? []}
            columns={columns}
            getRowId={({ definition }) => definition.name}
            paginationMode="client"
            sortingMode="client"
            sorting={sorting}
            onSortingChange={setSorting}
            isLoading={isPending}
            loadingMessage={t("services.loading")}
            isError={error !== null && data === undefined}
            errorMessage={error?.message}
            onRetry={() => void refetch()}
            noDataMessage={<ServicesEmptyState />}
            size="compact"
          />
        </>
      )}

      {editing && data && (
        <ServiceEditor service={editing.service} sources={data.sources} onClose={() => setEditing(null)} />
      )}
      <DeleteResourceModal
        isOpen={deleting !== null}
        title={t("services.deleteModal.title")}
        message={t("services.deleteModal.message")}
        resourceInformationTitle={t("services.deleteModal.information")}
        resourceInformation={[{ label: t("services.fields.name"), value: deleting?.definition.name }]}
        onCancel={() => setDeleting(null)}
        onOk={confirmDelete}
        confirmLoading={remove.isPending}
      />
    </PageContent>
  );
};
