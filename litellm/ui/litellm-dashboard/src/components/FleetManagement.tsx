import { useEffect, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import {
  type ControlPlaneApi,
  type ControlPlaneDataplane,
  type ControlPlanePrincipal,
  hasDataplane,
  hasScope,
} from "@/lib/http/controlPlane";
import { ControlPlaneSectionHeader, ErrorNotice, ResultsTable, ScopedButton } from "./ControlPlaneShared";
import { type FleetLifecycle, FleetLifecycleDialog } from "./FleetLifecycleDialog";
import { FleetResourceEditor } from "./FleetResourceEditor";
import type { FleetDraft } from "./fleetConfiguration";

type Resource = { id: string; name: string };
type StatusRows =
  | Awaited<ReturnType<ControlPlaneApi["modelStatus"]>>["dataplanes"]
  | Awaited<ReturnType<ControlPlaneApi["keyStatus"]>>["dataplanes"];
type Editor = { mode: "adopt" | "define" } | { mode: "edit"; id: string };
type Props = {
  kind: "model" | "key";
  api: ControlPlaneApi;
  principal: ControlPlanePrincipal;
  planes: readonly ControlPlaneDataplane[];
};

function useInventoryRefreshOnRemoval(targets: readonly { state: string }[] | undefined) {
  const queryClient = useQueryClient();
  const removed = targets?.filter((target) => target.state === "deleted").length ?? 0;
  useEffect(() => {
    if (removed) void queryClient.invalidateQueries({ queryKey: ["fleet"] });
  }, [removed, queryClient]);
}

function useFleetResources({ kind, api, principal, planes }: Props) {
  const { t } = useTranslation("translation", { keyPrefix: "controlPlane" });
  const queryClient = useQueryClient();
  const [editor, setEditor] = useState<Editor>();
  const [selected, setSelected] = useState<Resource>();
  const [lifecycle, setLifecycle] = useState<FleetLifecycle>();
  const queryKey = ["control-plane", "fleet-managed", kind] as const;
  const isModel = kind === "model";
  const reason = hasScope(principal, "fleet:write") ? undefined : t("requiresScope", { scope: "fleet:write" });
  const targetReason =
    reason ?? (hasScope(principal, "dataplanes:read") ? undefined : t("requiresScope", { scope: "dataplanes:read" }));
  const dataplanes = planes.filter((plane) => hasDataplane(principal, plane.id)).map((plane) => plane.id);
  const resources = useQuery({
    queryKey: [...queryKey, "list"],
    queryFn: async () =>
      isModel
        ? (await api.managedModels()).map((item) => ({ ...item, id: item.fleet_model_id, name: item.model_name }))
        : (await api.managedKeys()).map((item) => ({ ...item, id: item.fleet_key_id, name: item.key_alias })),
  });
  const editId = editor?.mode === "edit" ? editor.id : "";
  const detailOptions = {
    queryKey: [...queryKey, editId, "desired"],
    queryFn: async () =>
      isModel
        ? ({ kind: "model", mode: "edit", detail: await api.modelDesired(editId) } as const)
        : ({ kind: "key", mode: "edit", detail: await api.keyDesired(editId) } as const),
    enabled: Boolean(editId) && !reason,
    refetchOnWindowFocus: false,
    refetchOnReconnect: false,
  };
  const detail = useQuery(detailOptions);
  const statusId = selected?.id ?? "";
  const statusOptions = {
    queryKey: [...queryKey, statusId, "status"],
    queryFn: async () => (isModel ? await api.modelStatus(statusId) : await api.keyStatus(statusId)).dataplanes,
    enabled: Boolean(statusId),
    refetchInterval: 5_000,
  };
  const status = useQuery(statusOptions);
  useInventoryRefreshOnRemoval(status.data);
  let draft: FleetDraft | undefined;
  if (!reason) {
    if (editor?.mode === "adopt") draft = { mode: "adopt", kind };
    if (editor?.mode === "define" && isModel) draft = { mode: "define", kind };
    if (editId && !detail.isFetching && !detail.error) draft = detail.data;
  }

  async function saved(id: string, name: string) {
    setEditor(undefined);
    setSelected({ id, name });
    await queryClient.invalidateQueries({ queryKey });
  }

  function changed({ action, resource }: FleetLifecycle) {
    setLifecycle(undefined);
    if (action === "delete") {
      setSelected(resource);
      queryClient.setQueryData<{ id: string; deleted: boolean }[]>([...queryKey, "list"], (rows) =>
        rows?.map((row) => (row.id === resource.id ? { ...row, deleted: true } : row)),
      );
    } else if (selected?.id === resource.id) setSelected(undefined);
    void queryClient.invalidateQueries({ queryKey });
    void queryClient.invalidateQueries({ queryKey: ["fleet"] });
  }

  return {
    isModel,
    reason,
    targetReason,
    dataplanes,
    resources,
    editId,
    detail,
    selected,
    status,
    draft,
    setEditor,
    setSelected,
    saved,
    lifecycle,
    setLifecycle,
    changed,
  };
}

type RowActionsProps = {
  row: Resource & { deleted: boolean };
  isModel: boolean;
  reason: string | undefined;
  onStatus: () => void;
  onEdit: () => void;
  onLifecycle: (action: FleetLifecycle["action"]) => void;
};

function FleetRowActions({ row, isModel, reason, onStatus, onEdit, onLifecycle }: RowActionsProps) {
  const { t } = useTranslation("translation", { keyPrefix: "controlPlane" });
  const deletedReason = reason ?? (row.deleted ? t("fleetManagement.alreadyDeleted") : undefined);
  return (
    <div className="flex flex-wrap gap-2">
      <Button type="button" size="sm" variant="outline" onClick={onStatus}>
        {t("fleetManagement.viewStatus")}
      </Button>
      <ScopedButton reason={deletedReason} size="sm" variant="outline" onClick={onEdit}>
        {t(isModel ? "fleetManagement.editModel" : "fleetManagement.editKey")}
      </ScopedButton>
      <ScopedButton reason={reason} size="sm" variant="outline" onClick={() => onLifecycle("release")}>
        {t("fleetManagement.release")}
      </ScopedButton>
      <ScopedButton reason={deletedReason} size="sm" variant="destructive" onClick={() => onLifecycle("delete")}>
        {t("delete")}
      </ScopedButton>
    </div>
  );
}

export function FleetManagement(props: Props) {
  const { t } = useTranslation("translation", { keyPrefix: "controlPlane" });
  const {
    isModel,
    reason,
    targetReason,
    dataplanes,
    resources,
    editId,
    detail,
    selected,
    status,
    draft,
    setEditor,
    setSelected,
    saved,
    lifecycle,
    setLifecycle,
    changed,
  } = useFleetResources(props);
  const columns = [
    t(isModel ? "fleetManagement.modelName" : "fleetManagement.keyAlias"),
    t("fleetManagement.targets"),
    ...rateColumnLabels[props.kind],
    t("actions"),
  ];
  return (
    <>
      <ControlPlaneSectionHeader
        section={isModel ? "fleet-models" : "fleet-keys"}
        action={
          <>
            {isModel && (
              <ScopedButton reason={targetReason} onClick={() => setEditor({ mode: "define" })}>
                {t("fleetManagement.defineModel")}
              </ScopedButton>
            )}
            <ScopedButton
              reason={targetReason}
              variant={isModel ? "outline" : "default"}
              onClick={() => setEditor({ mode: "adopt" })}
            >
              {t(isModel ? "fleetManagement.adoptModel" : "fleetManagement.adoptKey")}
            </ScopedButton>
          </>
        }
      />
      <ErrorNotice error={resources.error} />
      {resources.isPending && <p role="status">{t("loadingFleet")}</p>}
      {resources.data?.length === 0 && <p>{t(isModel ? "fleetManagement.noModels" : "fleetManagement.noKeys")}</p>}
      {!!resources.data?.length && (
        <ResultsTable
          columns={columns}
          rowKeys={resources.data.map((row) => row.id)}
          rows={resources.data.map((row) => [
            row.name,
            row.deleted ? (
              <Badge key={row.id} variant="outline">
                {t("fleetManagement.deleteRequested")}
              </Badge>
            ) : (
              row.dataplanes.join(", ")
            ),
            ...("fleet_model_id" in row ? [row.tpm, row.rpm] : []),
            <FleetRowActions
              key={row.id}
              row={row}
              isModel={isModel}
              reason={reason}
              onStatus={() => setSelected({ id: row.id, name: row.name })}
              onEdit={() => setEditor({ mode: "edit", id: row.id })}
              onLifecycle={(action) =>
                setLifecycle({ action, resource: { id: row.id, name: row.name, deleted: row.deleted } })
              }
            />,
          ])}
          onRefresh={() => void resources.refetch()}
          isFetching={resources.isFetching}
        />
      )}
      {editId && detail.isFetching && <p role="status">{t("loadingFleet")}</p>}
      {editId && <ErrorNotice error={detail.error} />}
      {draft && (
        <FleetResourceEditor
          key={editId || draft.mode}
          draft={draft}
          api={props.api}
          dataplanes={dataplanes}
          onClose={() => setEditor(undefined)}
          onSaved={(id, name) => void saved(id, name)}
        />
      )}
      <FleetLifecycleDialog
        kind={props.kind}
        lifecycle={lifecycle}
        api={props.api}
        onClose={() => setLifecycle(undefined)}
        onDone={(done) => void changed(done)}
      />
      {selected && (
        <section className="space-y-3 rounded-lg border p-4">
          <h2 className="text-lg font-semibold">{t("fleetManagement.statusFor", { name: selected.name })}</h2>
          <ErrorNotice error={status.error} />
          {status.isPending && <p role="status">{t("loadingFleet")}</p>}
          {status.data && <FleetStatusTable rows={status.data} />}
        </section>
      )}
    </>
  );
}

const rateColumnLabels = { model: ["TPM", "RPM"], key: [] };

function FleetStatusTable({ rows }: { rows: StatusRows }) {
  const { t } = useTranslation("translation", { keyPrefix: "controlPlane" });
  return (
    <Table>
      <TableHeader>
        <TableRow>
          <TableHead>{t("dataplane")}</TableHead>
          <TableHead>{t("fleetManagement.state")}</TableHead>
          <TableHead>{t("fleetManagement.desiredRevision")}</TableHead>
          <TableHead>{t("fleetManagement.appliedRevision")}</TableHead>
          <TableHead>{t("fleetManagement.attemptedRevision")}</TableHead>
          <TableHead>{t("fleetManagement.lastError")}</TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        {rows.map((target) => (
          <TableRow key={target.dataplane_id}>
            <TableCell>{target.dataplane_id}</TableCell>
            <TableCell>
              <Badge variant={target.state === "unreachable" || target.state === "error" ? "destructive" : "secondary"}>
                {t(`fleetManagement.status.${target.state}`)}
              </Badge>
            </TableCell>
            <TableCell>{target.desired_revision ?? t("notSet")}</TableCell>
            <TableCell>{target.applied_revision ?? t("notSet")}</TableCell>
            <TableCell>{target.attempted_revision ?? t("notSet")}</TableCell>
            <TableCell className="whitespace-normal">{target.last_error ?? t("notSet")}</TableCell>
          </TableRow>
        ))}
      </TableBody>
    </Table>
  );
}
