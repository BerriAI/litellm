import { useMutation } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import type { ControlPlaneApi } from "@/lib/http/controlPlane";
import { ErrorNotice } from "./ControlPlaneShared";

export type FleetLifecycle = {
  action: "delete" | "release";
  resource: { id: string; name: string; deleted?: boolean };
};

type Props = {
  kind: "model" | "key";
  lifecycle: FleetLifecycle | undefined;
  api: ControlPlaneApi;
  onClose: () => void;
  onDone: (lifecycle: FleetLifecycle) => void;
};

const requests = {
  model: { delete: "deleteModel", release: "releaseModel" },
  key: { delete: "deleteKey", release: "releaseKey" },
} as const;

export function FleetLifecycleDialog({ kind, lifecycle, api, onClose, onDone }: Props) {
  const { t } = useTranslation("translation", { keyPrefix: "controlPlane" });
  const run = useMutation({
    mutationFn: async ({ action, resource }: FleetLifecycle) => {
      await api[requests[kind][action]](resource.id);
    },
    onSuccess: (_, done) => onDone(done),
  });
  if (!lifecycle) return null;
  const close = () => {
    run.reset();
    onClose();
  };
  const { action, resource } = lifecycle;
  const isDelete = action === "delete";
  return (
    <Dialog open onOpenChange={(open) => !open && !run.isPending && close()}>
      <DialogContent className="sm:max-w-md">
        <DialogHeader>
          <DialogTitle>
            {t(isDelete ? "fleetManagement.deleteTitle" : "fleetManagement.releaseTitle", { name: resource.name })}
          </DialogTitle>
          <DialogDescription>
            {t(
              !isDelete && resource.deleted
                ? "fleetManagement.releaseDeletedDescription"
                : `fleetManagement.${action}Description.${kind}`,
            )}
          </DialogDescription>
        </DialogHeader>
        <ErrorNotice error={run.error} />
        <DialogFooter>
          <Button type="button" variant="outline" disabled={run.isPending} onClick={close}>
            {t("cancel")}
          </Button>
          <Button
            type="button"
            variant={isDelete ? "destructive" : "default"}
            disabled={run.isPending}
            onClick={() => run.mutate(lifecycle)}
          >
            {t(isDelete ? "fleetManagement.confirmDelete" : "fleetManagement.confirmRelease")}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
