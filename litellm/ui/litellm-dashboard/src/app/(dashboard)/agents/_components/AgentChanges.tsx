import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Inbox } from "lucide-react";
import { parseAsString, parseAsStringLiteral, useQueryStates } from "nuqs";
import { useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { useControlPlane } from "@/contexts/ControlPlaneContext";
import { backgroundFetchClient } from "@/lib/http/api";
import { useUISettings } from "@/app/(dashboard)/hooks/uiSettings/useUISettings";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { toast } from "@/lib/toast";
import { isProxyAdminRole, isViewOnlySessionRole } from "@/utils/roles";
import { ChangeFilters, states } from "./ChangeFilters";
import { ChangeList } from "./ChangeList";
import { ChangeReview } from "./ChangeReview";
import type { ChangeDetail } from "./changeRequests";

const params = {
  changes: parseAsStringLiteral(["queue"] as const),
  changeId: parseAsString,
  changeStatus: parseAsStringLiteral(states),
};

type Props = { admin: boolean; onDeployed: (agentId: string) => void };

export default function AgentChanges({ onDeployed }: Pick<Props, "onDeployed">) {
  const { userId, userRole, isViewOnly } = useAuthorized();
  const settings = useUISettings({ selectedDataplane: true, staleTime: 0 });
  const plane = useControlPlane();
  const identity = {
    queryKey: ["agentChangeCaller", plane?.selected, userId],
    enabled: Boolean(plane?.selected && settings.data?.enable_change_requests && !isViewOnly),
    queryFn: async ({ signal }: { signal: AbortSignal }) => {
      const { data } = await backgroundFetchClient.GET("/management/v1/users/me", { signal });
      if (!data) throw new Error("Missing dataplane user");
      return data;
    },
    gcTime: 0,
  };
  const { data: caller } = useQuery(identity);
  const actorId = plane ? caller?.user_id : userId;
  const role = plane ? caller?.user_role : userRole;
  const enabled = settings.data?.enable_change_requests && !isViewOnly;
  if (!enabled || !actorId || isViewOnlySessionRole(role ?? undefined)) return null;
  return <Changes key={plane?.selected} admin={isProxyAdminRole(role ?? "")} onDeployed={onDeployed} />;
}

function Changes(props: Props) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  const [{ changes, changeId, changeStatus }, update] = useQueryStates(params);
  const [busy, setBusy] = useState(false);
  const trigger = useRef<HTMLButtonElement | null>(null);
  const queryClient = useQueryClient();
  const title = props.admin ? t("queue") : t("mine");
  const status = changeStatus ?? (props.admin ? "proposed" : undefined);
  const refresh = () => {
    void queryClient.invalidateQueries({ queryKey: ["agentChanges"] });
    void queryClient.invalidateQueries({ queryKey: ["agentChange"] });
  };
  function start(button: HTMLButtonElement) {
    trigger.current = button;
    const selection = { changes: "queue", changeId: null, changeStatus: null } as const;
    void update(selection);
  }
  function close(value: boolean) {
    if (value || busy) return;
    void update(null);
  }
  function complete(row: ChangeDetail) {
    toast.success(t(`state.${row.status}`));
    if (row.status === "deployed") props.onDeployed(row.resource_id);
    refresh();
    void update({ changeId: row.id, changeStatus });
  }
  return (
    <>
      <Button variant="outline" onClick={(e) => start(e.currentTarget)}>
        <Inbox />
        {title}
      </Button>
      <Dialog open={changes === "queue"} onOpenChange={close}>
        <DialogContent
          className="max-h-[90dvh] grid-cols-1 overflow-auto p-4 sm:max-w-2xl sm:p-6"
          finalFocus={trigger}
          showCloseButton={!busy}
        >
          <DialogHeader className="min-w-0 pr-6">
            <DialogTitle>{title}</DialogTitle>
            <DialogDescription>{t("queueHint")}</DialogDescription>
          </DialogHeader>
          <fieldset className="grid min-w-0 grid-cols-1 gap-4" disabled={busy}>
            {changeId ? (
              <>
                <Button variant="link" className="w-fit" onClick={() => void update({ changeId: null })}>
                  {t("back")}
                </Button>
                <ChangeReview
                  key={changeId}
                  id={changeId}
                  admin={props.admin}
                  onBusy={setBusy}
                  onSuccess={complete}
                  onRefresh={refresh}
                  onAgentChanged={props.onDeployed}
                />
              </>
            ) : (
              <>
                <ChangeFilters admin={props.admin} status={status} onChange={update} onRefresh={refresh} />
                <ChangeList status={status} onSelect={(id) => void update({ changeId: id })} />
              </>
            )}
          </fieldset>
        </DialogContent>
      </Dialog>
    </>
  );
}
