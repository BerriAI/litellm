import { useQueryClient } from "@tanstack/react-query";
import { Inbox } from "lucide-react";
import { parseAsStringLiteral, useQueryStates } from "nuqs";
import { useRef } from "react";
import { useTranslation } from "react-i18next";
import { useUISettings } from "@/app/(dashboard)/hooks/uiSettings/useUISettings";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { isProxyAdminRole } from "@/utils/roles";
import { ChangeFilters, states } from "./ChangeFilters";
import { ChangeList } from "./ChangeList";

const params = {
  changes: parseAsStringLiteral(["queue"] as const),
  changeStatus: parseAsStringLiteral(states),
};

type Props = { admin: boolean; onRefresh: () => void };

export default function AgentChanges({ onRefresh }: Pick<Props, "onRefresh">) {
  const { userId, userRole, isViewOnly } = useAuthorized();
  const settings = useUISettings({ selectedDataplane: true, staleTime: 0 });
  if (!settings.data?.enable_change_requests || isViewOnly || !userId) return null;
  return <Changes admin={isProxyAdminRole(userRole ?? "")} onRefresh={onRefresh} />;
}

function Changes(props: Props) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  const [{ changes, changeStatus }, update] = useQueryStates(params);
  const trigger = useRef<HTMLButtonElement | null>(null);
  const queryClient = useQueryClient();
  const title = props.admin ? t("queue") : t("mine");
  const status = changeStatus ?? (props.admin ? "proposed" : undefined);
  const refresh = () => {
    props.onRefresh();
    void queryClient.invalidateQueries({ queryKey: ["agentChanges"] });
  };
  function start(button: HTMLButtonElement) {
    trigger.current = button;
    const selection = { changes: "queue", changeStatus: null } as const;
    void update(selection);
  }
  function close(value: boolean) {
    if (value) return;
    void update(null);
  }
  return (
    <>
      <Button variant="outline" onClick={(e) => start(e.currentTarget)}>
        <Inbox />
        {title}
      </Button>
      <Dialog open={changes === "queue"} onOpenChange={close}>
        <DialogContent className="max-h-[90dvh] grid-cols-1 overflow-auto p-4 sm:max-w-2xl sm:p-6" finalFocus={trigger}>
          <DialogHeader className="min-w-0 pr-6">
            <DialogTitle>{title}</DialogTitle>
            <DialogDescription>{t("queueHint")}</DialogDescription>
          </DialogHeader>
          <fieldset className="grid min-w-0 grid-cols-1 gap-4">
            <ChangeFilters admin={props.admin} status={status} onChange={update} onRefresh={refresh} />
            <ChangeList status={status} />
          </fieldset>
        </DialogContent>
      </Dialog>
    </>
  );
}
