import { useQueryClient } from "@tanstack/react-query";
import { History, Inbox, Plus } from "lucide-react";
import { parseAsString, parseAsStringLiteral, useQueryStates } from "nuqs";
import { useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { useUISettings } from "@/app/(dashboard)/hooks/uiSettings/useUISettings";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { displayTimestamp } from "@/i18n/displayDate";
import { toast } from "@/lib/toast";
import { isProxyAdminRole } from "@/utils/roles";
import { ChangeFilters, states } from "./ChangeFilters";
import { ChangeProposal } from "./ChangeProposal";
import { ChangeReview } from "./ChangeReview";
import { type ChangeDetail, type ChangeSummary, useChanges } from "./changeRequests";

const params = {
  changes: parseAsStringLiteral(["queue", "history", "propose"] as const),
  changeId: parseAsString,
  historyAgent: parseAsString,
  changeStatus: parseAsStringLiteral(states),
};

type Props = { userId: string; admin: boolean; onRefresh: () => void };

export default function AgentChanges({ onRefresh }: Pick<Props, "onRefresh">) {
  const { userId, userRole, isViewOnly } = useAuthorized();
  const settings = useUISettings({ selectedDataplane: true, staleTime: 0 });
  if (!settings.data?.enable_change_requests || isViewOnly || !userId) return null;
  return <Changes userId={userId} admin={isProxyAdminRole(userRole ?? "")} onRefresh={onRefresh} />;
}

function Changes(props: Props) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  const [{ changes, changeId, changeStatus, historyAgent }, update] = useQueryStates(params);
  const [earlier, setEarlier] = useState<ChangeDetail>();
  const [busy, setBusy] = useState(false);
  const trigger = useRef<HTMLButtonElement | null>(null);
  const queryClient = useQueryClient();
  const title = props.admin ? t("queue") : t("mine");
  const history = props.admin && changes === "history";
  const status = changeStatus ?? (props.admin ? "proposed" : undefined);
  const open = changes === "queue" || changes === "propose" || history;
  const headings = {
    history: [t("history"), t("historyHint")],
    propose: [t("propose"), t("submitHint")],
    queue: [title, t("queueHint")],
  };
  const [heading, hint] = headings[changes ?? "queue"];
  const refresh = () => {
    props.onRefresh();
    void queryClient.invalidateQueries({ queryKey: ["agentChanges"] });
    void queryClient.invalidateQueries({ queryKey: ["agentChange"] });
  };
  function start(button: HTMLButtonElement, view: "queue" | "history" | "propose") {
    trigger.current = button;
    setEarlier(undefined);
    const selection = { changes: view, changeId: null, changeStatus: null, historyAgent: null };
    void update(selection);
  }
  function close(value: boolean) {
    if (value || busy) return;
    setEarlier(undefined);
    void update(null);
  }
  function revise(row: ChangeDetail) {
    setEarlier(row);
    void update({ changes: "propose", changeId: null, historyAgent: null });
  }
  function complete(row: ChangeDetail) {
    toast.success(t(`state.${row.status}`));
    refresh();
    setEarlier(undefined);
    void update({
      changes: history ? "history" : "queue",
      changeId: row.id,
      changeStatus: history ? null : row.status,
    });
  }
  return (
    <>
      <Button variant="outline" onClick={(e) => start(e.currentTarget, "queue")}>
        <Inbox />
        {title}
      </Button>
      <Button variant="outline" onClick={(e) => start(e.currentTarget, "propose")}>
        <Plus />
        {t("propose")}
      </Button>
      {props.admin && (
        <Button variant="outline" onClick={(e) => start(e.currentTarget, "history")}>
          <History />
          {t("history")}
        </Button>
      )}
      <Dialog open={open} onOpenChange={close} disablePointerDismissal={changes === "propose"}>
        <DialogContent
          className="max-h-[90dvh] grid-cols-1 overflow-auto p-4 sm:max-w-2xl sm:p-6"
          finalFocus={trigger}
          showCloseButton={!busy}
        >
          <DialogHeader className="min-w-0 pr-6">
            <DialogTitle>{heading}</DialogTitle>
            <DialogDescription>{hint}</DialogDescription>
          </DialogHeader>
          <fieldset className="grid min-w-0 grid-cols-1 gap-4" disabled={busy}>
            {changes === "propose" ? (
              <ChangeProposal userId={props.userId} earlier={earlier} onBusy={setBusy} onSuccess={complete} />
            ) : (
              <>
                {changeId ? (
                  <Button variant="link" className="w-fit" onClick={() => void update({ changeId: null })}>
                    {t("back")}
                  </Button>
                ) : (
                  <ChangeFilters
                    history={history}
                    historyAgent={historyAgent}
                    admin={props.admin}
                    status={status}
                    onChange={update}
                    onRefresh={refresh}
                  />
                )}
                {(!history || historyAgent) && (
                  <ChangeList
                    resourceId={history ? historyAgent ?? undefined : undefined}
                    status={history ? "deployed" : status}
                    onSelect={(id) => void update({ changeId: id })}
                    detail={
                      changeId
                        ? (head) => (
                            <ChangeReview
                              key={changeId}
                              id={changeId}
                              admin={props.admin}
                              historyHead={history ? head : undefined}
                              historyAgent={history ? historyAgent : null}
                              onBusy={setBusy}
                              onSuccess={complete}
                              onRefresh={refresh}
                              onRevise={revise}
                            />
                          )
                        : undefined
                    }
                  />
                )}
              </>
            )}
          </fieldset>
        </DialogContent>
      </Dialog>
    </>
  );
}

function ChangeList({
  resourceId,
  status,
  onSelect,
  detail,
}: {
  resourceId?: string;
  status?: ChangeSummary["status"];
  onSelect: (id: string) => void;
  detail?: (head: number | null) => React.ReactNode;
}) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  const page = useChanges(resourceId, status, !detail || Boolean(resourceId));
  const rows = page.data?.pages.flatMap((part) => part.items) ?? [];
  if (detail && !resourceId) return detail(null);
  if (page.isError) {
    return (
      <div role="alert">
        {t("loadFailed")}
        <Button variant="link" onClick={() => void page.refetch()}>
          {t("retry")}
        </Button>
      </div>
    );
  }
  if (page.isPending || (page.isFetching && !page.isFetchingNextPage)) return <p role="status">{t("loading")}</p>;
  const latest = rows[0];
  if (detail) return detail(latest?.kind === "delete" ? null : latest?.version ?? null);
  return (
    <div className="grid min-w-0 gap-2">
      {resourceId && (
        <p className="break-all">
          {t("agent")}: {resourceId}
        </p>
      )}
      {!rows.length && <p role="status">{resourceId ? t("emptyHistory") : t("emptyQueue")}</p>}
      {rows.map((row) => (
        <button
          type="button"
          key={row.id}
          className="grid min-w-0 gap-1 rounded-md border p-3 text-left break-all hover:bg-muted focus-visible:ring-2"
          onClick={() => onSelect(row.id)}
        >
          <span className="font-medium">
            {row.version == null ? t(`state.${row.status}`) : t("version", { version: row.version })} ·{" "}
            {t(`kind.${row.kind}`)}
          </span>
          <span>
            {row.resource_id}
            {row.team_id && ` · ${row.team_id}`}
          </span>
          <span className="text-xs text-muted-foreground">
            {t("author", { author: row.created_by, time: displayTimestamp(new Date(row.created_at)) })}
          </span>
        </button>
      ))}
      {page.hasNextPage && (
        <Button disabled={page.isFetching} variant="outline" onClick={() => void page.fetchNextPage()}>
          {t("more")}
        </Button>
      )}
    </div>
  );
}
