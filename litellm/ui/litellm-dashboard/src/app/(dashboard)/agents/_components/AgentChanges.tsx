import { useQueryClient } from "@tanstack/react-query";
import { History, Inbox, Plus } from "lucide-react";
import { parseAsString, parseAsStringLiteral, useQueryStates } from "nuqs";
import { useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import type { Agent } from "@/components/agents/types";
import type { Team } from "@/components/key_team_helpers/key_list";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { toast } from "@/lib/toast";
import { ChangeFilters, states } from "./ChangeFilters";
import { ChangeProposal } from "./ChangeProposal";
import { ChangeReview } from "./ChangeReview";
import { type ChangeDetail, type ChangeScope, type ChangeSummary, useChanges } from "./changeRequests";
import { managed } from "./proposalDraft";

const params = {
  changes: parseAsStringLiteral(["queue", "history", "propose"] as const),
  changeId: parseAsString,
  historyAgent: parseAsString,
  changeStatus: parseAsStringLiteral(states),
};

type Props = ChangeScope & {
  admin: boolean;
  agents: Agent[];
  teams?: Team[] | null;
  listFailed: boolean;
  onReload: (commit?: { id: string; version: number }) => void;
};

export default function AgentChanges(props: Props) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  const [{ changes, changeId, changeStatus, historyAgent }, update] = useQueryStates(params);
  const [earlier, setEarlier] = useState<ChangeDetail>();
  const [busy, setBusy] = useState(false);
  const trigger = useRef<HTMLButtonElement | null>(null);
  const queryClient = useQueryClient();
  const agents = props.agents.filter(managed);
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
    void queryClient.invalidateQueries({ queryKey: ["agentChanges", props.scope] });
    void queryClient.invalidateQueries({ queryKey: ["agentChange", props.scope] });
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
    props.onReload();
    void update({ changes: "propose", changeId: null, historyAgent: null });
  }
  function complete(row: ChangeDetail) {
    toast.success(t(`state.${row.status}`));
    if (row.version != null) props.onReload({ id: row.resource_id, version: row.version });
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
      <Dialog open={open} onOpenChange={close}>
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
              <ChangeProposal
                {...props}
                agents={agents}
                earlier={earlier}
                onReload={() => props.onReload()}
                onBusy={setBusy}
                onSuccess={complete}
              />
            ) : (
              <>
                {changeId ? (
                  <Button variant="link" className="w-fit" onClick={() => void update({ changeId: null })}>
                    {t("back")}
                  </Button>
                ) : (
                  <ChangeFilters
                    agents={agents}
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
                    scope={props.scope}
                    resourceId={history ? historyAgent ?? undefined : undefined}
                    status={history ? "deployed" : status}
                    onSelect={(id) => void update({ changeId: id })}
                    detail={
                      changeId
                        ? (head) => (
                            <ChangeReview
                              key={changeId}
                              id={changeId}
                              scope={props.scope}
                              userId={props.userId}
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
  scope,
  resourceId,
  status,
  onSelect,
  detail,
}: {
  scope: string;
  resourceId?: string;
  status?: ChangeSummary["status"];
  onSelect: (id: string) => void;
  detail?: (head: number | null) => React.ReactNode;
}) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  const page = useChanges(scope, resourceId, status, !detail || Boolean(resourceId));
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
            {row.version == null ? t(`state.${row.status}`) : t("version", { version: row.version })} · {row.kind}
          </span>
          <span>
            {row.resource_id}
            {row.team_id && ` · ${row.team_id}`}
          </span>
          <span className="text-xs text-muted-foreground">
            {t("author", { author: row.created_by, time: new Date(row.created_at).toLocaleString() })}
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
