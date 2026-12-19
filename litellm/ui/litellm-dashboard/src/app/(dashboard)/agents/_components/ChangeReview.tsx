import { useState } from "react";
import { useTranslation } from "react-i18next";
import { z } from "zod";
import {
  AlertDialog,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
  AlertDialogTrigger,
} from "@/components/ui/alert-dialog";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { displayTimestamp } from "@/i18n/displayDate";
import { ChangeError, ChangeValue } from "./ChangeFeedback";
import { type Action, type ChangeDetail, useChangeAction, useChangeDetail } from "./changeRequests";

const pair = z.object({ old: z.unknown(), proposed: z.unknown() });
const names = z.array(z.string());
const diffFields = {
  changed_public_fields: z.record(
    z.string(),
    z.object({ old_json: z.string().nullable(), proposed_json: z.string().nullable() }),
  ),
  destinations: z.record(z.string(), pair.extend({ changed: z.boolean() })),
  header_names: z.record(z.string(), z.object({ added: names, removed: names, changed: names.optional() })),
  protected_changes: z.array(z.object({ path: z.string(), change: z.enum(["added", "removed", "modified"]) })),
};
const reviewDiff = z.object(diffFields);

function ReviewDiff({ diff }: { diff: z.infer<typeof reviewDiff> }) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  return (
    <section className="grid min-w-0 gap-3">
      <h3 className="font-semibold">{t("differences")}</h3>
      {Object.entries(diff.changed_public_fields).map(([path, values]) => (
        <div key={path} className="min-w-0">
          <code className="break-all">{path}</code>
          <div className="mt-1 grid gap-2 sm:grid-cols-2">
            <div className="min-w-0">
              <span className="text-muted-foreground">{t("previous")}</span>
              <ChangeValue json={values.old_json ?? t("notSet")} />
            </div>
            <div className="min-w-0">
              <span className="text-muted-foreground">{t("proposedValue")}</span>
              <ChangeValue json={values.proposed_json ?? t("notSet")} />
            </div>
          </div>
        </div>
      ))}
      {Object.entries(diff.destinations).map(([key, destination]) => (
        <div key={key}>
          <h4 className="font-medium">
            {t("destination")} · {key}
          </h4>
          <ChangeValue value={destination} />
        </div>
      ))}
      {Object.entries(diff.header_names).map(([key, value]) => (
        <div key={key}>
          <h4 className="font-medium">
            {t("headers")} · {key}
          </h4>
          <ChangeValue value={value} />
        </div>
      ))}
      <h4 className="font-medium">{t("protected")}</h4>
      {!diff.protected_changes.length && <p>{t("unchanged")}</p>}
      {diff.protected_changes.map(({ path, change }) => (
        <p key={path} className="break-all">
          <code>{path}</code> · {t(`protection.${change}`)}
        </p>
      ))}
    </section>
  );
}

type ReviewProps = {
  id: string;
  admin: boolean;
  historyHead?: number | null;
  historyAgent: string | null;
  onSuccess: (result: ChangeDetail) => void;
  onRevise: (result: ChangeDetail) => void;
  onRefresh: () => void;
  onBusy: (busy: boolean) => void;
};

export function ChangeReview(props: ReviewProps) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  const detail = useChangeDetail(props.id);
  if (detail.isError) {
    return (
      <div role="alert">
        {t("loadFailed")}
        <Button variant="link" onClick={() => void detail.refetch()}>
          {t("retry")}
        </Button>
      </div>
    );
  }
  if (detail.isFetching || !detail.data) return <p role="status">{t("loading")}</p>;
  if (props.historyAgent && (detail.data.resource_id !== props.historyAgent || detail.data.status !== "deployed")) {
    return <p role="alert">{t("loadFailed")}</p>;
  }
  return <ReviewBody {...props} row={detail.data} />;
}

function ReviewSummary({ row }: { row: ChangeDetail }) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  return (
    <div className="space-y-1 break-all">
      <h3 className="font-semibold">
        {String(row.config?.agent_name ?? row.resource_id)} · {t(`state.${row.status}`)}
      </h3>
      <p>{t("author", { author: row.created_by, time: displayTimestamp(new Date(row.created_at)) })}</p>
      <p>
        {t("agent")}: {row.resource_id}
      </p>
      {row.team_id && (
        <p>
          {t("team")}: {row.team_id}
        </p>
      )}
      {row.made_from !== null && <p>{t("base", { version: row.made_from })}</p>}
      {row.version !== null && <p>{t("version", { version: row.version })}</p>}
      {row.restored_from !== null && <p>{t("restored", { version: row.restored_from })}</p>}
      {row.decided_by && <p>{t("decisionBy", { actor: row.decided_by })}</p>}
      {row.note && <blockquote className="border-l-2 pl-3 whitespace-pre-wrap">{row.note}</blockquote>}
    </div>
  );
}

type Controls = { row: ChangeDetail; blocked: boolean; send: (action: Action) => Promise<void> };

function Decision({ row, blocked, send, canDeploy }: Controls & { canDeploy: boolean }) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  const [note, setNote] = useState("");
  const tooLong = Array.from(note).length > 2000;
  function decide(deploy: boolean) {
    const decision = { type: "decide", id: row.id, deploy, note } as const;
    void send(decision);
  }
  return (
    <>
      <label className="grid gap-2">
        {t("note")}
        <Textarea value={note} disabled={blocked} onChange={(e) => setNote(e.target.value)} />
      </label>
      {tooLong && <p role="alert">{t("noteLength")}</p>}
      <div className="flex flex-wrap justify-end gap-2">
        <Button variant="outline" disabled={blocked || !note.trim() || tooLong} onClick={() => decide(false)}>
          {t("reject")}
        </Button>
        <Button disabled={blocked || !canDeploy || tooLong} onClick={() => decide(true)}>
          {t("deploy")}
        </Button>
      </div>
    </>
  );
}

function Restore({ row, blocked, send, expected }: Controls & { expected: number }) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  const [confirming, setConfirming] = useState(false);
  const source = row.version;
  if (source == null || source >= expected || !row.config) return null;
  function restore(agentId: string, version: number) {
    setConfirming(false);
    const request = { type: "restore", agentId, source: version, expected } as const;
    void send(request);
  }
  return (
    <AlertDialog open={confirming} onOpenChange={setConfirming}>
      <AlertDialogTrigger render={<Button disabled={blocked} />}>{t("restore")}</AlertDialogTrigger>
      <AlertDialogContent>
        <AlertDialogHeader>
          <AlertDialogTitle>{t("restore")}</AlertDialogTitle>
          <AlertDialogDescription>{t("restoreHint", { source, expected })}</AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter>
          <AlertDialogCancel>{t("cancel")}</AlertDialogCancel>
          <Button onClick={() => restore(row.resource_id, source)}>{t("confirmRestore")}</Button>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  );
}

// The proxy decides what this person may do. Only a deleted agent leaves nothing to revise.
function reviewState(row: ChangeDetail) {
  const deleted = row.made_from !== null && row.current_version === null;
  return {
    stale: row.status === "proposed" && row.made_from !== row.current_version,
    canDecide: row.actions.includes("reject"),
    canDeploy: row.actions.includes("deploy"),
    canWithdraw: row.actions.includes("withdraw"),
    canRevise: row.suggested_change !== null && !deleted,
  };
}

function ReviewBody({
  row,
  admin,
  historyHead,
  onSuccess,
  onRevise,
  onRefresh,
  onBusy,
}: ReviewProps & { row: ChangeDetail }) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  const action = useChangeAction(onSuccess);
  const diff = reviewDiff.safeParse(row.diff);
  const { stale, canDecide, canDeploy, canWithdraw, canRevise } = reviewState(row);
  const send = async (request: Action) => {
    onBusy(true);
    try {
      await action.send(request);
    } finally {
      onBusy(false);
    }
  };
  const controls = { row, blocked: action.blocked, send };
  return (
    <div className="grid min-w-0 gap-4 break-words">
      <ReviewSummary row={row} />
      {stale && (
        <p role="alert">{row.current_version == null ? t("missing") : t("stale", { version: row.current_version })}</p>
      )}
      {admin && canWithdraw && <p>{t("selfReview")}</p>}
      {diff.success ? <ReviewDiff diff={diff.data} /> : canDecide && <p role="alert">{t("noDiff")}</p>}
      {row.config && (
        <details open={historyHead !== undefined || !diff.success}>
          <summary className="cursor-pointer font-medium">{t("snapshot")}</summary>
          <ChangeValue value={row.config} />
        </details>
      )}
      {action.error && <ChangeError error={action.error} next={{ label: "reload", run: onRefresh }} />}
      {canDecide && <Decision {...controls} canDeploy={canDeploy && diff.success} />}
      {canWithdraw && (
        <Button variant="outline" disabled={action.blocked} onClick={() => void send({ type: "withdraw", id: row.id })}>
          {t("withdraw")}
        </Button>
      )}
      {canRevise && (
        <Button disabled={action.blocked} onClick={() => onRevise(row)}>
          {t("revise")}
        </Button>
      )}
      {admin && historyHead != null && <Restore key={historyHead} {...controls} expected={historyHead} />}
    </div>
  );
}
