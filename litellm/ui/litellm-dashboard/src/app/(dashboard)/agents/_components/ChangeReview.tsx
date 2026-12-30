import { useId, useState } from "react";
import { useController } from "react-hook-form";
import { useTranslation } from "react-i18next";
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
import { formatFullTimestamp } from "@/components/shared/table_cells";
import { Button } from "@/components/ui/button";
import { Field, FieldLabel } from "@/components/ui/field";
import { Textarea } from "@/components/ui/textarea";
import { useZodForm } from "@/lib/forms/useZodForm";
import { changeReviewSchema } from "./change-review/schema";
import { ChangeError, ChangeValue, ChangeWarning, Fold, Loading, StateBadge } from "./ChangeFeedback";
import {
  type AgentName,
  type ChangeDetail,
  loadFailure,
  stateKey,
  type TeamName,
  useChange,
  useChangeAction,
  useChanges,
  usePeople,
} from "./changeRequests";
import { ReviewDiff, reviewDiff } from "./ReviewDiff";

type ReviewProps = {
  id: string;
  admin: boolean;
  userId: string;
  agents: readonly AgentName[];
  teams?: readonly TeamName[];
  onAgentChanged: (agentId: string) => void;
  onOpen: (id: string) => void;
  onEdit: (change: ChangeDetail) => void;
};

export function ChangeReview(props: ReviewProps) {
  const change = useChange(props.id);
  if (change.isPending) return <Loading />;
  if (!change.data) {
    return (
      <ChangeError failure={loadFailure(change.error)} action={{ label: "retry", run: () => void change.refetch() }} />
    );
  }
  return <ReviewBody {...props} row={change.data} />;
}

type BodyProps = ReviewProps & { row: ChangeDetail };

type SummaryProps = { row: ChangeDetail; listed?: number | null } & Pick<
  ReviewProps,
  "admin" | "userId" | "agents" | "teams"
>;

function Summary({ row, listed: newestListed, admin, userId, agents, teams }: SummaryProps) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  // The proxy sends the current version with a proposal only, where null means the agent is gone.
  const proposal = row.kind === "proposal_create" || row.kind === "proposal_edit";
  const current = proposal ? row.current_version : newestListed;
  const listed = agents.find((agent) => agent.agent_id === row.resource_id)?.agent_name;
  const name = typeof row.config?.agent_name === "string" ? row.config.agent_name : listed;
  const people = usePeople({ admin, userId }, [[row.created_by, row.decided_by]]);
  const team = teams?.find((known) => known.team_id === row.team_id)?.team_alias || row.team_id;
  return (
    <div className="grid gap-1 wrap-anywhere">
      <div className="flex flex-wrap items-center gap-2">
        <h3 className="text-base font-semibold">
          {name && `${name} · `}
          {t(`kind.${row.kind}`)}
        </h3>
        <StateBadge state={stateKey(row, current)} />
      </div>
      <p className="text-muted-foreground">
        {t("author", {
          author: people.author(row.created_by),
          time: formatFullTimestamp(new Date(row.created_at)),
        })}
      </p>
      {team && <p className="text-muted-foreground">{t("team", { team })}</p>}
      {row.version !== null && <p>{t("version", { version: row.version })}</p>}
      {row.restored_from !== null && <p>{t("restored", { version: row.restored_from })}</p>}
      {row.decided_by && <p>{people.decision(row.decided_by)}</p>}
      {row.note && (
        <blockquote className="mt-1 rounded-r-md border-l-2 bg-muted px-3 py-2 whitespace-pre-wrap">
          {row.note}
        </blockquote>
      )}
    </div>
  );
}

function Comparison({ row, admin }: { row: ChangeDetail; admin: boolean }) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  const diff = reviewDiff.safeParse(row.diff);
  return (
    <>
      {diff.success && <ReviewDiff diff={diff.data} />}
      {!diff.success && row.actions.includes("reject") && <ChangeWarning>{t("noDiff")}</ChangeWarning>}
      {row.config && (
        <Fold title={admin ? t("snapshot") : t("yours")} defaultOpen={!diff.success}>
          <ChangeValue value={row.config} />
        </Fold>
      )}
    </>
  );
}

function useSavedVersions(resourceId: string, enabled: boolean) {
  const versions = useChanges({ status: "deployed", resourceId }, enabled);
  const newest = versions.data?.pages[0]?.items[0];
  // Undefined until the list is read, null once the agent is deleted.
  const listed = newest && (newest.kind === "delete" ? null : newest.version);
  return { versions, listed };
}

function ReviewBody({ row, admin, userId, agents, teams, onAgentChanged, onOpen, onEdit }: BodyProps) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  const { control, handleSubmit } = useZodForm(changeReviewSchema, { defaultValues: { note: "" } });
  const { field: note } = useController({ control, name: "note" });
  const noteId = useId();
  const action = useChangeAction(() => onAgentChanged(row.resource_id));
  const blocked = action.busy || Boolean(action.failure?.reloadFirst);
  const restorable = admin && row.status === "deployed" && row.config ? row.version : null;
  const stale = row.status === "proposed" && row.made_from !== row.current_version;
  const { versions, listed } = useSavedVersions(row.resource_id, restorable !== null);
  const decide = (deploy: boolean) =>
    handleSubmit(({ note }) => {
      const decision = { type: "decide", id: row.id, deploy, note } as const;
      action.send(decision);
    });
  const restore = (source: number, expected: number) => {
    const request = { type: "restore", agentId: row.resource_id, source, expected } as const;
    action.send(request, (restored) => onOpen(restored.id));
  };
  return (
    <div className="grid min-w-0 gap-4 break-words">
      <Summary row={row} listed={listed} admin={admin} userId={userId} agents={agents} teams={teams} />
      {stale && <ChangeWarning>{row.current_version === null ? t("gone") : t("stale")}</ChangeWarning>}
      <Comparison row={row} admin={admin} />
      {admin && row.actions.includes("withdraw") && <p className="text-muted-foreground">{t("selfReview")}</p>}
      {action.failure && (
        <ChangeError failure={action.failure} action={{ label: "reload", run: () => void action.reload() }} />
      )}
      {row.actions.includes("reject") && (
        <>
          <Field className="gap-1">
            <FieldLabel htmlFor={noteId}>{t("note")}</FieldLabel>
            <Textarea id={noteId} value={note.value} maxLength={2000} disabled={blocked} onChange={note.onChange} />
          </Field>
          <div className="flex flex-wrap justify-end gap-2">
            <Button variant="outline" disabled={blocked || !note.value.trim()} onClick={decide(false)}>
              {t("reject")}
            </Button>
            {row.actions.includes("deploy") && (
              <Button disabled={blocked} onClick={decide(true)}>
                {action.busy ? t("sending") : t("deploy")}
              </Button>
            )}
          </div>
        </>
      )}
      {row.actions.includes("withdraw") && (
        <Button
          variant="outline"
          className="justify-self-end"
          disabled={blocked}
          onClick={() => action.send({ type: "withdraw", id: row.id })}
        >
          {action.busy ? t("sending") : t("withdraw")}
        </Button>
      )}
      <SendAgain row={row} blocked={blocked} onEdit={onEdit} />
      {restorable !== null && (
        <Restore versions={versions} current={listed} version={restorable} blocked={blocked} onRestore={restore} />
      )}
    </div>
  );
}

function SendAgain({ row, blocked, onEdit }: { row: ChangeDetail; blocked: boolean; onEdit: ReviewProps["onEdit"] }) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  // Nothing is left to edit once the agent is deleted.
  const deleted = row.made_from !== null && row.current_version === null;
  if (row.suggested_change === null || deleted) return null;
  return (
    <Button className="justify-self-end" disabled={blocked} onClick={() => onEdit(row)}>
      {t("revise")}
    </Button>
  );
}

type RestoreProps = {
  versions: ReturnType<typeof useChanges>;
  current?: number | null;
  version: number;
  blocked: boolean;
  onRestore: (source: number, expected: number) => void;
};

function Restore({ versions, current, version, blocked, onRestore }: RestoreProps) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  const [confirming, setConfirming] = useState(false);
  if (versions.isError) {
    const retry = { label: "retry", run: () => void versions.refetch() } as const;
    return <ChangeError failure={loadFailure(versions.error)} action={retry} />;
  }
  if (current == null || version >= current) return null;
  const confirm = () => {
    setConfirming(false);
    onRestore(version, current);
  };
  return (
    <AlertDialog open={confirming} onOpenChange={setConfirming}>
      <AlertDialogTrigger render={<Button className="justify-self-end" disabled={blocked} />}>
        {t("restore")}
      </AlertDialogTrigger>
      <AlertDialogContent>
        <AlertDialogHeader>
          <AlertDialogTitle>{t("restore")}</AlertDialogTitle>
          <AlertDialogDescription>{t("restoreHint", { source: version, expected: current })}</AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter>
          <AlertDialogCancel>{t("cancel")}</AlertDialogCancel>
          <Button onClick={confirm}>{t("confirmRestore")}</Button>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  );
}
