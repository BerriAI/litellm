import { useQueryClient } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import { displayTimestamp } from "@/i18n/displayDate";
import { ChangeError } from "./ChangeFeedback";
import {
  type ChangeStatus,
  changeListKey,
  loadFailure,
  stateKey,
  useChanges,
  usePeople,
  type Viewer,
} from "./changeRequests";

type ChangeListProps = Viewer & {
  status?: ChangeStatus;
  resourceId?: string;
  focusId?: string;
  onSelect: (id: string, newestVersion: number | null) => void;
};

export function ChangeList({ admin, userId, status, resourceId, focusId, onSelect }: ChangeListProps) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  const client = useQueryClient();
  const page = useChanges({ status, resourceId });
  const rows = page.data?.pages.flatMap((part) => part.items) ?? [];
  const authors = page.data?.pages.map((part) => part.items.map((row) => row.created_by)) ?? [];
  const people = usePeople({ admin, userId }, authors);
  const newest = rows[0]?.kind === "delete" ? null : rows[0]?.version ?? null;
  const startOver = () => void client.resetQueries({ queryKey: changeListKey });
  const title = (row: (typeof rows)[number]) => {
    const kind = t(`kind.${row.kind}`);
    if (resourceId && row.version !== null) return `${t("version", { version: row.version })} · ${kind}`;
    const name = row.agent_name ?? (row.kind === "proposal_create" ? null : t("deletedAgent"));
    return name === null ? kind : `${name} · ${kind}`;
  };
  if (page.isPending) return <p role="status">{t("loading")}</p>;
  return (
    <div className="grid min-w-0 gap-2">
      {!rows.length && !page.isError && <p role="status">{resourceId ? t("emptyHistory") : t("emptyQueue")}</p>}
      {rows.map((row) => (
        <button
          type="button"
          key={row.id}
          className="grid min-w-0 gap-1 rounded-md border p-3 text-left break-all outline-none hover:bg-muted focus-visible:ring-3 focus-visible:ring-ring/50"
          autoFocus={focusId === row.id}
          onClick={() => onSelect(row.id, newest)}
        >
          <span className="font-medium">{title(row)}</span>
          <span className="text-xs text-muted-foreground">
            {t(stateKey(row, resourceId ? newest : undefined))} ·{" "}
            {t("author", { author: people.author(row.created_by), time: displayTimestamp(new Date(row.created_at)) })}
          </span>
        </button>
      ))}
      {page.isError && <ChangeError failure={loadFailure(page.error)} action={{ label: "reload", run: startOver }} />}
      {page.hasNextPage && !page.isError && (
        <Button variant="outline" disabled={page.isFetching} onClick={() => void page.fetchNextPage()}>
          {page.isFetching ? t("loading") : t("more")}
        </Button>
      )}
    </div>
  );
}
