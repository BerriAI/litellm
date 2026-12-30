import { useQueryClient } from "@tanstack/react-query";
import { History, Inbox } from "lucide-react";
import { useMemo } from "react";
import { useTranslation } from "react-i18next";
import { DataTable } from "@/components/shared/DataTable";
import { formatCellDate } from "@/components/shared/table_cells";
import { Button } from "@/components/ui/button";
import { ChangeError } from "./ChangeFeedback";
import { type ChangeRow, getChangeColumns } from "./ChangeListColumns";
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
  const columns = useMemo(() => getChangeColumns(t), [t]);
  const titles = (row: (typeof rows)[number]) => {
    const kind = t(`kind.${row.kind}`);
    if (resourceId && row.version !== null) return { title: t("version", { version: row.version }), subtitle: kind };
    const name = row.agent_name ?? (row.kind === "proposal_create" ? null : t("deletedAgent"));
    return name === null ? { title: kind } : { title: name, subtitle: kind };
  };
  const data = rows.map(
    (row): ChangeRow => ({
      id: row.id,
      ...titles(row),
      state: stateKey(row, resourceId ? newest : undefined),
      author: people.author(row.created_by),
      createdAt: row.created_at,
      focused: focusId === row.id,
      open: () => onSelect(row.id, newest),
    }),
  );
  const rowLabel = (row: ChangeRow) =>
    [row.title, row.subtitle, t(row.state), row.author, formatCellDate(new Date(row.createdAt), "date")]
      .filter(Boolean)
      .join(" ");
  return (
    <div className="grid min-w-0 gap-2">
      {(rows.length > 0 || !page.isError) && (
        <DataTable
          data={data}
          columns={columns}
          getRowId={(row) => row.id}
          onRowClick={(row) => row.open()}
          getRowLabel={rowLabel}
          isLoading={page.isPending}
          loadingMessage=""
          skeletonRowCount={4}
          noDataMessage={<EmptyState history={Boolean(resourceId)} />}
          size="compact"
        />
      )}
      {page.isPending && (
        <span role="status" className="sr-only">
          {t("loading")}
        </span>
      )}
      {page.isError && <ChangeError failure={loadFailure(page.error)} action={{ label: "reload", run: startOver }} />}
      {page.hasNextPage && !page.isError && (
        <Button
          variant="outline"
          size="sm"
          className="justify-self-center"
          disabled={page.isFetching}
          onClick={() => void page.fetchNextPage()}
        >
          {page.isFetching ? t("loading") : t("more")}
        </Button>
      )}
    </div>
  );
}

function EmptyState({ history }: { history: boolean }) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  const Icon = history ? History : Inbox;
  return (
    <div className="flex flex-col items-center gap-1 py-6">
      <div className="mb-1 flex size-10 items-center justify-center rounded-lg bg-muted">
        <Icon className="size-5 text-muted-foreground" />
      </div>
      <div role="status" className="text-sm font-medium text-foreground">
        {history ? t("emptyHistory") : t("emptyQueue")}
      </div>
      <div className="text-sm text-muted-foreground">{history ? t("emptyHistoryHint") : t("emptyHint")}</div>
    </div>
  );
}
