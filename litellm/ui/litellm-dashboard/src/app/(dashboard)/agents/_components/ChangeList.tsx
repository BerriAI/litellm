import { useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import { displayTimestamp } from "@/i18n/displayDate";
import { type ChangeSummary, useChanges } from "./changeRequests";

function LoadFailed({ page }: { page: ReturnType<typeof useChanges> }) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  const retry = page.isFetchNextPageError ? page.fetchNextPage : page.refetch;
  return (
    <div role="alert">
      {t("loadFailed")}
      <Button variant="link" disabled={page.isFetching} onClick={() => void retry()}>
        {t("retry")}
      </Button>
    </div>
  );
}

function headVersion(latest?: ChangeSummary) {
  return latest?.kind === "delete" ? null : latest?.version ?? null;
}

export function ChangeList({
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
  if (page.isError && !page.data && !detail) return <LoadFailed page={page} />;
  if (page.isPending || (page.isFetching && !page.isFetchingNextPage)) return <p role="status">{t("loading")}</p>;
  if (detail) {
    return (
      <>
        {page.isError && <LoadFailed page={page} />}
        {detail(headVersion(rows[0]))}
      </>
    );
  }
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
      {page.isError && <LoadFailed page={page} />}
      {page.hasNextPage && !page.isError && (
        <Button disabled={page.isFetching} variant="outline" onClick={() => void page.fetchNextPage()}>
          {t("more")}
        </Button>
      )}
    </div>
  );
}
