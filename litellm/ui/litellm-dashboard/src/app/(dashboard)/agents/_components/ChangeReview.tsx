import { useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import { displayTimestamp } from "@/i18n/displayDate";
import { ChangeValue } from "./ChangeFeedback";
import { type ChangeDetail, useChangeDetail } from "./changeRequests";
import { ReviewDiff, reviewDiff } from "./ReviewDiff";

export function ChangeReview({ id }: { id: string }) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  const detail = useChangeDetail(id);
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
  return <ReviewBody row={detail.data} />;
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
      {row.decided_by && <p>{t("decisionBy", { actor: row.decided_by })}</p>}
      {row.note && <blockquote className="border-l-2 pl-3 whitespace-pre-wrap">{row.note}</blockquote>}
    </div>
  );
}

function ReviewBody({ row }: { row: ChangeDetail }) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  const diff = reviewDiff.safeParse(row.diff);
  const stale = row.status === "proposed" && row.made_from !== row.current_version;
  return (
    <div className="grid min-w-0 gap-4 break-words">
      <ReviewSummary row={row} />
      {stale && (
        <p role="alert">{row.current_version == null ? t("missing") : t("stale", { version: row.current_version })}</p>
      )}
      {diff.success && <ReviewDiff diff={diff.data} />}
      {row.config && (
        <details open={!diff.success}>
          <summary className="cursor-pointer font-medium">{t("snapshot")}</summary>
          <ChangeValue value={row.config} />
        </details>
      )}
    </div>
  );
}
