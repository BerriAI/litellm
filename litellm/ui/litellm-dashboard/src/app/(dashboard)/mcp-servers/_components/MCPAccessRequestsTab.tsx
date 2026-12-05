"use client";

import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { parseAsString, parseAsStringLiteral, useQueryStates } from "nuqs";
import { useTranslation } from "react-i18next";
import { mcpServersKeys } from "@/app/(dashboard)/hooks/mcpServers/useMCPServers";
import {
  fetchMCPAccessRequests,
  reviewMCPAccessRequest,
  type MCPAccessDecision,
  type MCPAccessRequest,
} from "@/components/networking";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { toast } from "@/lib/toast";
import { MCPAccessNotesDialog } from "./MCPAccessNotesDialog";
import { mcpAccessQueryKey } from "./mcpAccessQueryKeys";

const STATUSES = ["all", "pending", "approved", "denied"] as const;
const filters = {
  request_search: parseAsString.withDefault(""),
  request_status: parseAsStringLiteral(STATUSES).withDefault("all"),
};

type Review = { request: MCPAccessRequest; decision: MCPAccessDecision; target: string };
const STATUS_VARIANTS = { pending: "secondary", approved: "default", denied: "destructive" } as const;

function RequestCard({
  request,
  target,
  onReview,
}: {
  request: MCPAccessRequest;
  target: string;
  onReview: (decision: MCPAccessDecision) => void;
}) {
  const { t, i18n } = useTranslation();
  return (
    <article className="min-w-0 space-y-3 rounded-lg border bg-card p-4">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="min-w-0 break-words">
          <h3 className="font-semibold">{request.server_name || request.server_id}</h3>
          <p className="text-sm text-muted-foreground">{target}</p>
        </div>
        <Badge variant={STATUS_VARIANTS[request.status]}>{t(`mcpServers.selfServe.${request.status}`)}</Badge>
      </div>
      <p className="break-words text-sm text-muted-foreground">
        {t("mcpServers.selfServe.requester")}: {request.requested_by_email || request.requested_by}
        {" · "}
        <time dateTime={request.created_at}>{new Date(request.created_at).toLocaleString(i18n.language)}</time>
      </p>
      {request.reason && <p className="whitespace-pre-wrap break-words text-sm">{request.reason}</p>}
      {request.status !== "pending" && (
        <div className="space-y-1 break-words text-sm">
          {request.reviewed_by && (
            <p>
              {t("mcpServers.selfServe.reviewer")}: {request.reviewed_by}
            </p>
          )}
          {request.review_notes && <p className="whitespace-pre-wrap text-muted-foreground">{request.review_notes}</p>}
        </div>
      )}
      {request.status === "pending" && request.can_review && (
        <div className="flex flex-wrap gap-2">
          <Button onClick={() => onReview("approve")}>{t("mcpServers.selfServe.approve")}</Button>
          <Button variant="outline" onClick={() => onReview("deny")}>
            {t("mcpServers.selfServe.deny")}
          </Button>
        </div>
      )}
    </article>
  );
}

export function MCPAccessRequestsTab({ accessToken }: { accessToken: string }) {
  const { t } = useTranslation();
  const [{ request_search, request_status }, setFilters] = useQueryStates(filters);
  const [review, setReview] = useState<Review | null>(null);
  const accessKey = mcpAccessQueryKey(accessToken);
  const queryClient = useQueryClient();
  const requests = useQuery({
    queryKey: [...accessKey, "requests", request_status],
    queryFn: () => fetchMCPAccessRequests(accessToken, request_status === "all" ? undefined : request_status),
  });
  const decision = useMutation({
    mutationFn: ({ selected, notes }: { selected: Review; notes?: string }) =>
      reviewMCPAccessRequest(accessToken, selected.request.request_id, selected.decision, notes),
    onSuccess: async (_, { selected }) => {
      setReview(null);
      toast.success(
        t(selected.decision === "approve" ? "mcpServers.selfServe.approveSuccess" : "mcpServers.selfServe.denySuccess"),
      );
      const refreshAccess = queryClient.invalidateQueries({ queryKey: accessKey });
      if (selected.decision !== "approve") return refreshAccess;
      await Promise.all([refreshAccess, queryClient.invalidateQueries({ queryKey: mcpServersKeys.lists() })]);
    },
    onError: (error) => toast.error(error.message || t("mcpServers.selfServe.saveError")),
  });
  const summary = requests.data;
  const search = request_search.trim().toLowerCase();
  const cards = (summary?.requests ?? [])
    .map((request) => ({
      request,
      target:
        request.target_type === "team"
          ? t("mcpServers.selfServe.team", { team: request.team_alias || request.team_id })
          : t("mcpServers.selfServe.personal"),
    }))
    .filter(
      ({ request, target }) =>
        !search ||
        [
          request.server_name,
          request.server_id,
          target,
          request.requested_by,
          request.requested_by_email,
          request.reason,
        ].some((value) => value?.toLowerCase().includes(search)),
    );
  const stats = summary
    ? ([
        [t("mcpServers.selfServe.pending"), summary.pending_count],
        [t("mcpServers.selfServe.approved"), summary.approved_count],
        [t("mcpServers.selfServe.denied"), summary.denied_count],
        [t("mcpServers.selfServe.total"), summary.pending_count + summary.approved_count + summary.denied_count],
      ] as const)
    : [];
  return (
    <div className="space-y-4">
      {stats.length > 0 && (
        <dl className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          {stats.map(([label, number]) => (
            <div key={label} className="flex flex-col-reverse rounded-lg border bg-card px-4 py-3">
              <dt className="text-xs text-muted-foreground">{label}</dt>
              <dd className="text-2xl font-semibold">{number}</dd>
            </div>
          ))}
        </dl>
      )}
      <div className="flex flex-wrap items-end gap-4">
        <label className="grid gap-1.5 text-sm font-medium">
          {t("mcpServers.selfServe.searchRequests")}
          <Input
            type="search"
            value={request_search}
            onChange={(event) => void setFilters({ request_search: event.target.value })}
          />
        </label>
        <label className="grid gap-1.5 text-sm font-medium">
          {t("mcpServers.selfServe.status")}
          <select
            className="h-9 rounded-md border bg-background px-3 text-sm"
            value={request_status}
            onChange={(event) =>
              void setFilters({ request_status: STATUSES.find((status) => status === event.target.value) ?? "all" })
            }
          >
            {STATUSES.map((status) => (
              <option key={status} value={status}>
                {t(`mcpServers.selfServe.${status}`)}
              </option>
            ))}
          </select>
        </label>
      </div>
      {requests.isPending && (
        <p role="status" className="text-sm text-muted-foreground">
          {t("mcpServers.selfServe.loading")}
        </p>
      )}
      {requests.isError && (
        <p role="alert" className="text-sm text-destructive">
          {t("mcpServers.selfServe.loadError")}
        </p>
      )}
      {summary && cards.length === 0 && (
        <p className="text-sm text-muted-foreground">{t("mcpServers.selfServe.emptyRequests")}</p>
      )}
      <div className="grid gap-4 md:grid-cols-2">
        {cards.map(({ request, target }) => (
          <RequestCard
            key={request.request_id}
            request={request}
            target={target}
            onReview={(action) => setReview({ request, decision: action, target })}
          />
        ))}
      </div>
      {review && (
        <MCPAccessNotesDialog
          title={t(`mcpServers.selfServe.${review.decision}`)}
          description={t(
            review.decision === "approve" ? "mcpServers.selfServe.approvePrompt" : "mcpServers.selfServe.denyPrompt",
            {
              server: review.request.server_name || review.request.server_id,
              target: review.target,
            },
          )}
          notesLabel={t("mcpServers.selfServe.reviewNotes")}
          submitLabel={t(`mcpServers.selfServe.${review.decision}`)}
          saving={decision.isPending}
          destructive={review.decision === "deny"}
          onClose={() => setReview(null)}
          onSubmit={(notes) => decision.mutate({ selected: review, notes })}
        />
      )}
    </div>
  );
}
