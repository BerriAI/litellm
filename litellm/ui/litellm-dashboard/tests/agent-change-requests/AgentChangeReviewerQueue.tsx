"use client";

import { formatDistanceToNow } from "date-fns";
import { useCallback, useId, useRef, useState } from "react";

import { Alert } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Textarea } from "@/components/ui/textarea";

import type { AgentChangeReviewerApi, ReviewedAgentChange } from "./reviewerApi";
import { useRequestRead } from "./useRequestRead";

export function AgentChangeReviewerQueue({ api }: { api: AgentChangeReviewerApi }) {
  const [requestId, setRequestId] = useState<string | null>(null);
  return (
    <section className="space-y-4" aria-label="Agent review queue">
      <h1 className="text-2xl font-semibold">Agent review queue</h1>
      {requestId === null ? (
        <PendingRequests api={api} onOpen={setRequestId} />
      ) : (
        <ReviewRequest api={api} requestId={requestId} onBack={() => setRequestId(null)} />
      )}
    </section>
  );
}

function PendingRequests({ api, onOpen }: { api: AgentChangeReviewerApi; onOpen: (id: string) => void }) {
  const [previousCursors, setPreviousCursors] = useState<readonly (string | null)[]>([]);
  const [cursor, setCursor] = useState<string | null>(null);
  const load = useCallback((signal: AbortSignal) => api.listPending(cursor, signal), [api, cursor]);
  const [page, reload] = useRequestRead(load);
  if (page.status === "loading") return <p role="status">Loading the review queue…</p>;
  if (page.status === "error") {
    return <ReadError message="Could not load the review queue." onRetry={reload} />;
  }

  const { requests, nextCursor } = page.value;
  return (
    <>
      {requests.length === 0 ? (
        <p>No agent change requests to review.</p>
      ) : (
        <Table aria-label="Pending agent changes">
          <TableHeader>
            <TableRow>
              <TableHead>Agent</TableHead>
              <TableHead>Change</TableHead>
              <TableHead>Revision</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {requests.map(({ id, agentName, operation, revision }) => (
              <TableRow key={id}>
                <TableCell>
                  <Button variant="link" onClick={() => onOpen(id)}>
                    {agentName}
                  </Button>
                </TableCell>
                <TableCell>{operation}</TableCell>
                <TableCell>{revision}</TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      )}
      <div className="flex gap-2">
        {previousCursors.length > 0 && (
          <Button
            variant="outline"
            onClick={() => {
              setCursor(previousCursors.at(-1) ?? null);
              setPreviousCursors(previousCursors.slice(0, -1));
            }}
          >
            Previous page
          </Button>
        )}
        {nextCursor !== null && (
          <Button
            variant="outline"
            onClick={() => {
              setPreviousCursors([...previousCursors, cursor]);
              setCursor(nextCursor);
            }}
          >
            Next page
          </Button>
        )}
      </div>
    </>
  );
}

function ReviewRequest({
  api,
  requestId,
  onBack,
}: {
  api: AgentChangeReviewerApi;
  requestId: string;
  onBack: () => void;
}) {
  const load = useCallback((signal: AbortSignal) => api.readForReview(requestId, signal), [api, requestId]);
  const [review, reload] = useRequestRead(load);
  if (review.status === "loading") return <p role="status">Loading the review revision…</p>;
  if (review.status === "error") {
    return (
      <>
        <Button variant="outline" onClick={onBack}>
          Back to queue
        </Button>
        <ReadError message="Could not load the review revision." onRetry={reload} />
      </>
    );
  }

  return <RevisionReview api={api} review={review.value} onBack={onBack} onReload={reload} />;
}

function RevisionReview({
  api,
  review,
  onBack,
  onReload,
}: {
  api: AgentChangeReviewerApi;
  review: ReviewedAgentChange;
  onBack: () => void;
  onReload: () => void;
}) {
  const noteId = useId();
  const decisionSent = useRef(false);
  const [note, setNote] = useState("");
  const [decisionStatus, setDecisionStatus] = useState<"ready" | "saving" | "conflict" | "unknown">("ready");

  async function decide(decision: "approve" | "reject") {
    if (decisionSent.current) return;
    decisionSent.current = true;
    setDecisionStatus("saving");
    const command = { id: review.id, expectedRevision: review.revision, decision, note: note.trim() };
    try {
      const outcome = await api.decide(command);
      if (outcome === "recorded") onReload();
      else setDecisionStatus("conflict");
    } catch {
      setDecisionStatus("unknown");
    }
  }

  return (
    <article className="space-y-4">
      <Button variant="outline" disabled={decisionStatus === "saving"} onClick={onBack}>
        Back to queue
      </Button>
      <h2 className="text-xl font-semibold">{review.agentName}</h2>
      <p>
        {review.operation} · Revision {review.revision} · {review.status}
      </p>
      <section className="space-y-2" aria-label="Proposed agent settings">
        <h3 className="font-semibold">Proposed agent settings</h3>
        <dl>
          {review.spec.map(({ field, value }) => (
            <div key={field}>
              <dt className="font-medium">{field}</dt>
              <dd className="wrap-anywhere whitespace-pre-wrap">{value}</dd>
            </div>
          ))}
        </dl>
      </section>
      <section className="space-y-2" aria-label="Revision diff">
        <h3 className="font-semibold">Revision diff</h3>
        <Table aria-label="Revision diff">
          <TableHeader>
            <TableRow>
              <TableHead>Field</TableHead>
              <TableHead>Before</TableHead>
              <TableHead>After</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {review.diff.map(({ field, before, after }) => (
              <TableRow key={field}>
                <TableCell>{field}</TableCell>
                <TableCell className="wrap-anywhere whitespace-pre-wrap">{before ?? "Not set"}</TableCell>
                <TableCell className="wrap-anywhere whitespace-pre-wrap">{after ?? "Not set"}</TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
        {review.diff.length === 0 && <p>No settings changed.</p>}
      </section>
      <section aria-label="Checks">
        <h3 className="font-semibold">Checks</h3>
        {review.checks.length === 0 ? (
          <p>No checks recorded.</p>
        ) : (
          <ul>
            {review.checks.map(({ name, result, checkedAt }) => (
              <li key={name}>
                {name}: {result} ·{" "}
                {checkedAt === null ? (
                  "Not run"
                ) : (
                  <time dateTime={checkedAt} title={checkedAt}>
                    {formatDistanceToNow(checkedAt, { addSuffix: true })}
                  </time>
                )}
              </li>
            ))}
          </ul>
        )}
      </section>
      <section aria-label="Review policy">
        <h3 className="font-semibold">Review policy</h3>
        <p className="wrap-anywhere">{review.policyReason}</p>
      </section>
      {review.decisionNote !== null && <p>Decision note: {review.decisionNote}</p>}
      {review.status === "Pending" && review.canDecide && (
        <div className="space-y-2">
          <Label htmlFor={noteId}>Decision note</Label>
          <Textarea
            id={noteId}
            value={note}
            onChange={(event) => setNote(event.target.value)}
            disabled={decisionStatus !== "ready"}
          />
          <div className="flex gap-2">
            <Button disabled={decisionStatus !== "ready"} onClick={() => void decide("approve")}>
              Approve
            </Button>
            <Button
              variant="outline"
              disabled={decisionStatus !== "ready" || !note.trim()}
              onClick={() => void decide("reject")}
            >
              Reject
            </Button>
          </div>
        </div>
      )}
      {decisionStatus === "saving" && <p role="status">Recording decision…</p>}
      {decisionStatus === "conflict" && (
        <ReadError message="This request changed. Reload and review it before deciding." onRetry={onReload} />
      )}
      {decisionStatus === "unknown" && (
        <ReadError message="Could not confirm the decision. Reload to check what was recorded." onRetry={onReload} />
      )}
    </article>
  );
}

function ReadError({ message, onRetry }: { message: string; onRetry: () => void }) {
  return (
    <Alert variant="destructive">
      <p>{message}</p>
      <Button className="w-fit" variant="outline" onClick={onRetry}>
        Reload
      </Button>
    </Alert>
  );
}
