"use client";

import { useCallback, useRef, useState } from "react";

import { Alert } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";

import { AgentProposalForm } from "./AgentProposalForm";
import type {
  AgentChangeSubmitterApi,
  AgentProposal,
  AuthorAction,
  AuthorCommand,
  MyAgentChange,
} from "./submitterApi";
import { useRequestRead } from "./useRequestRead";

type Page = { name: "list" } | { name: "new" } | { name: "detail"; id: string };

export function AgentChangeSubmitterView({ api }: { api: AgentChangeSubmitterApi }) {
  const [page, setPage] = useState<Page>({ name: "list" });
  const back = () => setPage({ name: "list" });
  const open = (id: string) => setPage({ name: "detail", id });
  const submission = useAgentSubmission(api, open);

  return (
    <section className="space-y-4" aria-label="My requests">
      <h1 className="text-2xl font-semibold">My requests</h1>
      {page.name === "list" && (
        <>
          <Button onClick={() => setPage({ name: "new" })}>
            {submission.status === "unknown" ? "Resume submission" : "New agent request"}
          </Button>
          <MyRequests api={api} onOpen={open} />
        </>
      )}
      {page.name === "new" && <SubmitProposal submission={submission} onBack={back} />}
      {page.name === "detail" && <ReadMyRequest api={api} id={page.id} onBack={back} />}
    </section>
  );
}

function MyRequests({ api, onOpen }: { api: AgentChangeSubmitterApi; onOpen: (id: string) => void }) {
  const [cursors, setCursors] = useState<readonly (string | null)[]>([null]);
  const cursor = cursors.at(-1) ?? null;
  const load = useCallback((signal: AbortSignal) => api.listMine(cursor, signal), [api, cursor]);
  const [page, reload] = useRequestRead(load);
  if (page.status === "loading") return <p role="status">Loading your requests…</p>;
  if (page.status === "error") return <ReloadError message="Could not load your requests." onReload={reload} />;

  const { requests, nextCursor } = page.value;
  return (
    <>
      {requests.length === 0 ? (
        <p>No agent requests submitted.</p>
      ) : (
        <ul className="divide-y rounded-md border">
          {requests.map(({ id, agentName, operation, status, revision }) => (
            <li key={id} className="flex flex-wrap items-center gap-3 p-2">
              <Button variant="link" onClick={() => onOpen(id)}>
                {agentName}
              </Button>
              <span>
                {operation} · Revision {revision} · {status}
              </span>
            </li>
          ))}
        </ul>
      )}
      <div className="flex gap-2">
        {cursors.length > 1 && (
          <Button variant="outline" onClick={() => setCursors(cursors.slice(0, -1))}>
            Previous page
          </Button>
        )}
        {nextCursor !== null && (
          <Button variant="outline" onClick={() => setCursors([...cursors, nextCursor])}>
            Next page
          </Button>
        )}
      </div>
    </>
  );
}

type SubmissionCommand = Parameters<AgentChangeSubmitterApi["submit"]>[0];
type Sending = "submitting" | "retrying";

function useAgentSubmission(api: AgentChangeSubmitterApi, onSubmitted: (id: string) => void) {
  const awaitingConfirmation = useRef<SubmissionCommand | null>(null);
  const running = useRef(false);
  const [status, setStatus] = useState<"idle" | Sending | "invalid" | "unknown">("idle");

  async function send(command: SubmissionCommand, phase: Sending) {
    if (running.current) return;
    running.current = true;
    setStatus(phase);
    try {
      const result = await api.submit(command);
      awaitingConfirmation.current = null;
      if (result.status === "submitted") {
        setStatus("idle");
        onSubmitted(result.id);
      } else {
        setStatus("invalid");
      }
    } catch {
      setStatus("unknown");
    } finally {
      running.current = false;
    }
  }

  function start(proposal: AgentProposal) {
    if (awaitingConfirmation.current !== null) return;
    const command = { proposal, idempotencyKey: crypto.randomUUID() };
    awaitingConfirmation.current = command;
    void send(command, "submitting");
  }

  function retry() {
    const command = awaitingConfirmation.current;
    if (command !== null) void send(command, "retrying");
  }

  return { status, start, retry };
}

function SubmitProposal({
  submission: { status, start, retry },
  onBack,
}: {
  submission: ReturnType<typeof useAgentSubmission>;
  onBack: () => void;
}) {
  const saving = status === "submitting" || status === "retrying";
  const recovering = status === "unknown" || status === "retrying";
  return (
    <div className="space-y-3">
      <Button variant="outline" disabled={saving} onClick={onBack}>
        Back to My requests
      </Button>
      <h2 className="text-xl font-semibold">New agent request</h2>
      {!recovering && <AgentProposalForm disabled={saving} onSubmit={start} />}
      {saving && <p role="status">Submitting request…</p>}
      {status === "invalid" && <Alert variant="destructive">Check the proposal and try again.</Alert>}
      {status === "unknown" && (
        <Alert variant="destructive">
          <p>Could not confirm the submission. Retry the same request or check My requests.</p>
          <Button className="w-fit" variant="outline" onClick={retry}>
            Retry submission
          </Button>
        </Alert>
      )}
    </div>
  );
}

function ReadMyRequest({ api, id, onBack }: { api: AgentChangeSubmitterApi; id: string; onBack: () => void }) {
  const load = useCallback((signal: AbortSignal) => api.readMine(id, signal), [api, id]);
  const [read, reload] = useRequestRead(load);
  if (read.status === "loading") return <p role="status">Loading your request…</p>;
  if (read.status === "error") {
    return (
      <>
        <Button variant="outline" onClick={onBack}>
          Back to My requests
        </Button>
        <ReloadError message="Could not load your request." onReload={reload} />
      </>
    );
  }
  return <MyRequest request={read.value} api={api} onBack={onBack} onReload={reload} />;
}

function MyRequest({
  request,
  api,
  onBack,
  onReload,
}: {
  request: MyAgentChange;
  api: AgentChangeSubmitterApi;
  onBack: () => void;
  onReload: () => void;
}) {
  const commandSent = useRef(false);
  const [status, setStatus] = useState<"idle" | "saving" | "conflict" | "unknown">("idle");
  const [editing, setEditing] = useState(false);
  const canRevise = request.status === "Pending" && request.proposal.kind !== "retire";

  async function change(action: AuthorAction) {
    if (commandSent.current) return;
    commandSent.current = true;
    setStatus("saving");
    const command: AuthorCommand = { ...action, id: request.id, expectedRevision: request.revision };
    try {
      const result = await api.change(command);
      if (result === "recorded") onReload();
      else setStatus("conflict");
    } catch {
      setStatus("unknown");
    }
  }

  return (
    <article className="space-y-3">
      <Button variant="outline" disabled={status === "saving"} onClick={onBack}>
        Back to My requests
      </Button>
      <h2 className="text-xl font-semibold">{request.agentName}</h2>
      <p>
        {request.operation} · Revision {request.revision} · {request.status}
      </p>
      {request.status === "Rejected" && request.rejectionNote !== null && (
        <p className="wrap-anywhere">Rejection note: {request.rejectionNote}</p>
      )}
      {status === "idle" && (
        <div className="space-y-2">
          {canRevise && !editing && (
            <Button variant="outline" onClick={() => setEditing(true)}>
              Revise
            </Button>
          )}
          {request.status === "Stale" && (
            <>
              <p>The agent changed after submission. Rebasing opens a new revision for review.</p>
              <Button variant="outline" onClick={() => void change({ kind: "rebase" })}>
                Rebase request
              </Button>
            </>
          )}
          {(request.status === "Pending" || request.status === "Stale") && (
            <Button variant="outline" onClick={() => void change({ kind: "withdraw" })}>
              Withdraw request
            </Button>
          )}
        </div>
      )}
      {editing && (
        <AgentProposalForm
          initial={request.proposal}
          disabled={status !== "idle"}
          onSubmit={(proposal) => void change({ kind: "revise", proposal })}
        />
      )}
      {status === "saving" && <p role="status">Updating request…</p>}
      {status === "conflict" && (
        <ReloadError message="This request changed. Reload to see the current version." onReload={onReload} />
      )}
      {status === "unknown" && (
        <ReloadError message="Could not confirm the update. Reload to check what was recorded." onReload={onReload} />
      )}
    </article>
  );
}

function ReloadError({ message, onReload }: { message: string; onReload: () => void }) {
  return (
    <Alert variant="destructive">
      <p>{message}</p>
      <Button className="w-fit" variant="outline" onClick={onReload}>
        Reload
      </Button>
    </Alert>
  );
}
