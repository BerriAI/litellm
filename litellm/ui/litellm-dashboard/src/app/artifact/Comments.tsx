"use client";

import { useMutation, useQuery } from "@tanstack/react-query";
import { Check, MessageSquarePlus, RotateCcw, X } from "lucide-react";
import { useEffect, useState, useMemo } from "react";
import { useTranslation } from "react-i18next";

import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { backgroundFetchClient, fetchClient } from "@/lib/http/api";
import type { components } from "@/lib/http/schema";
import { passageRange } from "./passage";

type Comment = components["schemas"]["ArtifactComment"];
type Draft = components["schemas"]["ArtifactCommentInput"];
type Change = Draft | { comment_id: string; resolved: boolean };
const route = "/artifact/{artifact_id}/comments";
const highlight = "artifact-comments";
const timestamp: Intl.DateTimeFormatOptions = { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" };

async function loadComments(artifact_id: string, signal: AbortSignal) {
  const rows: Comment[] = [];
  while (!signal.aborted) {
    const { data } = await backgroundFetchClient.GET(route, {
      params: { path: { artifact_id }, query: { offset: rows.length } },
      signal,
    });
    if (!data?.length) break;
    rows.push(...data);
    if (data.length < 100) break;
  }
  return rows;
}

function Author({ comment }: { comment: Comment }) {
  const { t, i18n } = useTranslation();
  const name = comment.author || t("artifacts.comments.deleted");
  return (
    <div className="flex items-center gap-2">
      <span aria-hidden className="grid size-6 shrink-0 place-items-center rounded-full bg-muted text-xs font-medium">
        {name.slice(0, 1).toUpperCase()}
      </span>
      <strong className="truncate text-sm font-medium" title={name}>
        {name}
      </strong>
      <time className="shrink-0 text-xs text-muted-foreground" dateTime={comment.created_at}>
        {new Date(comment.created_at).toLocaleString(i18n.language, timestamp)}
      </time>
    </div>
  );
}

function usePassages(article: HTMLElement | null, fingerprint: string, rows: Comment[] = [], draft?: string | null) {
  const ranges = useMemo(() => {
    const result = new Map<string, Range>();
    if (!article) return result;
    for (const { passage } of [...rows, { passage: draft }]) {
      if (!passage || result.has(passage)) continue;
      const range = passageRange(article, passage, fingerprint);
      if (range && range !== "stale") result.set(passage, range);
    }
    return result;
  }, [article, fingerprint, rows, draft]);
  useEffect(() => {
    if (!window.CSS?.highlights || typeof Highlight === "undefined") return;
    const marks = new Highlight();
    for (const { passage, resolved } of [...rows, { passage: draft, resolved: false }]) {
      const range = passage && ranges.get(passage);
      if (!resolved && range) marks.add(range);
    }
    CSS.highlights.set(highlight, marks);
    return () => {
      CSS.highlights.delete(highlight);
    };
  }, [ranges, rows, draft]);
  return ranges;
}

function groupReplies(rows: Comment[]) {
  const replies = new Map<string, Comment[]>();
  for (const row of rows) {
    if (!row.parent_id) continue;
    if (!replies.has(row.parent_id)) replies.set(row.parent_id, []);
    replies.get(row.parent_id)?.push(row);
  }
  return replies;
}

export function Comments({
  id,
  fingerprint,
  discussion,
  scope,
  close,
}: {
  id: string;
  fingerprint: string;
  discussion: { selection: string; article: HTMLElement | null };
  scope: string;
  close: () => void;
}) {
  const { t } = useTranslation();
  const [resolved, setResolved] = useState(false);
  const [previous, setPrevious] = useState(discussion);
  const [draft, setDraft] = useState<Draft>({ body: "", passage: discussion.selection || null });
  // Selecting the same passage again starts a new comment, even from the Resolved tab.
  if (previous !== discussion) {
    setPrevious(discussion);
    setResolved(false);
    setDraft({ body: draft.body, passage: discussion.selection });
  }
  const queryOptions = {
    queryKey: ["artifact-comments", scope, id],
    queryFn: ({ signal }: { signal: AbortSignal }) => loadComments(id, signal),
    retry: false,
    gcTime: 0,
  };
  const query = useQuery(queryOptions);
  const { mutate, isPending } = useMutation({
    mutationFn: async (change: Change) => {
      if ("comment_id" in change) {
        await fetchClient.PATCH("/artifact/{artifact_id}/comments/{comment_id}", {
          params: { path: { artifact_id: id, comment_id: change.comment_id } },
          body: { resolved: change.resolved },
        });
      } else {
        await fetchClient.POST(route, { params: { path: { artifact_id: id } }, body: change });
      }
    },
    onSuccess: async (_, change) => {
      await query.refetch();
      if ("comment_id" in change) setResolved(change.resolved);
      else setDraft({ body: "" });
    },
    onError: () => void query.refetch(),
  });

  const rows = query.data ?? [];
  const replies = groupReplies(rows);
  const threads = rows.filter((row) => !row.parent_id && row.resolved === resolved).reverse();
  const quotes = usePassages(discussion.article, fingerprint, query.data, draft.passage);
  function quote(fragment: string) {
    const text = quotes.get(fragment)?.toString();
    if (!text) return <p className="text-xs text-muted-foreground">{t("artifacts.comments.stale")}</p>;
    return (
      <button
        type="button"
        className="line-clamp-3 w-full cursor-pointer border-s-2 border-amber-400 ps-3 text-start text-sm text-muted-foreground hover:text-foreground"
        onClick={() => {
          if (window.location.hash === fragment) window.dispatchEvent(new HashChangeEvent("hashchange"));
          else window.location.hash = fragment;
          if (window.matchMedia("(max-width: 767px)").matches) close();
        }}
      >
        {text}
      </button>
    );
  }
  const reply = threads.some((row) => row.comment_id === draft.parent_id);
  const showEmpty = !threads.length && (resolved || !draft.passage);
  const composer = (
    <Composer
      draft={draft}
      setDraft={setDraft}
      reply={reply}
      isPending={isPending}
      quote={quote}
      hasThreads={threads.length > 0}
      mutate={mutate}
    />
  );
  return (
    <aside
      aria-label={t("artifacts.comments.title")}
      className="fixed inset-y-0 end-0 z-floating flex w-full flex-col border-s bg-background text-foreground md:w-96"
    >
      <header className="flex h-12 shrink-0 items-center justify-between border-b px-5">
        <h2 className="text-sm font-semibold">{t("artifacts.comments.title")}</h2>
        <Button variant="ghost" size="icon-sm" aria-label={t("artifacts.comments.close")} onClick={close}>
          <X />
        </Button>
      </header>
      {query.isError && (
        <button className="p-5 text-sm" onClick={() => void query.refetch()}>
          {t("artifacts.comments.error")}
        </button>
      )}
      {query.isPending && (
        <p role="status" className="p-5 text-sm">
          {t("artifacts.comments.loading")}
        </p>
      )}
      {query.isSuccess && (
        <>
          <div className="flex gap-5 border-b px-5">
            {[false, true].map((value) => (
              <button
                key={String(value)}
                aria-pressed={resolved === value}
                disabled={isPending}
                onClick={() => setResolved(value)}
                className="cursor-pointer border-b-2 border-transparent py-3 text-sm text-muted-foreground aria-pressed:border-foreground aria-pressed:font-medium aria-pressed:text-foreground"
              >
                {t(value ? "artifacts.comments.resolved" : "artifacts.comments.open")}{" "}
                {rows.filter((row) => !row.parent_id && row.resolved === value).length}
              </button>
            ))}
          </div>
          <div className="min-h-0 flex-1 divide-y overflow-auto">
            {!resolved && !reply && <div className="p-5">{composer}</div>}
            {showEmpty && (
              <p className="px-5 py-8 text-center text-sm text-muted-foreground">
                {t(resolved ? "artifacts.comments.noResolved" : "artifacts.comments.empty")}
              </p>
            )}
            {threads.map((root) => (
              <section key={root.comment_id} className="space-y-3 p-5 text-sm [overflow-wrap:anywhere]">
                {root.passage && quote(root.passage)}
                {[root, ...(replies.get(root.comment_id) ?? [])].map((row) => (
                  <div key={row.comment_id} className={row.parent_id ? "ms-3 border-s ps-4" : ""}>
                    <Author comment={row} />
                    <p className="mt-1.5 whitespace-pre-wrap">{row.body}</p>
                  </div>
                ))}
                {!resolved && draft.parent_id === root.comment_id ? (
                  composer
                ) : (
                  <div className="-ms-2 flex gap-1">
                    {!resolved && (
                      <Button
                        variant="ghost"
                        size="xs"
                        disabled={isPending || !!draft.body.trim()}
                        onClick={() => setDraft({ parent_id: root.comment_id, body: "" })}
                      >
                        <MessageSquarePlus />
                        {t("artifacts.comments.reply")}
                      </Button>
                    )}
                    {root.can_resolve && (
                      <Button
                        variant="ghost"
                        size="xs"
                        disabled={isPending}
                        onClick={() => mutate({ comment_id: root.comment_id, resolved: !resolved })}
                      >
                        {resolved ? <RotateCcw /> : <Check />}
                        {t(resolved ? "artifacts.comments.reopen" : "artifacts.comments.resolve")}
                      </Button>
                    )}
                  </div>
                )}
              </section>
            ))}
          </div>
        </>
      )}
    </aside>
  );
}

function Composer({
  draft,
  setDraft,
  reply,
  isPending,
  quote,
  hasThreads,
  mutate,
}: {
  draft: Draft;
  setDraft: (value: Draft) => void;
  reply: boolean;
  isPending: boolean;
  quote: (fragment: string) => React.ReactNode;
  hasThreads: boolean;
  mutate: (value: Draft) => void;
}) {
  const { t } = useTranslation();
  const canCancel = draft.parent_id || draft.passage || draft.body;
  const compact = !canCancel && hasThreads;
  const lostThread = Boolean(draft.parent_id && !reply);
  const label = t(reply ? "artifacts.comments.reply" : "artifacts.comments.comment");
  return (
    <form
      className="space-y-3"
      onSubmit={(event) => {
        event.preventDefault();
        if (!isPending && !lostThread && draft.body.trim()) mutate({ ...draft, body: draft.body.trim() });
      }}
    >
      {draft.passage && quote(draft.passage)}
      {lostThread && <p role="alert">{t("artifacts.comments.unavailable")}</p>}
      <Textarea
        autoFocus={reply || Boolean(draft.passage)}
        aria-label={label}
        maxLength={4000}
        className={compact ? "min-h-9 resize-none" : "max-h-48 resize-none"}
        disabled={isPending}
        value={draft.body}
        placeholder={t(reply ? "artifacts.comments.writeReply" : "artifacts.comments.write")}
        onChange={(event) => setDraft({ ...draft, body: event.target.value })}
      />
      <div className={compact ? "hidden" : "flex justify-end gap-2"}>
        {canCancel && (
          <Button size="sm" variant="ghost" disabled={isPending} type="button" onClick={() => setDraft({ body: "" })}>
            {t("artifacts.shareDialog.cancel")}
          </Button>
        )}
        <Button type="submit" size="sm" disabled={isPending || lostThread || !draft.body.trim()}>
          {label}
        </Button>
      </div>
    </form>
  );
}
