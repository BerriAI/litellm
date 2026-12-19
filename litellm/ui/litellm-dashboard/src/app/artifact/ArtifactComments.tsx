"use client";

import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Check, RotateCcw, Sparkles, Trash2, X } from "lucide-react";
import { useEffect, useRef, useState, type FormEvent } from "react";
import { useTranslation } from "react-i18next";

import {
  addArtifactComment,
  ArtifactComment,
  CommentAnchor,
  deleteArtifactComment,
  NewComment,
  resolveArtifactComment,
} from "@/app/(dashboard)/artifacts/api";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { displayTimestamp } from "@/i18n/displayDate";
import { cn } from "@/lib/cva.config";
import { toast } from "@/lib/toast";
import {
  agentPrompt,
  authorColor,
  authorName,
  commentThreads,
  initials,
  MAX_COMMENT_CHARACTERS,
  MAX_QUOTE_CHARACTERS,
  unicodeLength,
  type CommentThread,
} from "./commentThreads";

export const commentsQueryKey = (scope: string, artifactId: string) =>
  ["artifact-comments", scope, artifactId] as const;

export function AuthorAvatar({ userId, name, className }: { userId: string; name: string; className?: string }) {
  return (
    <span
      aria-hidden
      title={name}
      className={cn(
        "flex size-6 flex-none items-center justify-center rounded-full text-[10px] font-semibold text-white ring-2 ring-background",
        className,
      )}
      style={{ backgroundColor: authorColor(userId) }}
    >
      {initials(name)}
    </span>
  );
}

function Composer({
  placeholder,
  submitLabel,
  autoFocus,
  focusKey,
  pending,
  quoteTooLong = false,
  onSubmit,
  onCancel,
}: {
  placeholder: string;
  submitLabel: string;
  autoFocus?: boolean;
  focusKey?: string;
  pending: boolean;
  quoteTooLong?: boolean;
  onSubmit: (body: string) => Promise<unknown>;
  onCancel?: () => void;
}) {
  const { t } = useTranslation();
  const [body, setBody] = useState("");
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  useEffect(() => {
    if (focusKey) textareaRef.current?.focus();
  }, [focusKey]);
  const trimmedLength = unicodeLength(body.trim());
  const bodyTooLong = trimmedLength > MAX_COMMENT_CHARACTERS;
  const invalid = bodyTooLong || quoteTooLong;
  const blocked = pending || !trimmedLength || invalid;
  async function submit(event: FormEvent) {
    event.preventDefault();
    if (blocked) return;
    try {
      await onSubmit(body);
      setBody("");
    } catch {
      return;
    }
  }
  return (
    <form className="flex flex-col gap-2" onSubmit={(event) => void submit(event)}>
      <Textarea
        ref={textareaRef}
        value={body}
        autoFocus={autoFocus}
        placeholder={placeholder}
        aria-label={placeholder}
        aria-invalid={bodyTooLong || quoteTooLong || undefined}
        className="min-h-14 text-sm"
        onChange={(event) => setBody(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) void submit(event);
          if (event.key === "Escape") onCancel?.();
        }}
      />
      {(quoteTooLong || bodyTooLong) && (
        <p role="alert" className="text-xs text-destructive">
          {quoteTooLong
            ? t("artifacts.comments.quoteTooLong", { max: MAX_QUOTE_CHARACTERS })
            : t("artifacts.comments.tooLong", { count: trimmedLength, max: MAX_COMMENT_CHARACTERS })}
        </p>
      )}
      <div className="flex justify-end gap-2">
        {onCancel && (
          <Button type="button" variant="ghost" size="xs" onClick={onCancel}>
            {t("artifacts.comments.cancel")}
          </Button>
        )}
        <Button type="submit" size="xs" disabled={blocked}>
          {submitLabel}
        </Button>
      </div>
    </form>
  );
}

function CommentBody({ comment }: { comment: ArtifactComment }) {
  const name = authorName(comment);
  return (
    <div className="flex gap-2">
      <AuthorAvatar userId={comment.author_user_id} name={name} />
      <div className="min-w-0 flex-1">
        <div className="flex items-baseline gap-2">
          <span className="truncate text-xs font-medium text-foreground">{name}</span>
          <time className="flex-none text-[11px] text-muted-foreground" dateTime={comment.created_at}>
            {displayTimestamp(new Date(comment.created_at))}
          </time>
        </div>
        <p className="whitespace-pre-wrap break-words text-sm text-foreground">{comment.body}</p>
      </div>
    </div>
  );
}

function Thread({
  thread,
  fingerprint,
  pending,
  onReply,
  onResolve,
  onDelete,
  onJump,
}: {
  thread: CommentThread;
  fingerprint: string;
  pending: boolean;
  onReply: (body: string) => Promise<unknown>;
  onResolve: (resolved: boolean) => void;
  onDelete: (commentId: string) => void;
  onJump: (anchor: CommentAnchor) => void;
}) {
  const { t } = useTranslation();
  const [replying, setReplying] = useState(false);
  const { first, replies } = thread;
  const anchor = first.anchor;
  return (
    <li
      aria-label={t("artifacts.comments.threadBy", { name: authorName(first) })}
      className={cn(
        "flex flex-col gap-3 rounded-lg border bg-background p-3 shadow-xs",
        first.resolved && "opacity-70",
      )}
    >
      {anchor && (
        <button
          type="button"
          className="border-l-2 border-amber-400 bg-amber-50 px-2 py-1 text-left text-xs text-muted-foreground hover:bg-amber-100 dark:bg-amber-950/40"
          onClick={() => onJump(anchor)}
        >
          <span className="line-clamp-3">“{anchor.quote}”</span>
          {anchor.content_hash !== fingerprint && (
            <span className="mt-1 block text-[11px] italic">{t("artifacts.comments.quoteChanged")}</span>
          )}
        </button>
      )}
      <CommentBody comment={first} />
      {replies.map((reply) => (
        <div key={reply.comment_id} className="group flex items-start gap-1 pl-4">
          <div className="min-w-0 flex-1">
            <CommentBody comment={reply} />
          </div>
          {reply.can_delete && (
            <Button
              variant="ghost"
              size="icon-xs"
              aria-label={t("artifacts.comments.delete")}
              onClick={() => onDelete(reply.comment_id)}
            >
              <Trash2 />
            </Button>
          )}
        </div>
      ))}
      {replying ? (
        <Composer
          autoFocus
          pending={pending}
          placeholder={t("artifacts.comments.replyPlaceholder")}
          submitLabel={t("artifacts.comments.reply")}
          onSubmit={async (body) => {
            await onReply(body);
            setReplying(false);
          }}
          onCancel={() => setReplying(false)}
        />
      ) : (
        <div className="flex items-center gap-1">
          <Button variant="ghost" size="xs" onClick={() => setReplying(true)}>
            {t("artifacts.comments.reply")}
          </Button>
          <Button variant="ghost" size="xs" onClick={() => onResolve(!first.resolved)}>
            {first.resolved ? <RotateCcw /> : <Check />}
            {first.resolved ? t("artifacts.comments.reopen") : t("artifacts.comments.resolve")}
          </Button>
          {first.can_delete && (
            <Button
              variant="ghost"
              size="icon-xs"
              className="ml-auto"
              aria-label={t("artifacts.comments.delete")}
              onClick={() => onDelete(first.comment_id)}
            >
              <Trash2 />
            </Button>
          )}
        </div>
      )}
    </li>
  );
}

export function ArtifactComments({
  artifactId,
  scope,
  fingerprint,
  comments,
  loadError = false,
  draftAnchor,
  canAnchor,
  className,
  onDraftDone,
  onJump,
  onClose,
}: {
  artifactId: string;
  scope: string;
  fingerprint: string;
  comments: ArtifactComment[];
  loadError?: boolean;
  draftAnchor?: CommentAnchor;
  canAnchor: boolean;
  className?: string;
  onDraftDone: () => void;
  onJump: (anchor: CommentAnchor) => void;
  onClose: () => void;
}) {
  const { t } = useTranslation();
  const queryClient = useQueryClient();
  const [showResolved, setShowResolved] = useState(false);
  const refresh = () => queryClient.invalidateQueries({ queryKey: commentsQueryKey(scope, artifactId) });
  const quoteTooLong = unicodeLength(draftAnchor?.quote ?? "") > MAX_QUOTE_CHARACTERS;
  const onError = (error: Error) => toast.error(t("artifacts.comments.failed", { error: error.message }));
  const add = useMutation({
    mutationFn: (comment: NewComment) => addArtifactComment(artifactId, comment),
    onSuccess: refresh,
    onError,
  });
  const resolve = useMutation({
    mutationFn: ({ commentId, resolved }: { commentId: string; resolved: boolean }) =>
      resolveArtifactComment(artifactId, commentId, resolved),
    onSuccess: refresh,
    onError,
  });
  const remove = useMutation({
    mutationFn: (commentId: string) => deleteArtifactComment(artifactId, commentId),
    onSuccess: refresh,
    onError,
  });
  const threads = commentThreads(comments, showResolved);
  const resolvedCount = commentThreads(comments, true).length - commentThreads(comments, false).length;

  async function askAgent() {
    try {
      await navigator.clipboard.writeText(agentPrompt(window.location.href.split("#")[0]));
      toast.success(t("artifacts.comments.agentPromptCopied"));
    } catch {
      toast.info(agentPrompt(window.location.href.split("#")[0]));
    }
  }

  return (
    <aside
      aria-label={t("artifacts.comments.panelTitle")}
      className={cn("flex w-[22rem] max-w-full flex-col border-l bg-muted/40", className)}
    >
      <div className="flex items-center gap-2 border-b bg-background px-3 py-2">
        <h2 className="text-sm font-semibold text-foreground">{t("artifacts.comments.panelTitle")}</h2>
        <Button
          variant="ghost"
          size="icon-xs"
          className="ml-auto"
          aria-label={t("artifacts.comments.close")}
          onClick={onClose}
        >
          <X />
        </Button>
      </div>
      <div className="flex flex-col gap-2 border-b bg-background p-3">
        {draftAnchor && (
          <div className="flex items-start gap-1 border-l-2 border-amber-400 bg-amber-50 px-2 py-1 text-xs text-muted-foreground dark:bg-amber-950/40">
            <span className="line-clamp-3 flex-1">“{draftAnchor.quote}”</span>
            <Button
              variant="ghost"
              size="icon-xs"
              aria-label={t("artifacts.comments.clearQuote")}
              onClick={onDraftDone}
            >
              <X />
            </Button>
          </div>
        )}
        <Composer
          focusKey={draftAnchor ? `${draftAnchor.start}-${draftAnchor.end}` : undefined}
          pending={add.isPending}
          quoteTooLong={quoteTooLong}
          placeholder={draftAnchor ? t("artifacts.comments.placeholderQuote") : t("artifacts.comments.placeholder")}
          submitLabel={t("artifacts.comments.submit")}
          onSubmit={async (body) => {
            await add.mutateAsync({ body, anchor: draftAnchor ?? null });
            onDraftDone();
          }}
        />
      </div>
      <ul className="flex min-h-0 flex-1 flex-col gap-3 overflow-y-auto p-3">
        {loadError && threads.length === 0 && (
          <li role="alert" className="px-2 py-6 text-center text-sm text-destructive">
            {t("artifacts.comments.loadFailed")}
          </li>
        )}
        {!loadError && threads.length === 0 && (
          <li className="px-2 py-6 text-center text-sm text-muted-foreground">
            {canAnchor ? t("artifacts.comments.empty") : t("artifacts.comments.emptyPage")}
          </li>
        )}
        {threads.map((thread) => (
          <Thread
            key={thread.first.comment_id}
            thread={thread}
            fingerprint={fingerprint}
            pending={add.isPending}
            onReply={(body) => add.mutateAsync({ body, parent_id: thread.first.comment_id })}
            onResolve={(resolved) => resolve.mutate({ commentId: thread.first.comment_id, resolved })}
            onDelete={(commentId) => remove.mutate(commentId)}
            onJump={onJump}
          />
        ))}
      </ul>
      <div className="flex items-center gap-2 border-t bg-background px-3 py-2">
        {resolvedCount > 0 && (
          <Button variant="ghost" size="xs" onClick={() => setShowResolved((current) => !current)}>
            {showResolved
              ? t("artifacts.comments.hideResolved")
              : t("artifacts.comments.showResolved", { count: resolvedCount })}
          </Button>
        )}
        <Button size="xs" className="ml-auto" onClick={() => void askAgent()}>
          <Sparkles />
          {t("artifacts.comments.askAgent")}
        </Button>
      </div>
    </aside>
  );
}
