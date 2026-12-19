"use client";

import { useQuery } from "@tanstack/react-query";
import { MessageSquare } from "lucide-react";
import { useCallback, useMemo, useState } from "react";
import { useTranslation } from "react-i18next";

import { CommentAnchor, fetchArtifactComments, OpenedArtifact } from "@/app/(dashboard)/artifacts/api";
import { Button } from "@/components/ui/button";
import { useAuth } from "@/contexts/AuthContext";
import { getLocalStorageItem, setLocalStorageItem } from "@/utils/localStorageUtils";
import { AuthorAvatar, commentsQueryKey } from "./ArtifactComments";
import { authorName, commentedPassages, openThreadCount } from "./commentThreads";
import type { SelectedPassage } from "./MarkdownReader";
import { passageHash } from "./passage";

const COMMENT_SYNC_MS = 4000;
const COACH_DISMISSED_KEY = "litellm-artifact-comments-coach-dismissed";
const MAX_AVATARS = 4;

function coachDismissed(): boolean {
  return typeof window === "undefined" || getLocalStorageItem(COACH_DISMISSED_KEY) === "1";
}

function revealPassage(anchor: CommentAnchor) {
  const hash = passageHash(anchor.content_hash, anchor);
  if (window.location.hash === hash) window.dispatchEvent(new HashChangeEvent("hashchange"));
  else window.location.hash = hash;
}

export function useArtifactComments(artifact: OpenedArtifact, signedIn: boolean, scope: string) {
  const { userID } = useAuth();
  const polling = {
    queryKey: commentsQueryKey(scope, artifact.artifact_id),
    queryFn: () => fetchArtifactComments(artifact.artifact_id),
    enabled: signedIn,
    refetchInterval: COMMENT_SYNC_MS,
  };
  const query = useQuery(polling);
  const comments = useMemo(() => query.data ?? [], [query.data]);
  const [open, setOpen] = useState(false);
  const [draftAnchor, setDraftAnchor] = useState<CommentAnchor>();
  const [dismissed, setDismissed] = useState(coachDismissed);
  const dismissCoach = useCallback(() => {
    setLocalStorageItem(COACH_DISMISSED_KEY, "1");
    setDismissed(true);
  }, []);
  const openPanel = useCallback(() => {
    dismissCoach();
    setOpen(true);
  }, [dismissCoach]);
  const fingerprint = artifact.content_hash;
  const highlights = useMemo(() => commentedPassages(comments, fingerprint), [comments, fingerprint]);
  const commented = comments.some((comment) => comment.author_user_id === userID);
  const coachable = signedIn && !dismissed && !commented;
  return {
    comments,
    loadError: query.isError && !query.data,
    open,
    draftAnchor,
    highlights,
    showCoach: coachable && !open,
    dismissCoach,
    openPanel,
    closePanel: () => setOpen(false),
    clearDraft: () => setDraftAnchor(undefined),
    commentOn: (passage: SelectedPassage) => {
      setDraftAnchor({ ...passage, content_hash: fingerprint });
      openPanel();
    },
    jumpTo: (anchor: CommentAnchor) => {
      if (anchor.content_hash === fingerprint) revealPassage(anchor);
    },
  };
}

export type ArtifactCommentsState = ReturnType<typeof useArtifactComments>;

export function CommentsButton({ state }: { state: ArtifactCommentsState }) {
  const { t } = useTranslation();
  const commenters = [...new Map(state.comments.map((comment) => [comment.author_user_id, comment])).values()];
  const openCount = openThreadCount(state.comments);
  const label = openCount ? t("artifacts.comments.openCount", { count: openCount }) : t("artifacts.comments.button");
  return (
    <>
      {commenters.length > 0 && (
        <div className="flex -space-x-1.5">
          {commenters.slice(0, MAX_AVATARS).map((comment) => (
            <AuthorAvatar key={comment.author_user_id} userId={comment.author_user_id} name={authorName(comment)} />
          ))}
        </div>
      )}
      <Button
        variant={state.open ? "secondary" : "outline"}
        size="xs"
        className={state.showCoach ? "animate-pulse ring-2 ring-primary/50" : undefined}
        aria-pressed={state.open}
        aria-label={label}
        onClick={state.open ? state.closePanel : state.openPanel}
      >
        <MessageSquare />
        {t("artifacts.comments.button")}
        {openCount > 0 && (
          <span className="rounded-full bg-primary px-1.5 text-[10px] leading-4 text-primary-foreground">
            {openCount}
          </span>
        )}
      </Button>
    </>
  );
}

export function CommentCoach({ state }: { state: ArtifactCommentsState }) {
  const { t } = useTranslation();
  return (
    <div
      role="status"
      className="fixed bottom-4 left-4 z-floating flex w-80 max-w-[calc(100vw-2rem)] flex-col gap-2 rounded-lg border bg-background p-4 shadow-lg"
    >
      <p className="flex items-center gap-2 text-sm font-semibold text-foreground">
        <MessageSquare className="size-4 text-primary" />
        {t("artifacts.comments.coachTitle")}
      </p>
      <p className="text-xs text-muted-foreground">{t("artifacts.comments.coachBody")}</p>
      <div className="flex justify-end gap-2">
        <Button variant="ghost" size="xs" onClick={state.dismissCoach}>
          {t("artifacts.comments.coachDismiss")}
        </Button>
        <Button size="xs" onClick={state.openPanel}>
          {t("artifacts.comments.coachAction")}
        </Button>
      </div>
    </div>
  );
}
