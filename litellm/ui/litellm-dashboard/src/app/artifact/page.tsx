"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Share2 } from "lucide-react";
import { useSearchParams } from "next/navigation";
import { Suspense, useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import { useTranslation } from "react-i18next";

import { ArtifactShareDialog } from "@/app/(dashboard)/artifacts/_components/ArtifactShareDialog";
import {
  Artifact,
  ArtifactVisibility,
  OpenedArtifact,
  openArtifact,
  updateArtifactSharing,
} from "@/app/(dashboard)/artifacts/api";
import { allowedDestination } from "@/app/(dashboard)/artifacts/domains";
import { artifactFrameDocument } from "@/app/(dashboard)/artifacts/utils";
import { redirectToLogin } from "@/app/(dashboard)/hooks/redirectToLogin";
import { Button, buttonVariants } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { useAuth } from "@/contexts/AuthContext";
import { ApiError } from "@/lib/http/client";
import { getRequestBaseUrl } from "@/lib/http/runtime";
import { toast } from "@/lib/toast";
import { clearTokenCookies } from "@/utils/cookieUtils";
import { uiHref } from "@/utils/uiHref";
import { ArtifactComments } from "./ArtifactComments";
import { MarkdownReader } from "./MarkdownReader";
import { CommentCoach, CommentsButton, useArtifactComments, type ArtifactCommentsState } from "./ArtifactCommentsState";

const MARKDOWN_PANEL = "fixed right-0 top-12 bottom-0 z-sticky";
const HTML_PANEL = "min-h-0";

function CommentsPanel({
  artifact,
  scope,
  state,
  className,
}: {
  artifact: OpenedArtifact;
  scope: string;
  state: ArtifactCommentsState;
  className: string;
}) {
  if (!state.open) return null;
  return (
    <ArtifactComments
      artifactId={artifact.artifact_id}
      scope={scope}
      fingerprint={artifact.content_hash}
      comments={state.comments}
      loadError={state.loadError}
      draftAnchor={state.draftAnchor}
      canAnchor={artifact.source.format === "markdown"}
      className={className}
      onDraftDone={state.clearDraft}
      onJump={state.jumpTo}
      onClose={state.closePanel}
    />
  );
}

function Message({ title, body }: { title: string; body?: string }) {
  const { t } = useTranslation();
  return (
    <div className="flex min-h-screen flex-col items-center justify-center gap-2 p-6 text-center">
      <h1 className="text-base font-medium text-foreground">{title}</h1>
      {body && <p className="text-sm text-muted-foreground">{body}</p>}
      <a className="text-sm text-primary hover:underline" href={`${uiHref("")}?page=artifacts`}>
        {t("artifacts.viewer.back")}
      </a>
    </div>
  );
}

function ArtifactFrameView({
  artifact,
  scope,
  artifactQueryKey,
}: {
  artifact: OpenedArtifact;
  scope: string;
  artifactQueryKey: readonly ["artifact", string, boolean];
}) {
  const { t } = useTranslation();
  const [shareOpen, setShareOpen] = useState(false);
  const queryClient = useQueryClient();
  const shareMutation = useMutation({
    mutationFn: (args: { visibility: ArtifactVisibility; shareWith: string[] }) => {
      return updateArtifactSharing(artifact.artifact_id, {
        visibility: args.visibility,
        share_with: args.shareWith,
        expected_updated_at: artifact.updated_at,
      });
    },
    onSuccess: (updated: Artifact) => {
      toast.success(t("artifacts.view.toasts.shared", { name: updated.title }));
      setShareOpen(false);
      queryClient.setQueryData<OpenedArtifact>(artifactQueryKey, (current) =>
        current ? { ...current, ...updated } : current,
      );
    },
    onError: (error: Error) => {
      if (error instanceof ApiError && error.status === 409) {
        setShareOpen(false);
        void queryClient.invalidateQueries({ queryKey: artifactQueryKey });
      }
      toast.error(t("artifacts.view.toasts.shareFailed", { error: error.message }));
    },
  });

  const frame = useRef<HTMLIFrameElement>(null);
  const [, , signedIn] = artifactQueryKey;
  const policy = !signedIn || artifact.visibility === "public" ? null : artifact.viewer_policy;
  const [requested, setRequested] = useState<string>();
  const destination = requested && policy ? allowedDestination(requested, policy.allowed_link_domains) : undefined;
  const requestLink = useCallback(
    (href: string) => {
      if (!policy || !allowedDestination(href, policy.allowed_link_domains)) {
        toast.error(t("artifacts.viewer.blocked"));
        return;
      }
      setRequested((current) => current ?? href);
    },
    [policy, t],
  );
  useEffect(() => {
    if (!policy?.allowed_link_domains.length || artifact.source.format !== "html") return;
    function receive(event: MessageEvent) {
      // Both frames have opaque origins. A message may request confirmation, never open a tab.
      const inner = frame.current?.contentWindow?.frames[0];
      if (!inner || event.source !== inner || !navigator.userActivation?.isActive) return;
      if (event.data?.type === "artifact-link" && typeof event.data.href === "string") requestLink(event.data.href);
    }
    window.addEventListener("message", receive);
    return () => window.removeEventListener("message", receive);
  }, [artifact.source.format, policy, requestLink]);

  const comments = useArtifactComments(artifact, signedIn, scope);
  const share = (
    <div className="flex flex-none items-center gap-2">
      {signedIn && <CommentsButton state={comments} />}
      {artifact.can_edit && (
        <Button variant="outline" size="xs" onClick={() => setShareOpen(true)}>
          <Share2 />
          {t("artifacts.table.actions.share")}
        </Button>
      )}
    </div>
  );
  const owner = artifact.owner_user_email || artifact.owner_user_id;
  const viewers: Record<OpenedArtifact["source"]["format"], (content: string) => ReactNode> = {
    markdown: (content) => (
      <MarkdownReader
        key={artifact.content_hash}
        source={content}
        fingerprint={artifact.content_hash}
        title={artifact.title}
        notice={t("artifacts.reader.author", { owner })}
        share={share}
        policy={policy}
        requestLink={requestLink}
        highlights={comments.highlights}
        asideOpen={comments.open}
        onComment={signedIn ? comments.commentOn : undefined}
      />
    ),
    html: (content) => (
      <div className="flex h-screen flex-col">
        <div
          role="note"
          className="flex flex-none items-center justify-between gap-3 border-b bg-muted px-3 py-1.5 text-xs text-foreground"
        >
          <span>{t("artifacts.viewer.notice", { owner })}</span>
          {share}
        </div>
        <div className="flex min-h-0 flex-1">
          <iframe
            ref={frame}
            title={t("artifacts.viewer.frameTitle", { title: artifact.title })}
            className="min-h-0 min-w-0 flex-1 border-0"
            sandbox="allow-scripts"
            referrerPolicy="no-referrer"
            srcDoc={artifactFrameDocument(content, policy)}
          />
          <CommentsPanel artifact={artifact} scope={scope} state={comments} className={HTML_PANEL} />
        </div>
      </div>
    ),
  };
  return (
    <>
      {viewers[artifact.source.format](artifact.source.content)}
      {artifact.source.format === "markdown" && (
        <CommentsPanel artifact={artifact} scope={scope} state={comments} className={MARKDOWN_PANEL} />
      )}
      {comments.showCoach && <CommentCoach state={comments} />}
      {destination && (
        <Dialog
          open
          onOpenChange={(open) => {
            if (!open) setRequested(undefined);
          }}
        >
          <DialogContent>
            <DialogHeader>
              <DialogTitle>{t("artifacts.viewer.confirmLink")}</DialogTitle>
              <DialogDescription>{t("artifacts.viewer.leaving")}</DialogDescription>
            </DialogHeader>
            <div dir="ltr" className="max-h-48 overflow-auto break-all rounded-md bg-muted p-3 text-sm">
              <strong>{destination.origin}</strong>
              <span className="text-muted-foreground">{destination.href.slice(destination.origin.length)}</span>
            </div>
            <DialogFooter>
              <Button variant="outline" onClick={() => setRequested(undefined)}>
                {t("artifacts.shareDialog.cancel")}
              </Button>
              <a
                className={buttonVariants()}
                href={destination.href}
                target="_blank"
                rel="noopener noreferrer"
                onClick={() => setRequested(undefined)}
              >
                {t("artifacts.viewer.openLink")}
              </a>
            </DialogFooter>
          </DialogContent>
        </Dialog>
      )}
      {artifact.can_edit && (
        <ArtifactShareDialog
          scope={scope}
          key={shareOpen ? `${artifact.artifact_id}:${artifact.updated_at ?? ""}` : "closed"}
          artifact={shareOpen ? artifact : null}
          allowPublicLinks={artifact.allow_public_links ?? false}
          allowSharingWithEveryone={artifact.allow_sharing_with_everyone ?? false}
          isSaving={shareMutation.isPending}
          onClose={() => setShareOpen(false)}
          onSave={(visibility, shareWith) => {
            shareMutation.mutate({ visibility, shareWith });
          }}
        />
      )}
    </>
  );
}

function ArtifactViewer() {
  const { t } = useTranslation();
  const artifactId = useSearchParams()?.get("id") ?? "";
  // The session and the gateway's address (its root path, or another origin) are known once auth has loaded.
  const { authLoading, token, userID = null, userRole = "" } = useAuth();
  const signedIn = !!token;
  const artifactQueryKey = ["artifact", artifactId, signedIn] as const;
  const artifactQuery = {
    queryKey: artifactQueryKey,
    queryFn: () => openArtifact(artifactId, signedIn),
    enabled: !!artifactId && !authLoading,
    retry: false,
    gcTime: 0,
  };
  const opened = useQuery(artifactQuery);
  // A visitor with no session can open only a public artifact, so anything else sends them to sign in and back.
  // So does a session the gateway no longer accepts, once its cookie is cleared so sign-in does not reuse it.
  const rejected = opened.error instanceof ApiError && opened.error.status === 401;
  const needsSession = !signedIn || rejected;
  const mustSignIn = !!artifactId && opened.isError && needsSession;
  useEffect(() => {
    if (!mustSignIn) return;
    if (rejected) clearTokenCookies();
    redirectToLogin();
  }, [mustSignIn, rejected]);

  if (!artifactId) return <Message title={t("artifacts.viewer.missingId")} />;
  if (authLoading || opened.isLoading || mustSignIn) {
    return <div className="flex min-h-screen items-center justify-center">{t("artifacts.viewer.loading")}</div>;
  }
  if (opened.isError || !opened.data) {
    return <Message title={t("artifacts.viewer.missingTitle")} body={t("artifacts.viewer.missingBody")} />;
  }
  const scope = JSON.stringify([getRequestBaseUrl(), userID, userRole]);
  return (
    <ArtifactFrameView
      key={JSON.stringify([scope, artifactId, opened.data.content_hash])}
      artifact={opened.data}
      scope={scope}
      artifactQueryKey={artifactQueryKey}
    />
  );
}

export default function ArtifactPage() {
  return (
    <Suspense fallback={null}>
      <ArtifactViewer />
    </Suspense>
  );
}
