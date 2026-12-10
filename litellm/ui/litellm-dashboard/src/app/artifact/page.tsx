"use client";

import { useQuery } from "@tanstack/react-query";
import { useSearchParams } from "next/navigation";
import { Suspense, useEffect } from "react";
import { useTranslation } from "react-i18next";

import { openArtifact } from "@/app/(dashboard)/artifacts/api";
import { artifactFrameDocument } from "@/app/(dashboard)/artifacts/utils";
import { redirectToLogin } from "@/app/(dashboard)/hooks/redirectToLogin";
import { useAuth } from "@/contexts/AuthContext";
import { ApiError } from "@/lib/http/client";
import { clearTokenCookies } from "@/utils/cookieUtils";
import { uiHref } from "@/utils/uiHref";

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

function ArtifactViewer() {
  const { t } = useTranslation();
  const artifactId = useSearchParams()?.get("id") ?? "";
  // The session and the gateway's address (its root path, or another origin) are known once auth has loaded.
  const { authLoading, token } = useAuth();
  const signedIn = !!token;
  const artifactQuery = {
    queryKey: ["artifact", artifactId, signedIn],
    queryFn: () => openArtifact(artifactId, signedIn),
    enabled: !!artifactId && !authLoading,
    retry: false,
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
  return (
    <div className="flex h-screen flex-col">
      <div role="note" className="flex-none border-b bg-muted px-3 py-1.5 text-xs text-foreground">
        {t("artifacts.viewer.notice", { owner: opened.data.owner_email ?? opened.data.owner_user_id })}
      </div>
      <iframe
        title={t("artifacts.viewer.frameTitle", { title: opened.data.title })}
        className="min-h-0 w-full flex-1 border-0"
        sandbox="allow-scripts"
        referrerPolicy="no-referrer"
        srcDoc={artifactFrameDocument(opened.data.html)}
      />
    </div>
  );
}

export default function ArtifactPage() {
  return (
    <Suspense fallback={null}>
      <ArtifactViewer />
    </Suspense>
  );
}
