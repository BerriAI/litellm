"use client";

import { useSyncExternalStore } from "react";
import { getRequestBaseUrl } from "@/lib/http/runtime";
import { getCookie } from "@/utils/cookieUtils";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";

import { ArtifactsView } from "./ArtifactsView";
import { isProxyAdminRole } from "@/utils/roles";
import type { ArtifactSection } from "../api";

function subscribeToSession(onChange: () => void) {
  window.addEventListener("focus", onChange);
  document.addEventListener("visibilitychange", onChange);
  window.cookieStore?.addEventListener("change", onChange);
  return () => {
    window.removeEventListener("focus", onChange);
    document.removeEventListener("visibilitychange", onChange);
    window.cookieStore?.removeEventListener("change", onChange);
  };
}

export function ArtifactWorkspace({ section }: { section: ArtifactSection }) {
  useSyncExternalStore(
    subscribeToSession,
    () => getCookie("token"),
    () => null,
  );
  const { accessToken, userId, userRole } = useAuthorized();
  const scope = JSON.stringify([getRequestBaseUrl(), userId, userRole]);
  return (
    <ArtifactsView
      key={scope}
      scope={scope}
      section={section}
      isAdmin={isProxyAdminRole(userRole ?? "")}
      enabled={Boolean(accessToken && userId)}
    />
  );
}
