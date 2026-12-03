"use client";

import { useQuery } from "@tanstack/react-query";
import { createContext, useContext, useEffect, useState, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import { useCurrentUser } from "@/app/(dashboard)/hooks/currentUser/useCurrentUser";
import { useHealthReadinessDetails } from "@/app/(dashboard)/hooks/healthReadiness/useHealthReadinessDetails";
import { useLatestReleaseInfo } from "@/app/(dashboard)/hooks/latestRelease/useLatestReleaseInfo";
import { getProxyBaseUrl } from "@/components/networking";
import { Button } from "@/components/ui/button";
import { useWorker } from "@/hooks/useWorker";
import { backgroundFetchClient } from "@/lib/http/api";
import { getLocalStorageItem, setLocalStorageItem } from "@/utils/localStorageUtils";
import { isProxyAdminRole } from "@/utils/roles";
import { WrappedDialog, type WrappedSummary } from "./WrappedDialog";

const WrappedContext = createContext<(() => void) | null>(null);

export function WrappedButton() {
  const open = useContext(WrappedContext);
  const { t } = useTranslation();
  if (!open) return null;
  return (
    <Button variant="outline" onClick={open}>
      {t("usage.wrapped.open")}
    </Button>
  );
}

function useWrappedSummary(scope: string | null, connected: boolean): WrappedSummary | null | undefined {
  const year = new Date().getUTCFullYear();
  const options = {
    queryKey: ["wrapped", scope, year],
    queryFn: async ({ signal }: { signal: AbortSignal }) => {
      const { data } = await backgroundFetchClient.GET("/wrapped/summary", { params: { query: { year } }, signal });
      return data ?? null;
    },
    enabled: scope !== null && connected,
    staleTime: 5 * 60 * 1000,
    retry: false,
  } as const;
  return useQuery(options).data;
}

function useWrappedDialog(storageKey: string | null) {
  const [dialog, setDialog] = useState<{ key: string | null; open: boolean }>({ key: null, open: false });
  if (dialog.key !== storageKey) {
    setDialog({ key: storageKey, open: storageKey !== null && getLocalStorageItem(storageKey) !== "seen" });
  }
  const setOpen = (open: boolean) => setDialog({ key: storageKey, open });
  useEffect(() => {
    if (storageKey && dialog.open && dialog.key === storageKey) setLocalStorageItem(storageKey, "seen");
  }, [dialog, storageKey]);
  return { open: dialog.open, setOpen };
}

export function WrappedProvider({ accessToken, children }: { accessToken: string | null; children: ReactNode }) {
  const { data: user, isError: userError } = useCurrentUser(accessToken);
  const admin = !userError && user && isProxyAdminRole(user.user_role) ? user : null;
  const adminToken = admin ? accessToken : null;
  const { data: health } = useHealthReadinessDetails(adminToken);
  const { data: release } = useLatestReleaseInfo(adminToken);
  const { selectedWorker } = useWorker();
  const version = health?.litellm_version;
  const scope = adminToken && admin?.user_id && version ? JSON.stringify([getProxyBaseUrl(), admin.user_id, version]) : null;
  const summary = useWrappedSummary(scope, health?.db === "connected");
  const storageKey = scope && summary ? `litellm:wrapped:${scope}` : null;
  const { open, setOpen } = useWrappedDialog(storageKey);
  const canShow = storageKey && admin && version && summary;

  return (
    <WrappedContext.Provider value={storageKey ? () => setOpen(true) : null}>
      {children}
      {canShow ? (
        <WrappedDialog
          key={storageKey}
          open={open}
          onOpenChange={setOpen}
          summary={summary}
          version={version}
          handle={admin.user_email?.split("@")[0] || admin.user_id}
          gateway={selectedWorker?.name}
          releaseUrl={release?.version === version ? release.release_url : undefined}
        />
      ) : null}
    </WrappedContext.Provider>
  );
}
