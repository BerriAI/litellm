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
import type { components } from "@/lib/http/schema";
import { getLocalStorageItem, setLocalStorageItem } from "@/utils/localStorageUtils";
import { isProxyAdminRole } from "@/utils/roles";
import { WrappedDialog, type WrappedSummary } from "./WrappedDialog";

type WrappedButtonState = (() => void) | "preparing" | "partial" | null;
export type WrappedStatus = components["schemas"]["WrappedStatus"];

const WrappedContext = createContext<WrappedButtonState>(null);

export function WrappedButton() {
  const state = useContext(WrappedContext);
  const { t } = useTranslation();
  if (!state) return null;
  if (typeof state !== "function") {
    return (
      <Button variant="outline" disabled>
        {t(state === "preparing" ? "usage.wrapped.preparing" : "usage.wrapped.unavailable")}
      </Button>
    );
  }
  return (
    <Button variant="outline" onClick={state}>
      {t("usage.wrapped.open")}
    </Button>
  );
}

function useWrappedSummary(scope: string | null, connected: boolean) {
  const year = new Date().getUTCFullYear();
  const options = {
    queryKey: ["wrapped", scope, year],
    queryFn: async ({ signal }: { signal: AbortSignal }): Promise<WrappedSummary | WrappedStatus | null> => {
      const { data } = await backgroundFetchClient.GET("/wrapped/summary", { params: { query: { year } }, signal });
      return data ?? null;
    },
    enabled: scope !== null && connected,
    refetchOnMount: true,
    staleTime: (query: { state: { data?: WrappedSummary | WrappedStatus | null } }) =>
      query.state.data && "status" in query.state.data ? 0 : 5 * 60 * 1000,
    refetchInterval: (query: { state: { data?: WrappedSummary | WrappedStatus | null; dataUpdateCount: number } }) => {
      const { data, dataUpdateCount } = query.state;
      if (!data || !("status" in data)) return false;
      return data.status === "preparing" && dataUpdateCount < 9 ? 30_000 : false;
    },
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

function useWrappedRecap(accessToken: string | null) {
  const { data: user, isError: userError } = useCurrentUser(accessToken);
  const admin = !userError && user && isProxyAdminRole(user.user_role ?? "") ? user : null;
  const adminToken = admin ? accessToken : null;
  const { data: health } = useHealthReadinessDetails(adminToken);
  const { data: release } = useLatestReleaseInfo(adminToken);
  const version = health?.litellm_version;
  const scope =
    adminToken && admin?.user_id && version ? JSON.stringify([getProxyBaseUrl(), admin.user_id, version]) : null;
  const summary = useWrappedSummary(scope, health?.db === "connected");
  if (!admin || !version) return null;
  if (!scope || !summary) return null;
  if ("status" in summary) return summary;
  return {
    storageKey: `litellm:wrapped:${scope}`,
    summary,
    version,
    handle: admin.user_email?.split("@")[0] || admin.user_id,
    releaseUrl: release?.version === version ? release.release_url : undefined,
  };
}

export function WrappedProvider({ accessToken, children }: { accessToken: string | null; children: ReactNode }) {
  const result = useWrappedRecap(accessToken);
  const state = result && "status" in result ? result.status : null;
  const recap = result && "summary" in result ? result : null;
  const { open, setOpen } = useWrappedDialog(recap?.storageKey ?? null);
  const { selectedWorker } = useWorker();

  return (
    <WrappedContext.Provider value={recap ? () => setOpen(true) : state}>
      {children}
      {recap && (
        <WrappedDialog
          key={recap.storageKey}
          open={open}
          onOpenChange={setOpen}
          summary={recap.summary}
          version={recap.version}
          handle={recap.handle}
          gateway={selectedWorker?.name}
          releaseUrl={recap.releaseUrl}
        />
      )}
    </WrappedContext.Provider>
  );
}
