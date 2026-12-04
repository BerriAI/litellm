"use client";

import { useQuery } from "@tanstack/react-query";
import { createContext, useContext, useState, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import { useCurrentUser } from "@/app/(dashboard)/hooks/currentUser/useCurrentUser";
import { useHealthReadinessDetails } from "@/app/(dashboard)/hooks/healthReadiness/useHealthReadinessDetails";
import { useLatestReleaseInfo } from "@/app/(dashboard)/hooks/latestRelease/useLatestReleaseInfo";
import { markAnnouncementRead } from "@/app/(dashboard)/hooks/useAnnouncementRead";
import { getProxyBaseUrl } from "@/components/networking";
import { Button } from "@/components/ui/button";
import { useWorker } from "@/hooks/useWorker";
import { backgroundFetchClient } from "@/lib/http/api";
import type { components } from "@/lib/http/schema";
import { isProxyAdminRole } from "@/utils/roles";
import { WrappedDialog, type WrappedSummary } from "./WrappedDialog";

export type WrappedAnnouncement = { status: "ready"; year: number; readKey: string; open: () => void };
export type WrappedStatus = components["schemas"]["WrappedStatus"];

const WrappedContext = createContext<WrappedAnnouncement | WrappedStatus | null>(null);

export function useWrappedAnnouncement() {
  return useContext(WrappedContext);
}

export function WrappedButton() {
  const state = useWrappedAnnouncement();
  const { t } = useTranslation();
  if (!state) return null;
  if (state.status !== "ready") {
    return (
      <Button variant="outline" disabled>
        {t(state.status === "preparing" ? "usage.wrapped.preparing" : "usage.wrapped.unavailable")}
      </Button>
    );
  }
  return (
    <Button variant="outline" onClick={state.open}>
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
  const recap = result && "summary" in result ? result : null;
  const dialogKey = recap ? `${recap.storageKey}:${recap.summary.year}` : null;
  const [dialog, setDialog] = useState({ key: dialogKey, open: false });
  if (dialog.key !== dialogKey) setDialog({ key: dialogKey, open: false });
  const { selectedWorker } = useWorker();
  const pending = result && "status" in result ? result : null;
  const announcement: WrappedAnnouncement | WrappedStatus | null = recap
    ? {
        status: "ready",
        year: recap.summary.year,
        readKey: recap.storageKey,
        open: () => {
          markAnnouncementRead(recap.storageKey);
          setDialog({ key: dialogKey, open: true });
        },
      }
    : pending;

  return (
    <WrappedContext.Provider value={announcement}>
      {children}
      {recap && (
        <WrappedDialog
          key={dialogKey}
          open={dialog.key === dialogKey && dialog.open}
          onOpenChange={(open) => setDialog({ key: dialogKey, open })}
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
