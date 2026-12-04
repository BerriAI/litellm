"use client";

import { useQuery } from "@tanstack/react-query";
import Image from "next/image";
import { createContext, useContext, useState, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import { useCurrentUser } from "@/app/(dashboard)/hooks/currentUser/useCurrentUser";
import { useHealthReadinessDetails } from "@/app/(dashboard)/hooks/healthReadiness/useHealthReadinessDetails";
import { useLatestReleaseInfo } from "@/app/(dashboard)/hooks/latestRelease/useLatestReleaseInfo";
import { markAnnouncementRead, useAnnouncementRead } from "@/app/(dashboard)/hooks/useAnnouncementRead";
import { getProxyBaseUrl } from "@/components/networking";
import { Button } from "@/components/ui/button";
import { useWorker } from "@/hooks/useWorker";
import { backgroundFetchClient } from "@/lib/http/api";
import type { components } from "@/lib/http/schema";
import { isProxyAdminRole } from "@/utils/roles";
import monogram from "../../../public/assets/logos/litellm_monogram.svg";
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

export function WrappedBanner() {
  const announcement = useWrappedAnnouncement();
  return announcement?.status === "ready" ? <ReadyWrappedBanner announcement={announcement} /> : null;
}

function ReadyWrappedBanner({ announcement }: { announcement: WrappedAnnouncement }) {
  const { t } = useTranslation();
  const read = useAnnouncementRead(announcement.readKey);
  if (read) return null;

  const title = t("usage.wrapped.announcement", { year: announcement.year });
  return (
    <section
      aria-label={title}
      className="flex flex-col gap-4 rounded-lg border border-l-2 border-l-blue-500 bg-card p-5 text-card-foreground sm:flex-row sm:items-center sm:justify-between"
    >
      <div className="flex items-center gap-4">
        <span className="grid size-12 shrink-0 place-items-center rounded-lg bg-blue-50 dark:bg-blue-100">
          <Image src={monogram} alt="" width={32} height={32} unoptimized />
        </span>
        <div>
          <h2 className="text-base font-semibold">{title}</h2>
          <p className="text-sm text-muted-foreground">{t("usage.wrapped.banner.description")}</p>
        </div>
      </div>
      <div className="flex shrink-0 flex-wrap items-center gap-2">
        <Button onClick={announcement.open}>{t("usage.wrapped.banner.open")}</Button>
        <Button variant="ghost" onClick={() => markAnnouncementRead(announcement.readKey)}>
          {t("usage.wrapped.banner.dismiss")}
        </Button>
      </div>
    </section>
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
