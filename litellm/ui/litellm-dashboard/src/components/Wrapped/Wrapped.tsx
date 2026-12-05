"use client";

import { useQuery } from "@tanstack/react-query";
import { ArrowRight } from "lucide-react";
import Image from "next/image";
import { createContext, useContext, useState, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import { useCurrentUser } from "@/app/(dashboard)/hooks/currentUser/useCurrentUser";
import { useHealthReadinessDetails } from "@/app/(dashboard)/hooks/healthReadiness/useHealthReadinessDetails";
import { useLatestReleaseInfo } from "@/app/(dashboard)/hooks/latestRelease/useLatestReleaseInfo";
import { markAnnouncementRead, useAnnouncementRead } from "@/app/(dashboard)/hooks/useAnnouncementRead";
import { getProxyBaseUrl } from "@/components/networking";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog";
import { backgroundFetchClient } from "@/lib/http/api";
import type { components } from "@/lib/http/schema";
import monogram from "../../../public/assets/logos/litellm_monogram.svg";
import { WrappedDialog, type WrappedSummary } from "./WrappedDialog";

export type WrappedAnnouncement = { year: number; readKey: string; open: () => void };
export type WrappedStatus = components["schemas"]["WrappedStatus"];

const WrappedContext = createContext<WrappedAnnouncement | null>(null);

export function useWrappedAnnouncement() {
  return useContext(WrappedContext);
}

export function WrappedHomeBanner() {
  const announcement = useWrappedAnnouncement();
  const { t } = useTranslation();
  if (!announcement) return null;
  return (
    <section
      aria-labelledby="home-wrapped-title"
      className="flex w-full flex-col gap-5 rounded-xl border border-indigo-200 bg-linear-to-r from-blue-50 to-indigo-100 p-5 sm:flex-row sm:items-center sm:justify-between sm:p-6 dark:border-indigo-700 dark:from-blue-950 dark:to-indigo-950"
    >
      <div className="flex items-center gap-4">
        <span className="grid size-14 shrink-0 place-items-center rounded-xl bg-white shadow-sm">
          <Image src={monogram} alt="" width={36} height={36} unoptimized />
        </span>
        <div>
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
            <h2 id="home-wrapped-title" className="text-xl font-semibold tracking-tight text-foreground">
              {t("usage.wrapped.open")}
            </h2>
            <Badge className="bg-indigo-100 text-indigo-800 dark:bg-indigo-800 dark:text-indigo-100">
              {t("usage.wrapped.home.badge")}
            </Badge>
          </div>
          <p className="mt-1 text-sm text-muted-foreground">{t("usage.wrapped.banner.description")}</p>
        </div>
      </div>
      <Button
        size="lg"
        className="self-start bg-indigo-700 text-white hover:bg-indigo-800 sm:self-auto"
        onClick={announcement.open}
      >
        {t("usage.wrapped.home.open", { year: announcement.year })}
        <ArrowRight aria-hidden="true" />
      </Button>
    </section>
  );
}

export function WrappedBanner() {
  const announcement = useWrappedAnnouncement();
  return announcement ? <ReadyWrappedBanner announcement={announcement} /> : null;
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

function useWrappedSummary(scope: string | null, year: number, enabled: boolean) {
  const options = {
    queryKey: ["wrapped", scope, year],
    queryFn: async ({ signal }: { signal: AbortSignal }): Promise<WrappedSummary | WrappedStatus | null> => {
      const { data } = await backgroundFetchClient.GET("/wrapped/summary", { params: { query: { year } }, signal });
      return data ?? null;
    },
    enabled: scope !== null && enabled,
    staleTime: (query: { state: { data?: WrappedSummary | WrappedStatus | null } }) =>
      query.state.data && "status" in query.state.data ? 0 : 5 * 60 * 1000,
    refetchInterval: (query: { state: { data?: WrappedSummary | WrappedStatus | null } }) => {
      const { data } = query.state;
      return data && "status" in data && data.status === "preparing" ? 5_000 : false;
    },
    retry: false,
  } as const;
  return useQuery(options);
}

function useWrappedAdmin(accessToken: string | null) {
  const { data: user, isError: userError } = useCurrentUser(accessToken);
  const admin = !userError && user && user.user_role === "proxy_admin" ? user : null;
  const adminToken = admin ? accessToken : null;
  const { data: health } = useHealthReadinessDetails(adminToken);
  const { data: release } = useLatestReleaseInfo(adminToken);
  const version = health?.litellm_version;
  if (!admin?.user_id || !version || health?.db !== "connected") return null;
  const scope = JSON.stringify([getProxyBaseUrl(), admin.user_id, version]);
  return {
    scope,
    storageKey: `litellm:wrapped:${scope}`,
    version,
    releaseUrl: release?.version === version ? release.release_url : undefined,
  };
}

function wrappedStatusLabel(data: WrappedSummary | WrappedStatus | null | undefined, failed: boolean) {
  const partial = data && "status" in data && data.status === "partial";
  if (failed || partial) return "usage.wrapped.unavailable";
  return data === null ? "usage.wrapped.empty" : "usage.wrapped.preparing";
}

function WrappedStatusDialog({
  year,
  label,
  onOpenChange,
}: {
  year: number;
  label: ReturnType<typeof wrappedStatusLabel>;
  onOpenChange: (open: boolean) => void;
}) {
  const { t } = useTranslation();
  return (
    <Dialog open onOpenChange={onOpenChange}>
      <DialogContent showCloseButton={false}>
        <DialogTitle>{t("usage.wrapped.title", { year: String(year) })}</DialogTitle>
        <DialogDescription role="status">{t(label)}</DialogDescription>
        <Button variant="outline" onClick={() => onOpenChange(false)}>
          {t("usage.wrapped.close")}
        </Button>
      </DialogContent>
    </Dialog>
  );
}

export function WrappedProvider({ accessToken, children }: { accessToken: string | null; children: ReactNode }) {
  const admin = useWrappedAdmin(accessToken);
  const year = new Date().getUTCFullYear();
  const dialogKey = admin ? `${admin.storageKey}:${year}` : null;
  const [dialog, setDialog] = useState({ key: dialogKey, open: false });
  if (dialog.key !== dialogKey) setDialog({ key: dialogKey, open: false });
  const open = admin !== null && dialog.key === dialogKey && dialog.open;
  const { data, isError } = useWrappedSummary(admin?.scope ?? null, year, open);
  const onOpenChange = (next: boolean) => setDialog({ key: dialogKey, open: next });
  const announcement: WrappedAnnouncement | null = admin
    ? {
        year,
        readKey: admin.storageKey,
        open: () => {
          markAnnouncementRead(admin.storageKey);
          setDialog({ key: dialogKey, open: true });
        },
      }
    : null;

  return (
    <WrappedContext.Provider value={announcement}>
      {children}
      {open && data && "year" in data ? (
        <WrappedDialog
          key={dialogKey}
          open
          onOpenChange={onOpenChange}
          summary={data}
          version={admin.version}
          releaseUrl={admin.releaseUrl}
        />
      ) : (
        open && (
          <WrappedStatusDialog year={year} label={wrappedStatusLabel(data, isError)} onOpenChange={onOpenChange} />
        )
      )}
    </WrappedContext.Provider>
  );
}
