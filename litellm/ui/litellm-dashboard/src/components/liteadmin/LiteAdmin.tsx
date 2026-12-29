"use client";

import { Component, lazy, Suspense, useCallback, useContext, useEffect, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { useTranslation } from "react-i18next";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { uiHref } from "@/utils/uiHref";
import { SidebarMenu, SidebarMenuButton, SidebarMenuItem } from "@/components/ui/sidebar";
import { navMenuButtonClassName } from "@/components/shared/sidebarStyles";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { useDisableLiteAdmin } from "@/app/(dashboard)/hooks/useDisableLiteAdmin";
import { useUISettings } from "@/app/(dashboard)/hooks/uiSettings/useUISettings";
import { getProxyBaseUrl } from "@/components/networking";
import { buttonVariants } from "@/components/ui/button";
import { Kbd } from "@/components/ui/kbd";
import { Skeleton } from "@/components/ui/skeleton";
import { cn } from "@/lib/cva.config";
import { hasProxyWideSpendView, isProxyAdminRole } from "@/utils/roles";
import { AriaAvatar } from "./AriaAvatar";
import { ARIA_AGENT_LABEL } from "./aria-brand";
import type { LiteAdminSession } from "./useLiteAdmin";
import { LiteAdminContext } from "./LiteAdminContext";

const importAriaSession = () => import("./AriaSession");
const loadAriaSession = () => lazy(importAriaSession);
const preloadAriaSession = () => void importAriaSession().catch(() => undefined);
const PRELOAD_DELAY_WITHOUT_IDLE_CALLBACK_MS = 3_000;
const whenBrowserIdle = (task: () => void) => {
  if (typeof window.requestIdleCallback !== "function") {
    const timer = window.setTimeout(task, PRELOAD_DELAY_WITHOUT_IDLE_CALLBACK_MS);
    return () => window.clearTimeout(timer);
  }
  const request = window.requestIdleCallback(task);
  return () => window.cancelIdleCallback(request);
};
type AriaLoad = {
  Session: ReturnType<typeof loadAriaSession>;
  attempt: number;
  failed: boolean;
  requestedFor?: string;
};
const firstAriaLoad = (): AriaLoad => ({ Session: loadAriaSession(), attempt: 0, failed: false });
const nextAriaLoad = (load: AriaLoad): AriaLoad => ({ ...firstAriaLoad(), attempt: load.attempt + 1 });
const retryFailedAriaLoad = (load: AriaLoad) => (load.failed ? nextAriaLoad(load) : load);
const failAriaLoad = (load: AriaLoad, sessionKey: string | null) =>
  load.requestedFor === sessionKey ? { ...load, failed: true } : nextAriaLoad(load);

class AriaLoadBoundary extends Component<
  { fallback: ReactNode; onError: () => void; children: ReactNode },
  { failed: boolean }
> {
  state = { failed: false };

  static getDerivedStateFromError() {
    return { failed: true };
  }

  componentDidCatch() {
    this.props.onError();
  }

  render() {
    return this.state.failed ? this.props.fallback : this.props.children;
  }
}

function AriaPagePlaceholder({ container, failed }: { container: HTMLDivElement | null; failed: boolean }) {
  const { t } = useTranslation();
  if (!container) return null;
  return createPortal(
    failed ? (
      <p role="alert" className="p-6 text-sm text-muted-foreground">
        {t("aria.page.unavailable")}
      </p>
    ) : (
      <Skeleton className="m-6 h-24" aria-label={t("aria.destination.loadingSettings")} />
    ),
    container,
  );
}

function isInternalUser(userRole: string): boolean {
  return !isProxyAdminRole(userRole) && !hasProxyWideSpendView(userRole);
}

function usageScope(
  userRole: string | null,
  userId: string,
  teamAccess: boolean,
): Extract<LiteAdminSession["access"], { mode: "usage" }>["scope"] {
  if (hasProxyWideSpendView(userRole)) return { type: "global" };
  return { type: teamAccess ? "user_and_teams" : "user", userId };
}

function useLiteAdminSession() {
  const auth = useAuthorized();
  const [disabled] = useDisableLiteAdmin(auth.userId);
  const sessionReady = !auth.isLoading && auth.isAuthorized;
  const { data: uiSettings } = useUISettings({ staleTime: 0, refetchInterval: 30_000, enabled: sessionReady });
  const admin = auth.premiumUser === true && !auth.isViewOnly && isProxyAdminRole(auth.userRole);
  const internalUser = isInternalUser(auth.userRole);
  const internalAccess = uiSettings?.values?.aria_internal_user_access ?? "own_usage";
  if (!uiSettings || uiSettings.values?.disable_aria === true) return null;
  if (internalUser && internalAccess === "none") return null;
  if (!sessionReady || (admin && disabled)) return null;
  if (!auth.token || !auth.accessToken || !auth.userId) return null;
  const access: LiteAdminSession["access"] = admin
    ? { mode: "admin" }
    : {
        mode: "usage",
        scope: usageScope(auth.userRole, auth.userId, internalUser && internalAccess === "own_and_team_usage"),
      };
  const session = {
    userId: auth.userId,
    token: auth.token,
    accessToken: auth.accessToken,
    managementBaseUrl: getProxyBaseUrl(),
    access,
  };
  return {
    session,
    key: JSON.stringify([auth.userId, session.token, session.accessToken, session.managementBaseUrl, access]),
  };
}

export function LiteAdminFrame({ children }: { children: ReactNode }) {
  const configured = useLiteAdminSession();
  const sessionKey = configured?.key ?? null;
  const router = useRouter();
  const [started, setStarted] = useState(false);
  const [pageContainer, updatePageContainer] = useState<HTMLDivElement | null>(null);
  const [aria, setAria] = useState(firstAriaLoad);
  const setPageContainer = useCallback((container: HTMLDivElement | null) => {
    updatePageContainer(container);
    if (!container) return;
    setStarted(true);
    setAria(retryFailedAriaLoad);
  }, []);
  const [openedSession, setOpenedSession] = useState(sessionKey);
  if (openedSession !== sessionKey) {
    setOpenedSession(sessionKey);
    setStarted(Boolean(pageContainer));
    setAria(retryFailedAriaLoad);
  }
  if (configured && started && aria.requestedFor === undefined) {
    setAria((load) => ({ ...load, requestedFor: configured.key }));
  }
  useEffect(() => {
    if (sessionKey === null || started) return;
    return whenBrowserIdle(preloadAriaSession);
  }, [sessionKey, started]);
  useEffect(() => {
    if (sessionKey === null) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key.toLowerCase() !== "j" || !(event.metaKey || event.ctrlKey) || event.shiftKey || event.altKey)
        return;
      event.preventDefault();
      if (pageContainer) {
        pageContainer.querySelector<HTMLTextAreaElement>("textarea:enabled")?.focus();
      } else {
        router.push(uiHref("aria"));
      }
    };
    document.addEventListener("keydown", onKeyDown);
    return () => document.removeEventListener("keydown", onKeyDown);
  }, [sessionKey, pageContainer, router]);
  return (
    <LiteAdminContext.Provider
      value={
        configured
          ? {
              access: configured.session.access,
              pageContainer,
              setPageContainer,
            }
          : null
      }
    >
      {children}
      {configured && started && (
        <AriaLoadBoundary
          key={aria.attempt}
          fallback={<AriaPagePlaceholder container={pageContainer} failed />}
          onError={() => setAria((load) => failAriaLoad(load, sessionKey))}
        >
          <Suspense fallback={<AriaPagePlaceholder container={pageContainer} failed={false} />}>
            <aria.Session key={configured.key} session={configured.session} open={Boolean(pageContainer)} />
          </Suspense>
        </AriaLoadBoundary>
      )}
    </LiteAdminContext.Provider>
  );
}

export function AriaSidebarLink({ active }: { active: boolean }) {
  const state = useContext(LiteAdminContext);
  if (!state) return null;
  return (
    <SidebarMenu role="none">
      <SidebarMenuItem role="none">
        <SidebarMenuButton
          isActive={active}
          title={ARIA_AGENT_LABEL}
          className={navMenuButtonClassName}
          render={
            <Link href={uiHref("aria")} aria-current={active ? "page" : undefined} aria-label={ARIA_AGENT_LABEL} />
          }
        >
          <AriaAvatar size={18} />
          <span className="flex-1 group-data-[collapsible=icon]:hidden">{ARIA_AGENT_LABEL}</span>
          <Kbd className="bg-transparent text-[10px] group-data-[collapsible=icon]:hidden">⌘J</Kbd>
        </SidebarMenuButton>
      </SidebarMenuItem>
    </SidebarMenu>
  );
}

export function LiteAdminPage() {
  const { t } = useTranslation();
  const setPageContainer = useContext(LiteAdminContext)?.setPageContainer;
  if (!setPageContainer) return <p className="p-6 text-sm text-muted-foreground">{t("aria.page.unavailable")}</p>;
  return <div ref={setPageContainer} className="flex min-h-0 flex-1 flex-col" />;
}

export function AriaUsageTrigger() {
  const { t } = useTranslation();
  const state = useContext(LiteAdminContext);
  if (!state) return null;
  return (
    <Link href={uiHref("aria")} className={cn(buttonVariants({ variant: "outline", size: "sm" }), "gap-1.5")}>
      <AriaAvatar size={18} />
      {t("aria.usageTrigger.ask")}
    </Link>
  );
}
