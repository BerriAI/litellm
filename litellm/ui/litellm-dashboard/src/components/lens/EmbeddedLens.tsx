"use client";

import { useCallback, useEffect, useEffectEvent, useLayoutEffect, useRef, useState } from "react";
import { useTheme } from "next-themes";
import { parseAsString, useQueryStates } from "nuqs";
import { useTranslation } from "react-i18next";
import { getProxyBaseUrl } from "@/components/networking";
import { Button, buttonVariants } from "@/components/ui/button";
import {
  LENS_UI_AUTH,
  lensWorkspaceAvailability,
  type LensCredentials,
  type LensWorkspaceAvailability,
} from "@/lib/http/lensWorkspace";
import { serverRootPath } from "@/lib/serverRootPath";
import { resolveApiBase } from "@/lib/http/resolveApiBase";
import { LensIntroduction } from "./LensIntroduction";
import { LENS_FRAME_CHANNEL, lensFrameMessage, useSetLensNavigation } from "./GatewayLensNavigation";

type Workspace = { state: "checking" | "reconnecting" } | LensWorkspaceAvailability;

const gatewayUrl = (path: string): string =>
  `${resolveApiBase({ explicitBase: getProxyBaseUrl(), serverRootPath })}${path}`;

const workspaceParameters = [
  "tab",
  "company_scope",
  "skill_date",
  "days",
  "start",
  "end",
  "group_by",
  "match",
  "from",
  "to",
  "trace",
  "trace_ref",
  "span",
  "agent",
  "agent_view",
  "signal",
  "view",
  "span_tab",
  "experience",
  "demo",
  "demo_view",
  "prompt",
  "prompt_version",
  "prompt_view",
  "prompt_tab",
] as const;

const workspaceParsers = Object.fromEntries(workspaceParameters.map((key) => [key, parseAsString]));

function LensFrame({ credentials, onRetry }: { credentials: LensCredentials | null; onRetry: () => void }) {
  const { t } = useTranslation();
  const { resolvedTheme } = useTheme();
  const [{ tab }, setWorkspaceLocation] = useQueryStates(workspaceParsers);
  const [source] = useState(() => {
    const url = new URL(gatewayUrl("/lens/ui/"), window.location.href);
    url.search = window.location.search;
    return url.href;
  });
  const iframe = useRef<HTMLIFrameElement>(null);
  const synchronizedTab = useRef(tab);
  const setNavigation = useSetLensNavigation();
  const [startup, setStartup] = useState<"opening" | "ready" | "stalled">("opening");
  const expectsHandshake = credentials !== null;
  useEffect(() => {
    if (!expectsHandshake || startup !== "opening") return;
    const timer = window.setTimeout(() => setStartup("stalled"), 12_000);
    return () => window.clearTimeout(timer);
  }, [expectsHandshake, startup]);
  const origin = new URL(source, window.location.href).origin;
  const theme = resolvedTheme === "dark" ? "dark" : "light";
  const sendTheme = useCallback(() => {
    iframe.current?.contentWindow?.postMessage(
      { channel: LENS_FRAME_CHANNEL, command: { type: "theme", theme } },
      origin,
    );
  }, [origin, theme]);
  const receive = useEffectEvent((event: MessageEvent<unknown>) => {
    if (origin !== window.location.origin) return;
    const child = iframe.current?.contentWindow;
    if (!child || event.source !== child || event.origin !== origin) return;
    const parsed = lensFrameMessage.safeParse(event.data);
    if (!parsed.success) return;
    if (parsed.data.type === "location") {
      const search = new URLSearchParams(parsed.data.search);
      synchronizedTab.current = search.get("tab");
      void setWorkspaceLocation(Object.fromEntries(workspaceParameters.map((key) => [key, search.get(key)])));
      return;
    }
    setStartup("ready");
    if (parsed.data.type === "auth-ready") {
      if (credentials) {
        child.postMessage({ channel: LENS_FRAME_CHANNEL, command: { type: "auth", ...credentials } }, origin);
      }
    } else if (parsed.data.type === "ready") {
      setNavigation(null);
      sendTheme();
    } else {
      setNavigation({
        model: parsed.data.navigation,
        select: (command) => child.postMessage({ channel: LENS_FRAME_CHANNEL, command }, origin),
      });
    }
  });
  useLayoutEffect(() => {
    const listener = (event: MessageEvent<unknown>) => receive(event);
    window.addEventListener("message", listener);
    return () => {
      window.removeEventListener("message", listener);
      setNavigation(null);
    };
  }, [setNavigation]);
  useEffect(() => {
    sendTheme();
  }, [sendTheme]);
  useEffect(() => {
    if (!tab || tab === synchronizedTab.current || origin !== window.location.origin) return;
    synchronizedTab.current = tab;
    iframe.current?.contentWindow?.postMessage(
      { channel: LENS_FRAME_CHANNEL, command: { type: "tab", value: tab } },
      origin,
    );
  }, [origin, tab]);

  return (
    <div className="flex h-full min-h-0 w-full flex-col">
      {startup === "stalled" && (
        <section role="alert" className="flex flex-wrap items-center gap-3 border-b px-6 py-4">
          <p className="text-sm">{t("lensWorkspace.stalled")}</p>
          <Button variant="outline" size="sm" onClick={onRetry}>
            {t("lensWorkspace.reload")}
          </Button>
        </section>
      )}
      <iframe
        ref={iframe}
        title={t("lensWorkspace.frameTitle")}
        src={source}
        data-lens-auth={credentials ? LENS_UI_AUTH : undefined}
        className="min-h-0 w-full flex-1 border-0"
      />
    </div>
  );
}

export function EmbeddedLens({ accessToken, headerName }: LensCredentials) {
  return (
    <LensConnection key={JSON.stringify([accessToken, headerName])} accessToken={accessToken} headerName={headerName} />
  );
}

function LensConnection({ accessToken, headerName }: LensCredentials) {
  const { t } = useTranslation();
  const [workspace, setWorkspace] = useState<Workspace>({ state: "checking" });
  const [attempt, setAttempt] = useState(0);
  const retry = () => {
    setWorkspace({ state: "checking" });
    setAttempt((current) => current + 1);
  };

  useEffect(() => {
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    let delay = 1500;
    const retryUntil = Date.now() + 120_000;
    const check = () =>
      void lensWorkspaceAvailability(gatewayUrl("/lens/ui/"), { accessToken, headerName }, controller.signal).then(
        (availability) => {
          if (controller.signal.aborted) return;
          if (availability.state === "unavailable" && Date.now() + delay <= retryUntil) {
            setWorkspace({ state: "reconnecting" });
            timer = setTimeout(check, delay);
            delay = Math.min(delay * 2, 15_000);
          } else {
            setWorkspace(availability);
          }
        },
      );
    check();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [attempt, accessToken, headerName]);

  if (workspace.state === "checking")
    return (
      <p role="status" className="p-8 text-sm text-muted-foreground">
        {t("lensWorkspace.opening")}
      </p>
    );
  if (workspace.state === "served")
    return <LensFrame onRetry={retry} credentials={workspace.auth === "bearer" ? { accessToken, headerName } : null} />;
  if (workspace.state === "unconfigured") return <LensIntroduction onRetry={retry} />;
  const message = workspace.state === "reconnecting" ? "unavailable" : workspace.state;
  return (
    <div className="flex min-h-96 flex-1 items-center justify-center px-6 py-16 sm:px-10">
      <section className="w-full max-w-lg" aria-labelledby="lens-connection-title">
        <h1 id="lens-connection-title" className="text-2xl font-semibold tracking-tight sm:text-3xl">
          {t(`lensWorkspace.${message}.title`)}
        </h1>
        <p className="mt-4 text-sm leading-6 text-muted-foreground">
          {t(workspace.state === "reconnecting" ? "lensWorkspace.reconnecting" : `lensWorkspace.${message}.body`)}
        </p>
        {workspace.state === "unsupported" && !workspace.browserUrl && (
          <p className="mt-3 text-sm leading-6 text-muted-foreground">{t("lensWorkspace.unsupported.noBrowserUrl")}</p>
        )}
        <div className="mt-6 flex flex-wrap items-center gap-3">
          {workspace.state === "unsupported" && workspace.browserUrl && (
            <a className={buttonVariants()} href={gatewayUrl("/lens/login")} target="_blank" rel="noreferrer">
              {t("lensWorkspace.unsupported.open")}
            </a>
          )}
          <Button variant="outline" onClick={retry}>
            {t("lensWorkspace.retry")}
          </Button>
          <a
            className={buttonVariants({ variant: "link" })}
            href="https://docs.litellm.ai/docs/proxy/lens"
            target="_blank"
            rel="noreferrer"
          >
            {t("lensWorkspace.docs")}
          </a>
        </div>
      </section>
    </div>
  );
}
