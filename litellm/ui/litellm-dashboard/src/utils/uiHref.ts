import { serverRootPath } from "@/lib/serverRootPath";

function uiBase(): string {
  // next dev serves the app at the root; only the proxy mounts the static export under /ui
  // (and optionally under server_root_path). Inlined at build time, so production is unaffected.
  if (process.env.NODE_ENV === "development") {
    return "";
  }
  const root = serverRootPath && serverRootPath !== "/" ? `/${serverRootPath.replace(/^\/+|\/+$/g, "")}` : "";
  return `${root}/ui`;
}

/** Absolute (same-origin) href for a dashboard route segment, e.g. "logs" -> "/ui/logs". */
export function uiHref(routeSegment: string): string {
  return `${uiBase()}/${routeSegment.replace(/^\/+/, "")}`;
}

export function workerLoginHref(workerId: string | null): string {
  const login = uiHref("login/");
  return workerId ? `${login}?worker=${encodeURIComponent(workerId)}` : login;
}

export function navigateToUiDocument(href: string): void {
  const { location } = window;
  const target = new URL(href, location.origin);
  const current = `${location.origin}${location.pathname}${location.search}`;
  if (current === `${target.origin}${target.pathname}${target.search}`) {
    location.reload();
  } else {
    location.assign(href);
  }
}

/** First route segment under the UI base, e.g. "/ui/logs/" -> "logs" and "/ui/" -> "". */
export function routeSegmentForPathname(pathname: string): string {
  const base = process.env.NODE_ENV === "development" ? "/ui" : uiBase();
  const relative = pathname === base || pathname.startsWith(`${base}/`) ? pathname.slice(base.length) : pathname;
  return relative.replace(/^\/+/, "").split("/")[0];
}
