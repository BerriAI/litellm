import registry from '../../pages.json';
import type { Navigation } from '../api/client';

export interface PageEntry {
  id: string;
  path: string;
  group: 'top' | 'dashboard';
  requires: string[];
  gated: string[];
  functions: string[];
  api: string[];
  depends: string[];
}

export const pages: readonly PageEntry[] = registry.pages as PageEntry[];

/** Pages that open without a session (an invited person, the public catalog, the MCP OAuth callback,
 * whose code must never ride a sign-in redirect). */
export const publicPageIds: ReadonlySet<string> = new Set(['onboarding', 'model_hub', 'model_hub_table', 'mcp']);

const publicPaths: ReadonlySet<string> = new Set(
  pages.filter((page) => publicPageIds.has(page.id)).map((page) => page.path),
);

/** Whether `pathname` is a page that opens without a session: a refusal there is shown on the page,
 * never answered by sending the reader to sign in. */
export function isPublicPath(pathname: string): boolean {
  return publicPaths.has(pathname);
}

/** Pages that exist only while the gateway's console feature flag of that name is on (OD-14). */
export const flaggedPages: ReadonlyMap<string, string> = new Map([
  ['telemetry', 'telemetry'],
  ['moyai', 'moyai'],
]);

/** The dashboard pages the caller may open: every permission a page requires is held. */
export function visiblePages(can: (permission: string) => boolean): PageEntry[] {
  return pages.filter((page) => page.group === 'dashboard' && page.requires.every(can));
}

const allows = (list: readonly string[], id: string) => list.length === 0 || list.includes(id);

/** Whether the navigation lists page `id` for a caller its lists bind (`navigation` from `me`; the
 * gateway sends empty lists to a holder of `ui_settings:write`). Unknown lists list nothing. */
export function listedInNav(navigation: Navigation | null | undefined, id: string): boolean {
  return navigation !== null && navigation !== undefined && allows(navigation.nav_visibility, id);
}

/** Whether the console opens page `id`. A display rule only: the server authorizes every call the
 * page makes by permission (design §8.25.1), so a closed page is never what stops a request.
 * Unknown lists open nothing (fail closed). */
export function pageOpens(navigation: Navigation | null | undefined, id: string): boolean {
  return navigation !== null && navigation !== undefined && allows(navigation.page_access, id);
}

/** Where a signed-in caller lands (OD-15): `home` with analytics, else `chat`; when `page_access`
 * closes that page, the first signed-in page it opens whose permissions are held (feature-flagged
 * pages aside). With no such page the preferred one stays, and the console says it is closed. */
export function landingPath(
  can: (permission: string) => boolean,
  navigation: Navigation | null | undefined,
): string {
  const preferred = can('analytics:read') ? 'home' : 'chat';
  if (pageOpens(navigation, preferred)) return `/${preferred}`;
  const open = pages.find(
    (page) =>
      page.id !== 'login' &&
      !publicPageIds.has(page.id) &&
      !flaggedPages.has(page.id) &&
      page.requires.every(can) &&
      pageOpens(navigation, page.id),
  );
  return open?.path ?? `/${preferred}`;
}
