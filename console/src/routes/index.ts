import registry from '../../pages.json';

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

/** The dashboard pages the caller may open: every permission a page requires is held. */
export function visiblePages(can: (permission: string) => boolean): PageEntry[] {
  return pages.filter((page) => page.group === 'dashboard' && page.requires.every(can));
}

/** Where a signed-in caller lands (OD-15): `home` with analytics, else `chat`. */
export function landingPath(can: (permission: string) => boolean): string {
  return can('analytics:read') ? '/home' : '/chat';
}
