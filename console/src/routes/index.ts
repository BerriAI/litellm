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

/** The dashboard pages the caller may open: every permission a page requires is held. */
export function visiblePages(can: (permission: string) => boolean): PageEntry[] {
  return pages.filter((page) => page.group === 'dashboard' && page.requires.every(can));
}

/** Where a signed-in caller lands (OD-15): `home` with analytics, else `chat`. */
export function landingPath(can: (permission: string) => boolean): string {
  return can('analytics:read') ? '/home' : '/chat';
}
