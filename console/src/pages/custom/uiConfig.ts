import { request } from '../../api/request';

/** The gateway's branding (`ui-settings` theme and banner, the uploaded logo and favicon). */
export interface UiBrand {
  theme: string | null;
  banner: string | null;
  logo_url: string | null;
  favicon_url: string | null;
}

/** The pages the console lists (`nav_visibility`) and opens (`page_access`) for a caller who cannot
 * edit the UI settings; an empty list sets no limit. */
export interface UiNavigation {
  nav_visibility: string[];
  page_access: string[];
}

/** What `GET /ui/v1/config` publishes without a session: the branding, the navigation settings,
 * which sign-in methods exist, whether the gateway has an administrator yet, and the console
 * feature flags. */
export interface FullUiConfig {
  brand: UiBrand;
  navigation: UiNavigation;
  features: Record<string, boolean>;
  login: { local?: boolean; providers?: { id: string; name: string; kind: string }[] };
  bootstrap: { initialized?: boolean };
  public_catalog: boolean;
  data_plane_base_url: string;
  default_language: string;
}

export const getFullUiConfig = () => request<FullUiConfig>('GET', '/ui/v1/config');

/** The UI config as the signed-in frame holds it: not read yet, read, or unreadable. */
export type UiConfigState = FullUiConfig | 'failed' | undefined;

export const navigationOf = (config: UiConfigState): UiNavigation | undefined =>
  typeof config === 'object' ? config.navigation : undefined;

/** The permission that edits the UI settings. Its holder sees and opens every page its other
 * permissions allow, so the navigation settings can never lock it out of the page that changes them. */
export const UI_SETTINGS_WRITE = 'ui_settings:write';

const allows = (list: readonly string[], id: string) => list.length === 0 || list.includes(id);

/** Whether the navigation lists page `id`. Until the settings are known a caller they bind sees no
 * listed page. */
export function listedInNav(
  navigation: UiNavigation | undefined,
  can: (permission: string) => boolean,
  id: string,
): boolean {
  if (can(UI_SETTINGS_WRITE)) return true;
  return navigation !== undefined && allows(navigation.nav_visibility, id);
}

/** Whether the console opens page `id`. A display rule only: the server authorizes every call the
 * page makes by permission (design §8.25.1), so a closed page is never what stops a request. */
export function pageOpens(
  navigation: UiNavigation | undefined,
  can: (permission: string) => boolean,
  id: string,
): boolean {
  if (can(UI_SETTINGS_WRITE)) return true;
  return navigation !== undefined && allows(navigation.page_access, id);
}

/** Applies the theme and the favicon to the document: the theme as `data-theme` on the root (and
 * as its `color-scheme` when it names one), the favicon link only when one is uploaded. */
export function applyBrand(brand: UiBrand, doc: Document = document): void {
  const root = doc.documentElement;
  if (brand.theme === null) {
    delete root.dataset['theme'];
    root.style.colorScheme = '';
  } else {
    root.dataset['theme'] = brand.theme;
    root.style.colorScheme = brand.theme === 'light' || brand.theme === 'dark' ? brand.theme : '';
  }
  const icon = doc.head.querySelector<HTMLLinkElement>('link[rel="icon"]');
  if (brand.favicon_url === null) {
    icon?.remove();
    return;
  }
  const link = icon ?? doc.head.appendChild(doc.createElement('link'));
  link.rel = 'icon';
  link.href = brand.favicon_url;
}
