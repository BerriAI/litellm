import { request } from '../../api/request';

/** The gateway's branding (`ui-settings` theme and banner, the uploaded logo and favicon). */
export interface UiBrand {
  /** `light` or `dark` (the gateway refuses any other value); null keeps the browser scheme. */
  theme: 'light' | 'dark' | null;
  banner: string | null;
  logo_url: string | null;
  favicon_url: string | null;
}

/** What `GET /ui/v1/config` publishes without a session: the branding, which sign-in methods exist,
 * whether the gateway has an administrator yet, and the console feature flags. The page lists are
 * not here: they come with the signed-in caller (`Me.navigation`, user ruling 83). */
export interface FullUiConfig {
  brand: UiBrand;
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

/** Applies the theme and the favicon to the document: the theme as `data-theme` and `color-scheme`
 * on the root, the favicon link only when one is uploaded. */
export function applyBrand(brand: UiBrand, doc: Document = document): void {
  const root = doc.documentElement;
  if (brand.theme === null) {
    delete root.dataset['theme'];
    root.style.colorScheme = '';
  } else {
    root.dataset['theme'] = brand.theme;
    root.style.colorScheme = brand.theme;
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
