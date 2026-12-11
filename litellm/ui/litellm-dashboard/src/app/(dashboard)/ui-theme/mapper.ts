import type { z } from "zod";
import type { uiThemeSchema } from "./schema";

type UIThemeFields = z.infer<typeof uiThemeSchema>;

interface SavedThemeSettings {
  logo_url?: string | null;
  logo_url_dark?: string | null;
  favicon_url?: string | null;
  cli_platform_name?: string | null;
}

export const toUIThemeFields = (settings?: SavedThemeSettings | null): UIThemeFields => ({
  logoUrl: settings?.logo_url || "",
  logoUrlDark: settings?.logo_url_dark || "",
  faviconUrl: settings?.favicon_url || "",
  cliPlatformName: settings?.cli_platform_name || "",
});

export const toUIThemeUpdate = ({ logoUrl, logoUrlDark, faviconUrl, cliPlatformName }: UIThemeFields) => ({
  logo_url: logoUrl || null,
  logo_url_dark: logoUrlDark || null,
  favicon_url: faviconUrl || null,
  cli_platform_name: cliPlatformName || null,
});
