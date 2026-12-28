import React, { createContext, useContext, useState, useEffect, ReactNode } from "react";
import { getProxyBaseUrl } from "@/components/networking";
import { z } from "zod";

interface ThemeContextType {
  logoUrl: string | null;
  setLogoUrl: (url: string | null) => void;
  logoUrlDark: string | null;
  setLogoUrlDark: (url: string | null) => void;
  faviconUrl: string | null;
  setFaviconUrl: (url: string | null) => void;
}

const themeImagesShape = {
  values: z.object({
    logo_url: z.string().nullish(),
    logo_url_dark: z.string().nullish(),
    favicon_url: z.string().nullish(),
  }),
  logo_url_via_proxy: z.boolean().optional(),
  logo_url_dark_via_proxy: z.boolean().optional(),
  favicon_url_via_proxy: z.boolean().optional(),
};

const themeImagesSchema = z.object(themeImagesShape);

const UPLOADED_THEME_IMAGE = /^litellm-ui-asset:\/\/([0-9a-f]{64})$/;

export const isUploadedThemeImage = (value: string | null | undefined): boolean =>
  UPLOADED_THEME_IMAGE.test(value ?? "");

const servedByProxy = (url: string, value: string | null | undefined): string => {
  const digest = UPLOADED_THEME_IMAGE.exec(value ?? "")?.[1];
  if (!digest) return url;
  return `${url}${url.includes("?") ? "&" : "?"}v=${digest}`;
};

export function resolveThemeImages(
  data: unknown,
  proxyBaseUrl: string | null,
): Pick<ThemeContextType, "logoUrl" | "logoUrlDark" | "faviconUrl"> {
  const settings = themeImagesSchema.parse(data);
  const imageUrl = `${proxyBaseUrl ?? ""}/get_image`;
  const { logo_url: logo, logo_url_dark: logoDark, favicon_url: favicon } = settings.values;
  return {
    logoUrl: settings.logo_url_via_proxy ? servedByProxy(imageUrl, logo) : logo || null,
    logoUrlDark: settings.logo_url_dark_via_proxy
      ? servedByProxy(`${imageUrl}?theme=dark`, logoDark)
      : logoDark || null,
    faviconUrl: settings.favicon_url_via_proxy
      ? servedByProxy(`${proxyBaseUrl ?? ""}/get_favicon`, favicon)
      : favicon || null,
  };
}

const ThemeContext = createContext<ThemeContextType | undefined>(undefined);

export const useTheme = () => {
  const context = useContext(ThemeContext);
  if (!context) {
    throw new Error("useTheme must be used within a ThemeProvider");
  }
  return context;
};

interface ThemeProviderProps {
  children: ReactNode;
  accessToken?: string | null;
}

export const ThemeProvider: React.FC<ThemeProviderProps> = ({ children, accessToken }) => {
  const [logoUrl, setLogoUrl] = useState<string | null>(null);
  const [logoUrlDark, setLogoUrlDark] = useState<string | null>(null);
  const [faviconUrl, setFaviconUrl] = useState<string | null>(null);

  useEffect(() => {
    const loadThemeSettings = async () => {
      try {
        const proxyBaseUrl = getProxyBaseUrl();
        const url = proxyBaseUrl ? `${proxyBaseUrl}/get/ui_theme_settings` : "/get/ui_theme_settings";
        const response = await fetch(url, {
          method: "GET",
          headers: { "Content-Type": "application/json" },
        });

        if (response.ok) {
          const images = resolveThemeImages(await response.json(), proxyBaseUrl);
          setLogoUrl(images.logoUrl);
          setLogoUrlDark(images.logoUrlDark);
          setFaviconUrl(images.faviconUrl);
        }
      } catch (error) {
        console.warn("Failed to load theme settings from backend:", error);
      }
    };

    loadThemeSettings();
  }, []);

  useEffect(() => {
    if (faviconUrl) {
      const existingLinks = document.querySelectorAll("link[rel*='icon']");
      if (existingLinks.length > 0) {
        existingLinks.forEach((link) => {
          (link as HTMLLinkElement).href = faviconUrl;
        });
      } else {
        const link = document.createElement("link");
        link.rel = "icon";
        link.href = faviconUrl;
        document.head.appendChild(link);
      }
    }
  }, [faviconUrl]);

  return (
    <ThemeContext.Provider value={{ logoUrl, setLogoUrl, logoUrlDark, setLogoUrlDark, faviconUrl, setFaviconUrl }}>
      {children}
    </ThemeContext.Provider>
  );
};
