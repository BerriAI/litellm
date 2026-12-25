import { PageContent } from "@/components/shared/Page";
import { PageHeader, PageHeaderTitle, PageHeaderDescription } from "@/components/shared/PageHeader";
import { Palette } from "lucide-react";
import React, { useState, useEffect } from "react";
import { useController } from "react-hook-form";
import { useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { UiLoadingSpinner } from "@/components/ui/ui-loading-spinner";
import { isUploadedThemeImage, resolveThemeImages, useTheme } from "@/contexts/ThemeContext";
import { useUISettings } from "@/app/(dashboard)/hooks/uiSettings/useUISettings";
import { getProxyBaseUrl, getGlobalLitellmHeaderName } from "@/components/networking";
import { toast } from "@/lib/toast";
import { useZodForm } from "@/lib/forms/useZodForm";
import { toUIThemeFields, toUIThemeUpdate } from "./mapper";
import { uiThemeSchema } from "./schema";
import ThemeImageField from "./ThemeImageField";

interface UIThemeSettingsProps {
  userID: string | null;
  userRole: string | null;
  accessToken: string | null;
}

const keepUploadPreview = (shown: string | null, savedValue: string | null, servedUrl: string | null) =>
  isUploadedThemeImage(savedValue) && shown?.startsWith("data:") ? shown : servedUrl;

const UIThemeSettings: React.FC<UIThemeSettingsProps> = ({ userID, userRole, accessToken }) => {
  const { t } = useTranslation();
  const theme = useTheme();
  const { setLogoUrl, setLogoUrlDark, setFaviconUrl } = theme;
  const { control, getValues, reset } = useZodForm(uiThemeSchema, { defaultValues: toUIThemeFields() });
  const { field: logoUrl } = useController({ control, name: "logoUrl" });
  const { field: logoUrlDark } = useController({ control, name: "logoUrlDark" });
  const { field: faviconUrl } = useController({ control, name: "faviconUrl" });
  const [loading, setLoading] = useState(false);
  const [uploadsInFlight, setUploadsInFlight] = useState(0);
  const trackUpload = (uploading: boolean) => setUploadsInFlight((count) => count + (uploading ? 1 : -1));
  const busy = loading || uploadsInFlight > 0;
  const { data: uiSettings } = useUISettings();
  const uploadsAvailable = uiSettings?.ui_theme_image_uploads_available === true;

  useEffect(() => {
    if (accessToken) {
      fetchThemeSettings();
    }
  }, [accessToken]);

  const fetchThemeSettings = async () => {
    try {
      const proxyBaseUrl = getProxyBaseUrl();
      const url = proxyBaseUrl ? `${proxyBaseUrl}/get/ui_theme_settings` : "/get/ui_theme_settings";
      const response = await fetch(url, {
        method: "GET",
        headers: {
          [getGlobalLitellmHeaderName()]: `Bearer ${accessToken}`,
          "Content-Type": "application/json",
        },
      });
      if (response.ok) {
        const data = await response.json();
        const images = resolveThemeImages(data, proxyBaseUrl);
        reset(toUIThemeFields(data.values));
        setLogoUrl(images.logoUrl);
        setLogoUrlDark(images.logoUrlDark);
        setFaviconUrl(images.faviconUrl);
      }
    } catch (error) {
      console.error("Error fetching theme settings:", error);
    }
  };

  const handleSave = async () => {
    const draft = uiThemeSchema.safeParse(getValues());
    if (!draft.success) return;
    const payload = toUIThemeUpdate(draft.data);
    setLoading(true);
    try {
      const proxyBaseUrl = getProxyBaseUrl();
      const url = proxyBaseUrl ? `${proxyBaseUrl}/update/ui_theme_settings` : "/update/ui_theme_settings";
      const response = await fetch(url, {
        method: "PATCH",
        headers: {
          [getGlobalLitellmHeaderName()]: `Bearer ${accessToken}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify(payload),
      });
      if (response.ok) {
        toast.success(t("uiTheme.settings.toasts.updated"));
        const savedSettings = {
          values: payload,
          logo_url_via_proxy: isUploadedThemeImage(payload.logo_url),
          logo_url_dark_via_proxy: isUploadedThemeImage(payload.logo_url_dark),
          favicon_url_via_proxy: isUploadedThemeImage(payload.favicon_url),
        };
        const saved = resolveThemeImages(savedSettings, proxyBaseUrl);
        setLogoUrl(keepUploadPreview(theme.logoUrl, payload.logo_url, saved.logoUrl));
        setLogoUrlDark(keepUploadPreview(theme.logoUrlDark, payload.logo_url_dark, saved.logoUrlDark));
        setFaviconUrl(keepUploadPreview(theme.faviconUrl, payload.favicon_url, saved.faviconUrl));
      } else {
        throw new Error("Failed to update settings");
      }
    } catch (error) {
      console.error("Error updating theme settings:", error);
      toast.fromError(t("uiTheme.settings.toasts.updateFailed"));
    } finally {
      setLoading(false);
    }
  };

  const handleReset = async () => {
    const defaults = toUIThemeFields();
    reset(defaults);
    setLogoUrl(null);
    setLogoUrlDark(null);
    setFaviconUrl(null);
    setLoading(true);
    try {
      const proxyBaseUrl = getProxyBaseUrl();
      const url = proxyBaseUrl ? `${proxyBaseUrl}/update/ui_theme_settings` : "/update/ui_theme_settings";
      const response = await fetch(url, {
        method: "PATCH",
        headers: {
          [getGlobalLitellmHeaderName()]: `Bearer ${accessToken}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify(toUIThemeUpdate(defaults)),
      });
      if (response.ok) {
        toast.success(t("uiTheme.settings.toasts.reset"));
      } else {
        throw new Error("Failed to reset");
      }
    } catch (error) {
      console.error("Error resetting theme settings:", error);
      toast.fromError(t("uiTheme.settings.toasts.resetFailed"));
    } finally {
      setLoading(false);
    }
  };

  if (!accessToken) {
    return null;
  }

  return (
    <PageContent>
      <PageHeader>
        <PageHeaderTitle>
          <Palette />
          {t("uiTheme.settings.title")}
        </PageHeaderTitle>
        <PageHeaderDescription>{t("uiTheme.settings.description")}</PageHeaderDescription>
      </PageHeader>
      <Card className="w-full max-w-4xl">
        <CardContent className="space-y-6">
          <ThemeImageField
            id="ui-theme-logo-url"
            label={t("uiTheme.settings.logoUrl.label")}
            hint={t("uiTheme.settings.logoUrl.hint")}
            placeholder="https://example.com/logo.png"
            value={logoUrl.value}
            accessToken={accessToken}
            uploadsAvailable={uploadsAvailable}
            disabled={loading}
            onUploadingChange={trackUpload}
            onValueChange={(value, previewUrl) => {
              logoUrl.onChange(value);
              setLogoUrl(previewUrl);
            }}
          />
          <ThemeImageField
            id="ui-theme-logo-url-dark"
            label={t("uiTheme.settings.logoUrlDark.label")}
            hint={t("uiTheme.settings.logoUrlDark.hint")}
            placeholder="https://example.com/logo-dark.png"
            value={logoUrlDark.value}
            accessToken={accessToken}
            uploadsAvailable={uploadsAvailable}
            disabled={loading}
            onUploadingChange={trackUpload}
            onValueChange={(value, previewUrl) => {
              logoUrlDark.onChange(value);
              setLogoUrlDark(previewUrl);
            }}
          />
          <ThemeImageField
            id="ui-theme-favicon-url"
            label={t("uiTheme.settings.faviconUrl.label")}
            hint={t("uiTheme.settings.faviconUrl.hint")}
            placeholder="https://example.com/favicon.ico"
            value={faviconUrl.value}
            accessToken={accessToken}
            uploadsAvailable={uploadsAvailable}
            disabled={loading}
            onUploadingChange={trackUpload}
            onValueChange={(value, previewUrl) => {
              faviconUrl.onChange(value);
              setFaviconUrl(previewUrl);
            }}
          />
          <div className="flex gap-3 pt-4">
            <Button onClick={handleSave} disabled={busy}>
              {loading && <UiLoadingSpinner className="size-4" />}
              {t("uiTheme.settings.saveButton")}
            </Button>
            <Button variant="outline" onClick={handleReset} disabled={busy}>
              {loading && <UiLoadingSpinner className="size-4" />}
              {t("uiTheme.settings.resetButton")}
            </Button>
          </div>
        </CardContent>
      </Card>
    </PageContent>
  );
};

export default UIThemeSettings;
