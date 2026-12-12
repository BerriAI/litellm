"use client";

import { useTranslation } from "react-i18next";
import { useState } from "react";
import Link from "next/link";
import { PanelLeftClose, PanelLeftOpen } from "lucide-react";
import { useTheme } from "@/contexts/ThemeContext";
import { useControlPlane } from "@/contexts/ControlPlaneContext";
import { useHealthReadinessDetails } from "@/app/(dashboard)/hooks/healthReadiness/useHealthReadinessDetails";
import { getProxyBaseUrl } from "@/components/networking";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { SidebarHeader, useSidebar } from "@/components/ui/sidebar";
import { uiHref } from "@/utils/uiHref";
import { cn } from "@/lib/cva.config";
import { productNames } from "@/i18n/untranslated/productNames";

const LOGO_CLASS_NAME =
  "h-5 w-auto max-w-[150px] object-contain group-data-[collapsible=icon]:h-6 group-data-[collapsible=icon]:w-6";

function bundledLogoSrc(
  baseUrl: string,
  { dark, monogram, controlPlane }: { dark: boolean; monogram: boolean; controlPlane: boolean },
): string {
  if (controlPlane) {
    const suffix = dark ? "_dark" : "";
    return uiHref(`assets/logos/${monogram ? `litellm_monogram${suffix}.svg` : `litellm_logo${suffix}.png`}`);
  }
  const query = [dark && "theme=dark", monogram && "variant=monogram"].filter(Boolean).join("&");
  return `${baseUrl}/get_image${query ? `?${query}` : ""}`;
}

function SidebarLogo({
  custom,
  base,
  dark,
  collapsed,
  controlPlane,
}: {
  custom: (string | null | undefined)[];
  base: string;
  dark: boolean;
  collapsed: boolean;
  controlPlane: boolean;
}) {
  const [failed, setFailed] = useState<string[]>([]);
  const file = collapsed ? "litellm_monogram" : "litellm_logo";
  const bundled = uiHref(`assets/logos/${file}${dark ? "_dark" : ""}.${collapsed ? "svg" : "png"}`);
  const src = [...custom, bundledLogoSrc(base, { dark, monogram: collapsed, controlPlane }), bundled].find(
    (value) => value && !failed.includes(value),
  );
  const visibility = dark ? "hidden dark:block" : "dark:hidden";
  if (!src) return <span className={cn("font-semibold", visibility)}>{collapsed ? "L" : productNames.liteLLM}</span>;
  return (
    <img
      src={src}
      alt={dark ? "" : productNames.liteLLM}
      aria-hidden={dark || undefined}
      onError={() => setFailed((previous) => (previous.includes(src) ? previous : [...previous, src]))}
      className={cn(LOGO_CLASS_NAME, visibility)}
    />
  );
}

export function SidebarBrand({
  accessToken,
  homeHref = uiHref(""),
  homeLabel = "LiteLLM home",
}: {
  accessToken: string | null;
  homeHref?: string;
  homeLabel?: string;
}) {
  const { t } = useTranslation();
  const { state, isMobile, toggleSidebar, setOpenMobile } = useSidebar();
  const collapsed = state === "collapsed" && !isMobile;
  const { logoUrl, logoUrlDark } = useTheme();
  const session = useControlPlane();
  const { data: healthData } = useHealthReadinessDetails(session ? null : accessToken);
  const version = session ? session.version : healthData?.litellm_version;
  const baseUrl = getProxyBaseUrl();
  return (
    <SidebarHeader className="h-14 flex-none border-b border-border p-3 group-data-[collapsible=icon]:h-auto group-data-[collapsible=icon]:py-2">
      <div className="flex items-center justify-between gap-2 group-data-[collapsible=icon]:flex-col group-data-[collapsible=icon]:gap-1">
        <div className="flex min-w-0 items-center gap-2">
          <Link
            href={homeHref}
            onClick={() => setOpenMobile(false)}
            className="flex shrink-0 items-center"
            aria-label={homeLabel}
          >
            <SidebarLogo
              custom={[logoUrl]}
              base={baseUrl}
              dark={false}
              collapsed={collapsed}
              controlPlane={!!session}
            />
            <SidebarLogo
              custom={[logoUrlDark, logoUrl]}
              base={baseUrl}
              dark
              collapsed={collapsed}
              controlPlane={!!session}
            />
          </Link>
          {version && (
            <Badge
              variant="outline"
              render={<a href="https://docs.litellm.ai/release_notes" target="_blank" rel="noopener noreferrer" />}
              title={`v${version}`}
              className="min-w-0 shrink px-1.5 py-0 font-mono text-[10px] font-medium text-muted-foreground group-data-[collapsible=icon]:hidden"
            >
              <span className="truncate">v{version}</span>
            </Badge>
          )}
        </div>
        <Button
          variant="ghost"
          size="icon-sm"
          onClick={toggleSidebar}
          aria-expanded={!collapsed}
          aria-label={collapsed ? t("shell.navbar.expandSidebar") : t("shell.navbar.collapseSidebar")}
          className="flex-none text-muted-foreground group-data-[collapsible=icon]:size-9"
        >
          {collapsed ? <PanelLeftOpen /> : <PanelLeftClose />}
        </Button>
      </div>
    </SidebarHeader>
  );
}
