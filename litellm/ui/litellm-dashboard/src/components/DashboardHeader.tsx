"use client";

import type { ReactNode } from "react";
import ThemeToggle from "@/components/ThemeToggle/ThemeToggle";
import { usePathname } from "next/navigation";
import { useTerminology } from "@/contexts/TerminologyContext";
import { getBreadcrumb } from "@/components/LeftNav";
import { CommandPaletteTrigger } from "@/components/CommandPalette/CommandPaletteTrigger";
import { DashboardCommunityLinks } from "@/components/Navbar/DashboardResources";
import { NotificationsBell } from "@/components/Navbar/NotificationsBell/NotificationsBell";
import WorkerDropdown from "@/components/Navbar/WorkerDropdown/WorkerDropdown";
import { useWorker } from "@/hooks/useWorker";
import { clearTokenCookies } from "@/utils/cookieUtils";
import { clearStoredReturnUrl, getLoginUrl } from "@/utils/returnUrlUtils";
import { useControlPlane } from "@/contexts/ControlPlaneContext";
import { useTranslation } from "react-i18next";
import { ChevronDownIcon } from "lucide-react";

export function DashboardHeader({
  accessToken,
  title: pageTitle,
  workspace = "gateway",
  navigationTrigger,
  deploymentHealth,
  deploymentHealthLink,
}: {
  accessToken: string | null;
  title?: string;
  workspace?: "gateway" | "chat";
  navigationTrigger?: ReactNode;
  deploymentHealth?: ReactNode;
  deploymentHealthLink?: ReactNode;
}) {
  const term = useTerminology();
  const { t } = useTranslation();
  const controlPlane = useControlPlane();
  const { title } = getBreadcrumb(usePathname());
  const { isControlPlane, selectedWorker } = useWorker();
  const isGatewayWorkspace = workspace === "gateway";
  const hasSelectedWorker = isControlPlane && selectedWorker !== null;
  const showWorkerSelector = !controlPlane && isGatewayWorkspace && hasSelectedWorker;
  const handleWorkerSwitch = (workerId: string) => {
    clearTokenCookies();
    clearStoredReturnUrl();
    localStorage.removeItem("litellm_selected_worker_id");
    localStorage.removeItem("litellm_worker_url");
    window.location.href = `${getLoginUrl()}?worker=${encodeURIComponent(workerId)}`;
  };
  return (
    <header className="@container h-14 shrink-0 border-b border-border bg-background px-3 sm:px-5">
      <div className="flex h-full items-center gap-3">
        <div className="flex min-w-0 flex-1 items-center gap-2">
          {navigationTrigger}
          <h1 className="truncate text-sm font-medium">{pageTitle ?? term(title)}</h1>
        </div>
        {isGatewayWorkspace && <CommandPaletteTrigger className="hidden w-56 @min-[640px]:flex @min-[1000px]:w-80" />}
        <div className="flex shrink-0 items-center justify-end gap-1">
          {controlPlane && <ControlPlaneModeSelector />}
          {isGatewayWorkspace && <CommandPaletteTrigger mobile className="size-9 @min-[640px]:hidden" />}
          {showWorkerSelector && (
            <>
              <div className="@min-[840px]:hidden">
                <WorkerDropdown compact onWorkerSwitch={handleWorkerSwitch} />
              </div>
              <div className="hidden @min-[840px]:block">
                <WorkerDropdown onWorkerSwitch={handleWorkerSwitch} />
              </div>
            </>
          )}
          <DashboardCommunityLinks
            className={showWorkerSelector ? "hidden @min-[840px]:flex" : "hidden @min-[400px]:flex"}
          />
          <ThemeToggle />
          {deploymentHealth}
          <NotificationsBell
            accessToken={controlPlane ? null : accessToken}
            deploymentHealthLink={deploymentHealthLink}
          />
        </div>
      </div>
    </header>
  );
}

export function ControlPlaneModeSelector() {
  const { t } = useTranslation();
  const controlPlane = useControlPlane();
  if (!controlPlane) return null;
  const { fleetPages, options, select, selected } = controlPlane;
  const emptyLabel = fleetPages.length ? t("controlPlane.fleetMode") : t("controlPlane.noDataplanesAvailable");
  const selectedLabel = options.find(({ id }) => id === selected)?.label ?? emptyLabel;
  return (
    <div className="relative min-w-0">
      <select
        aria-label={t("controlPlane.dashboardMode")}
        className="h-9 max-w-40 field-sizing-content appearance-none truncate rounded-md border border-input bg-background bg-none ps-2 pe-8 text-sm sm:max-w-64"
        title={selectedLabel}
        value={selected ?? ""}
        disabled={!options.length && !fleetPages.length}
        onChange={(event) => select(event.target.value || null)}
      >
        {(fleetPages.length > 0 || options.length === 0) && <option value="">{emptyLabel}</option>}
        {options.map(({ id, label }) => (
          <option key={id} value={id}>
            {label}
          </option>
        ))}
      </select>
      <ChevronDownIcon
        aria-hidden="true"
        className="pointer-events-none absolute end-2 top-1/2 size-4 -translate-y-1/2"
      />
    </div>
  );
}
