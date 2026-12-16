"use client";

import { PageContent } from "@/components/shared/Page";
import { PageHeader, PageHeaderTitle, PageHeaderDescription } from "@/components/shared/PageHeader";

import { useMemo } from "react";
import { ChevronDown, Plus } from "lucide-react";
import { parseAsString, useQueryStates } from "nuqs";
import { useQueryClient } from "@tanstack/react-query";
import type { ParseKeys } from "i18next";
import { useTranslation } from "react-i18next";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { useTeams } from "@/app/(dashboard)/hooks/teams/useTeams";
import { useUISettings } from "@/app/(dashboard)/hooks/uiSettings/useUISettings";
import { useUrlTab } from "@/hooks/useUrlTab";
import { all_admin_roles, internalUserRoles } from "@/utils/roles";
import { autoRouterCreationScope, canCreateModels } from "@/utils/modelPermissions";
import BetaBadge from "@/components/BetaBadge";
import ModelInfoView from "@/components/model_info_view";
import TeamInfoView from "@/components/team/TeamInfo";
import { useModelDetailRouting } from "@/app/(dashboard)/models-and-endpoints/detailNavigation";
import { useModelDashboardData } from "@/app/(dashboard)/models-and-endpoints/useModelDashboardData";
import AllModelsPanel from "@/app/(dashboard)/models-and-endpoints/panels/AllModelsPanel";
import AutoRoutersTabPanel from "@/app/(dashboard)/models-and-endpoints/panels/AutoRoutersTabPanel";
import AddModelPanel from "@/app/(dashboard)/models-and-endpoints/panels/AddModelPanel";
import LlmCredentialsPanel from "@/app/(dashboard)/models-and-endpoints/panels/LlmCredentialsPanel";
import UpstreamProxiesPanel from "@/app/(dashboard)/models-and-endpoints/panels/UpstreamProxiesPanel";
import PassThroughPanel from "@/app/(dashboard)/models-and-endpoints/panels/PassThroughPanel";
import HealthStatusPanel from "@/app/(dashboard)/models-and-endpoints/panels/HealthStatusPanel";
import ModelRetrySettingsPanel from "@/app/(dashboard)/models-and-endpoints/panels/ModelRetrySettingsPanel";
import ModelGroupAliasPanel from "@/app/(dashboard)/models-and-endpoints/panels/ModelGroupAliasPanel";
import AccessGroupBudgetsPanel from "@/app/(dashboard)/models-and-endpoints/panels/AccessGroupBudgetsPanel";
import PriceDataPanel from "@/app/(dashboard)/models-and-endpoints/panels/PriceDataPanel";
import { Button } from "@/components/ui/button";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { ControlPlaneActionTooltip } from "@/components/ControlPlaneShared";
import { useControlPlane } from "@/contexts/ControlPlaneContext";

const MODEL_TAB_SLUGS = [
  "add",
  "auto-routers",
  "llm-credentials",
  "upstream-proxies",
  "pass-through",
  "health",
  "retry-settings",
  "model-group-alias",
  "access-group-budgets",
  "price-data",
] as const;

type ModelTabSlug = (typeof MODEL_TAB_SLUGS)[number];

const BASE_TAB_KEY = "all-models";

const TAB_KEYS = [BASE_TAB_KEY, ...MODEL_TAB_SLUGS] as const;

const SETTINGS_SLUGS: readonly string[] = ["retry-settings", "model-group-alias", "access-group-budgets", "price-data"];

const PREFILL_URL_PARAMS = { provider: parseAsString, litellm_model: parseAsString };

const TAB_LABELS: Record<ModelTabSlug, ParseKeys> = {
  add: "modelsAndEndpoints.page.tabs.add",
  "auto-routers": "modelsAndEndpoints.page.tabs.autoRouters",
  "llm-credentials": "modelsAndEndpoints.page.tabs.llmCredentials",
  "upstream-proxies": "modelsAndEndpoints.page.tabs.upstreamProxies",
  "pass-through": "modelsAndEndpoints.page.tabs.passThrough",
  health: "modelsAndEndpoints.page.tabs.health",
  "retry-settings": "modelsAndEndpoints.page.tabs.retrySettings",
  "model-group-alias": "modelsAndEndpoints.page.tabs.modelGroupAlias",
  "access-group-budgets": "modelsAndEndpoints.page.tabs.accessGroupBudgets",
  "price-data": "modelsAndEndpoints.page.tabs.priceData",
};

const renderPanel = (key: string) => {
  switch (key) {
    case BASE_TAB_KEY:
      return <AllModelsPanel />;
    case "auto-routers":
      return <AutoRoutersTabPanel />;
    case "add":
      return <AddModelPanel />;
    case "llm-credentials":
      return <LlmCredentialsPanel />;
    case "upstream-proxies":
      return <UpstreamProxiesPanel />;
    case "pass-through":
      return <PassThroughPanel />;
    case "health":
      return <HealthStatusPanel />;
    case "retry-settings":
      return <ModelRetrySettingsPanel />;
    case "model-group-alias":
      return <ModelGroupAliasPanel />;
    case "access-group-budgets":
      return <AccessGroupBudgetsPanel />;
    case "price-data":
      return <PriceDataPanel />;
    default:
      return null;
  }
};

export default function ModelsAndEndpointsPage() {
  const { t } = useTranslation();
  const controlPlane = useControlPlane();
  const { accessToken, userRole, userId: userID, premiumUser, isViewOnly } = useAuthorized();
  const { data: teams } = useTeams();
  const { data: uiSettings } = useUISettings();
  const queryClient = useQueryClient();
  const { modelId, teamId, close } = useModelDetailRouting();
  const { availableModelAccessGroups, allModelsOnProxy } = useModelDashboardData();

  const [requestedTab, setRequestedTab] = useUrlTab(TAB_KEYS, BASE_TAB_KEY);
  const [, setPrefillParams] = useQueryStates(PREFILL_URL_PARAMS);

  const isInternalUser = userRole && internalUserRoles.includes(userRole);
  const canCreate = canCreateModels(
    { userRole, userID, isViewOnly },
    {
      teams: teams ?? null,
      disabledForInternalUsers:
        isInternalUser === true && uiSettings?.values?.disable_model_add_for_internal_users === true,
    },
  );
  const isAdmin = all_admin_roles.includes(userRole);
  const canViewAutoRouters =
    autoRouterCreationScope(
      { userRole, userID, isViewOnly },
      { teams: teams ?? null, disabledForInternalUsers: false },
    ) !== "forbidden";

  const visibleSlugs = useMemo<Array<"" | ModelTabSlug>>(
    () => [
      "",
      ...(canCreate ? (["add"] as const) : []),
      ...(isAdmin || canViewAutoRouters ? (["auto-routers"] as const) : []),
      // effectiveSessionRole reports proxy_admin_viewer as "Admin", so isAdmin alone would show a
      // viewer these write-only panels; only the raw-role isViewOnly separates them. Health Status
      // stays: it is the bucket's one read view, and viewers keep read parity with admins.
      ...(!isViewOnly && (isAdmin || isInternalUser) ? (["llm-credentials"] as const) : []),
      ...(isAdmin ? (["upstream-proxies"] as const) : []),
      ...(isAdmin && !isViewOnly ? (["pass-through"] as const) : []),
      ...(isAdmin ? (["health"] as const) : []),
      ...(isAdmin && !isViewOnly
        ? (["retry-settings", "model-group-alias", "access-group-budgets", "price-data"] as const)
        : []),
    ],
    [canCreate, canViewAutoRouters, isAdmin, isInternalUser, isViewOnly],
  );

  const visibleKeys: readonly string[] = visibleSlugs.map((slug) => slug || BASE_TAB_KEY);
  const isUnsupported = (key: string) =>
    Boolean(controlPlane && ["pass-through", "retry-settings", "model-group-alias", "price-data"].includes(key));
  const activeKey = visibleKeys.includes(requestedTab) && !isUnsupported(requestedTab) ? requestedTab : BASE_TAB_KEY;
  const primarySlugs = visibleSlugs.filter((slug) => slug !== "add" && !SETTINGS_SLUGS.includes(slug));
  const settingsSlugs = visibleSlugs.filter((slug) => SETTINGS_SLUGS.includes(slug));
  const activeSetting = settingsSlugs.find((slug) => slug === activeKey);

  const handleTabChange = (key: string) => {
    const next = TAB_KEYS.find((tabKey) => tabKey === key);
    if (next === undefined) {
      return;
    }
    setRequestedTab(next);
    void setPrefillParams({ provider: null, litellm_model: null });
  };

  const handleAddModel = () => handleTabChange("add");

  const allModelsLabel = isAdmin
    ? t("modelsAndEndpoints.page.tabs.deployedModels")
    : t("modelsAndEndpoints.page.tabs.yourModels");
  const tabLabel = (slug: "" | ModelTabSlug): React.ReactNode => {
    if (!slug) return allModelsLabel;
    if (slug === "auto-routers" || slug === "access-group-budgets") {
      return (
        <span className="flex items-center gap-2">
          {t(TAB_LABELS[slug])} <BetaBadge />
        </span>
      );
    }
    return t(TAB_LABELS[slug]);
  };

  const invalidateModels = () => queryClient.invalidateQueries({ queryKey: ["models", "list"] });

  if (teamId) {
    return (
      <TeamInfoView
        framed
        teamId={teamId}
        onClose={close}
        accessToken={accessToken}
        is_team_admin={userRole === "Admin" && !isViewOnly}
        is_proxy_admin={userRole === "Admin" && !isViewOnly}
        userModels={allModelsOnProxy}
        editTeam={false}
        onUpdate={invalidateModels}
        premiumUser={premiumUser}
      />
    );
  }

  return (
    <PageContent>
      <PageHeader
        aside={
          !modelId && canCreate ? (
            <Button onClick={handleAddModel} aria-pressed={activeKey === "add"}>
              <Plus />
              {t("modelsAndEndpoints.page.tabs.add")}
            </Button>
          ) : undefined
        }
      >
        <PageHeaderTitle>{t("modelsAndEndpoints.page.title")}</PageHeaderTitle>
        <PageHeaderDescription>
          {t(isAdmin ? "modelsAndEndpoints.page.adminDescription" : "modelsAndEndpoints.page.userDescription")}
        </PageHeaderDescription>
      </PageHeader>

      {modelId ? (
        <ModelInfoView
          modelId={modelId}
          onClose={close}
          accessToken={accessToken}
          userID={userID}
          userRole={userRole}
          isViewOnly={isViewOnly}
          onModelUpdate={invalidateModels}
          modelAccessGroups={availableModelAccessGroups}
        />
      ) : (
        <Tabs value={activeKey} onValueChange={handleTabChange} className="gap-6">
          <div className="flex min-w-0 items-center gap-3 border-b">
            <div className="min-w-0 flex-1 overflow-x-auto pb-1">
              <TabsList variant="line" className="w-max justify-start gap-4">
                {primarySlugs.map((slug) => {
                  const key = slug || BASE_TAB_KEY;
                  const blocked = isUnsupported(key);
                  return (
                    <ControlPlaneActionTooltip
                      key={key}
                      reason={blocked ? t("controlPlane.actionUnavailable") : undefined}
                    >
                      <TabsTrigger value={key} className="flex-none" disabled={blocked}>
                        {tabLabel(slug)}
                      </TabsTrigger>
                    </ControlPlaneActionTooltip>
                  );
                })}
              </TabsList>
            </div>
            {settingsSlugs.length > 0 && (
              <DropdownMenu>
                <DropdownMenuTrigger render={<Button variant={activeSetting ? "secondary" : "ghost"} size="sm" />}>
                  <span className="max-w-48 truncate">
                    {activeSetting ? tabLabel(activeSetting) : t("shell.nav.items.settings")}
                  </span>
                  <ChevronDown />
                </DropdownMenuTrigger>
                <DropdownMenuContent align="end" className="w-72">
                  <DropdownMenuRadioGroup value={activeKey} onValueChange={handleTabChange}>
                    {settingsSlugs.map((slug) => (
                      <DropdownMenuRadioItem key={slug} value={slug} disabled={isUnsupported(slug)}>
                        {tabLabel(slug)}
                      </DropdownMenuRadioItem>
                    ))}
                  </DropdownMenuRadioGroup>
                </DropdownMenuContent>
              </DropdownMenu>
            )}
          </div>
          {visibleSlugs.map((slug) => {
            const key = slug || BASE_TAB_KEY;
            if (isUnsupported(key)) return null;
            return (
              <TabsContent key={key} value={key} aria-label={slug ? t(TAB_LABELS[slug]) : allModelsLabel}>
                {renderPanel(key)}
              </TabsContent>
            );
          })}
        </Tabs>
      )}
    </PageContent>
  );
}
