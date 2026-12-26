/**
 * New Usage Page
 *
 * Uses the new `/user/daily/activity` endpoint to get daily activity data for a user.
 *
 * Works at 1m+ spend logs, by querying an aggregate table instead.
 */

import { AlertTriangle, BarChart3, Check, ChevronDown, Download, Link2, Search, X } from "lucide-react";
import { useQueryStates } from "nuqs";
import type { DateRangePickerValue } from "@/components/shared/date_picker_types";
import BetaBadge from "@/components/BetaBadge";
import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Trans, useTranslation } from "react-i18next";

import { StackedUsageChart } from "@/components/shared/charts";
import { Alert, AlertAction, AlertDescription, AlertTitle } from "@/components/shared/Alert";
import { ErrorState } from "@/components/shared/ErrorState";
import { PageContent } from "@/components/shared/Page";
import { PageHeader, PageHeaderTitle, PageHeaderDescription, PageHeaderControls } from "@/components/shared/PageHeader";
import { ProviderLogo } from "@/components/molecules/models/ProviderLogo";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { InputGroup, InputGroupAddon, InputGroupButton, InputGroupInput } from "@/components/ui/input-group";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { cn } from "@/lib/cva.config";

import { useAgents } from "@/app/(dashboard)/hooks/agents/useAgents";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { useCurrentUser } from "@/app/(dashboard)/hooks/users/useCurrentUser";
import { useControlPlane } from "@/contexts/ControlPlaneContext";
import { ControlPlaneActionTooltip } from "@/components/ControlPlaneShared";
import useIsOrgAdmin from "@/app/(dashboard)/hooks/useIsOrgAdmin";
import { useOrganizations } from "@/app/(dashboard)/hooks/organizations/useOrganizations";
import i18n from "@/i18n/i18n";
import { toast } from "@/lib/toast";
import { hasCapability } from "@/utils/capabilities";
import { copyToClipboard } from "@/utils/dataUtils";
import { hasProxyWideSpendView, internalUserRoles, isProxyAdminRole } from "@/utils/roles";
import { ActivityMetrics, processActivityData } from "@/components/activity_metrics";
import CloudZeroExportModal from "@/components/cloudzero_export_modal";
import UserDropdown from "@/components/common_components/UserDropdown";
import EntityUsageExportModal from "@/components/EntityUsageExport";
import type { EntityType } from "@/components/EntityUsageExport/types";
import KeyActivityPanel from "@/components/UsagePage/components/KeyActivityPanel";
import TopUsersView from "@/components/UsagePage/components/TopUsersView";
import UserActivityPanel from "@/components/UsagePage/components/UserActivityPanel";
import { filterModelActivity } from "@/components/UsagePage/modelActivityFilter";
import { Team } from "@/components/key_team_helpers/key_list";
import {
  gatewayDailyActivityCall,
  Organization,
  requestErrorActivityCall,
  tagListCall,
  type UserInfoV2Response,
  userDailyActivityUserPageCall,
} from "@/components/networking";
import AdvancedDatePicker from "@/components/shared/advanced_date_picker";
import { Tag } from "@/components/tag_management/types";
import UserAgentActivity from "@/components/user_agent_activity";
import { useAggregatedDailyActivity } from "../hooks/useAggregatedDailyActivity";
import { ENTITY_API } from "./EntityUsage/entityFetchFns";
import {
  EMPTY_DAILY_ACTIVITY_METADATA,
  toDailyData,
  type DailyActivityRequest,
} from "@/components/UsagePage/dailyActivityApi";
import { keyDetailFromResponse, overallUsageMetrics } from "@/components/UsagePage/keyActivityData";
import {
  fetchedRangeKey,
  selectForRange,
  selectGatewayActivity,
  topGatewayRoutes,
  type FetchedForRange,
  type FetchedGatewayActivity,
  type GatewayActivity,
} from "./gatewayActivity";
import ErrorsTab from "./errors/ErrorsTab";
import type { RequestErrorActivity } from "./errors/errorsData";
import EndpointUsage from "./EndpointUsage/EndpointUsage";
import EntityUsage, { EntityList } from "./EntityUsage/EntityUsage";
import ModelViewToggle, { ModelViewType } from "./ModelViewToggle";
import TopKeyView, { type TopKeyItem } from "@/components/UsagePage/components/EntityUsage/TopKeyView";
import { getGlobalTopKeys } from "./EntityUsage/entityUsageAggregations";
import { AriaUsageTrigger } from "@/components/liteadmin/LiteAdmin";
import {
  usePromptCacheAlertsEnabled,
  useSpendReconciliationEnabled,
} from "@/app/(dashboard)/hooks/uiSettings/useExperimentalCostFeatures";
import ProviderCostReconciliation from "./ProviderCostReconciliation/ProviderCostReconciliation";
import { allowedUsageOptions, UsageViewSelect } from "./UsageViewSelect/UsageViewSelect";
import UserRecordLink from "./UserRecordLink";
import {
  CLIENT_USAGE_VIEWS,
  cleanUsageUrl,
  clientDateRangeFromParams,
  clientDateRangePatch,
  clientPanelPatch,
  dateRangeFromParams,
  defaultUsageDateRange,
  dateRangePatch,
  entitySelectionPatch,
  selectedEntitiesFromParams,
  DEFAULT_USAGE_VIEW,
  usageTabFromParams,
  usageTabPatch,
  usageUrlParsers,
  usageViewFromParams,
  usageViewPatch,
  type UsageTab,
} from "../usageUrlState";
import { overviewTotals, providerSpendRows } from "./overview/overviewData";
import { useClientUsage } from "../hooks/useClientUsage";
import TopAgents from "./overview/TopAgents";
import { parseUsageClient, topAgents, type AgentRow } from "./overview/agentCatalog";
import ClientUsagePanel from "./ClientUsagePanel";
import { resolveClientUsageScope } from "../hooks/clientUsageScope";
import { useUsagePanelContext } from "../hooks/useUsagePanelContext";
import ClientUsageSelect from "./ClientUsageSelect";
import SpendByProvider from "./EntityUsage/SpendByProvider";
import TopTeams from "./overview/TopTeams";
import SubscriptionCosts from "./SubscriptionCost/SubscriptionCosts";
import { useTagSummary } from "@/app/(dashboard)/hooks/tags/useTagSummary";
import { Panel, Segmented } from "./overview/Primitives";
import UsageOverview from "./overview/UsageOverview";
import PromptCachingTab from "./promptCaching/PromptCachingTab";
import { computePromptCachingAnalytics } from "./promptCaching/promptCachingData";

const GATEWAY_ENDPOINT_COLORS = ["#2b3fd6", "#ef4444"];

const ownSpendBudget = (
  user: Pick<UserInfoV2Response, "effective_max_budget" | "max_budget" | "budget_limits">,
): number | null | undefined => {
  const maxBudget = user.effective_max_budget ?? user.max_budget ?? null;
  if (maxBudget === null && (user.budget_limits?.length ?? 0) > 0) return undefined;
  return maxBudget;
};

interface UsagePageProps {
  teams: Team[];
  organizations: Organization[];
  teamsLoading?: boolean;
  defaultTimeRange?: string;
}

const UsagePage: React.FC<UsagePageProps> = ({ teams, organizations, teamsLoading = false, defaultTimeRange }) => {
  const { t } = useTranslation();
  const { accessToken, userRole, userId: userID, premiumUser, isViewOnly, isLoading: authLoading } = useAuthorized();
  const [gatewayActivityData, setGatewayActivityData] = useState<FetchedGatewayActivity | null>(null);

  const defaultRange = useMemo(() => defaultUsageDateRange(defaultTimeRange), [defaultTimeRange]);

  const [urlParams, setUrlParams] = useQueryStates(usageUrlParsers);
  const { range, from, to } = urlParams;
  const dateValue = useMemo<DateRangePickerValue>(
    () => dateRangeFromParams({ range, from, to }) ?? defaultRange.value,
    [range, from, to, defaultRange],
  );

  const presetShortLabel = range ?? (from === null && to === null ? defaultRange.preset : null);

  const { client_range, client_from, client_to } = urlParams;
  const clientDateValue = useMemo<DateRangePickerValue>(
    () => clientDateRangeFromParams({ client_range, client_from, client_to }) ?? dateValue,
    [client_range, client_from, client_to, dateValue],
  );
  const clientStartTime = clientDateValue.from ?? null;
  const clientEndTime = clientDateValue.to ?? null;
  const clientInheritsRange =
    clientStartTime?.getTime() === dateValue.from?.getTime() && clientEndTime?.getTime() === dateValue.to?.getTime();

  const [fetchedTags, setFetchedTags] = useState<FetchedForRange<EntityList[]> | null>(null);
  const { data: agentsResponse } = useAgents();
  const { data: currentUser } = useCurrentUser();
  const isAdmin = hasProxyWideSpendView(userRole);
  const controlPlane = useControlPlane();
  const canViewErrors = isAdmin && !controlPlane;
  const canViewTagUsage = isAdmin || internalUserRoles.includes(userRole || "");
  const isOrgAdmin = useIsOrgAdmin();
  const canViewAgentUsage = hasCapability(userRole, "viewAgentUsage");
  const allowedViews = useMemo(
    () => allowedUsageOptions(userRole, canViewTagUsage, isOrgAdmin),
    [userRole, canViewTagUsage, isOrgAdmin],
  );

  const [modelViewType, setModelViewType] = useState<ModelViewType>("groups");
  const [modelQuery, setModelQuery] = useState("");
  const [cacheAlertThreshold, setCacheAlertThreshold] = useState<number>(20);
  const [isCloudZeroModalOpen, setIsCloudZeroModalOpen] = useState(false);
  const [isGlobalExportModalOpen, setIsGlobalExportModalOpen] = useState(false);
  const selectedUsageView = usageViewFromParams(urlParams);
  const spendReconciliationEnabled = useSpendReconciliationEnabled();
  const promptCacheAlertsEnabled = usePromptCacheAlertsEnabled();
  const disabledTabs = useMemo(
    () => [
      ...(spendReconciliationEnabled ? [] : (["reconciliation"] as const)),
      ...(promptCacheAlertsEnabled ? [] : (["prompt-caching"] as const)),
    ],
    [spendReconciliationEnabled, promptCacheAlertsEnabled],
  );
  const selectedTab = usageTabFromParams(urlParams, isAdmin, canViewErrors, disabledTabs);
  const usageView = allowedViews.includes(selectedUsageView) ? selectedUsageView : DEFAULT_USAGE_VIEW;

  const selectedClient = CLIENT_USAGE_VIEWS.includes(usageView) ? urlParams.client : null;

  const { pageRef, remember: rememberUsageContext } = useUsagePanelContext(selectedClient !== null);

  const [showCredentialBanner, setShowCredentialBanner] = useState(true);
  const [topKeysLimit, setTopKeysLimit] = useState<number>(5);
  // For non-admins or "my-usage" view, always pass their own user_id
  const effectiveUserId = usageView === "my-usage" || !isAdmin ? userID || null : urlParams.user;

  const clientScopeInput = {
    userId: userID,
    userRole,
    teams,
    requestedTeamId: urlParams.client_team,
    requestedUserId: urlParams.client_user ?? (urlParams.client_team ? null : effectiveUserId),
    ownUsage: usageView === "my-usage",
  };
  const clientScope = resolveClientUsageScope(clientScopeInput);
  const clientTeamId = usageView === "my-usage" ? null : urlParams.client_team || null;
  const clientUserId = clientScope.scope?.userId ?? (clientTeamId ? urlParams.client_user || null : null);
  const canViewTeamClients = clientScope.administeredTeams.length > 0;
  const openClientPanel = (client: typeof selectedClient) => {
    rememberUsageContext();
    const initialTeam = usageView === "team" ? urlParams.team[0] ?? clientScope.administeredTeams[0]?.value : null;
    void setUrlParams(
      { ...clientPanelPatch(client), client_team: client ? initialTeam ?? null : null },
      { scroll: false },
    );
  };

  const { isLoading: organizationsLoading } = useOrganizations();
  const authorizationSettled = !authLoading && userRole !== null;
  const accessSettled = authorizationSettled && !organizationsLoading && !teamsLoading;
  useEffect(() => {
    if (!accessSettled) return;
    const cleanup = cleanUsageUrl(urlParams, { allowedViews, isAdmin, canViewTeamClients });
    if (!cleanup) return;
    if (cleanup.deniedAccess) toast.warning(i18n.t("usage.pageView.accessDenied"), { id: "usage-url-access-denied" });
    void setUrlParams(cleanup.patch);
  }, [accessSettled, urlParams, allowedViews, isAdmin, canViewTeamClients, setUrlParams]);

  const entitySelection = (entityType: EntityType) => ({
    selectedEntities: selectedEntitiesFromParams(urlParams, entityType),
    onSelectedEntitiesChange: (ids: readonly string[]) => void setUrlParams(entitySelectionPatch(entityType, ids)),
  });

  const startTime = useMemo(() => (dateValue.from ? new Date(dateValue.from) : null), [dateValue.from]);
  const endTime = useMemo(() => (dateValue.to ? new Date(dateValue.to) : null), [dateValue.to]);
  // Stamped and selected during render like the request tiles below: the tag
  // filter reads "no tags" from an empty list, so a list left over from the
  // previous range would state that about a range nobody has measured yet.
  const currentTagRangeKey = fetchedRangeKey(startTime, endTime);
  const allTags = selectForRange(fetchedTags, currentTagRangeKey);

  useEffect(() => {
    if (!accessToken) return;
    let cancelled = false;
    (async () => {
      try {
        const tags = await tagListCall(accessToken, startTime, endTime);
        if (cancelled) return;
        setFetchedTags({
          rangeKey: currentTagRangeKey,
          value: Object.values(tags).map((tag: Tag) => ({
            label: tag.name,
            value: tag.name,
          })),
        });
      } catch (e) {
        if (!cancelled) {
          console.error("Failed to fetch tag list", e);
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [accessToken, startTime, endTime, currentTagRangeKey]);

  // Everything the request tiles read is stamped with the range it answers and
  // selected during render, rather than cleared in an effect. An effect runs
  // after the render that follows a date change, so state cleared there is one
  // render too late: that render still holds the previous range's numbers and
  // can paint them. One source is not enough, since the tiles read the gateway
  // counts, fall through to the aggregate, and fall through again to the
  // paginated pages, so a stamp on any one of them is escaped by the next.
  const currentGatewayRangeKey = fetchedRangeKey(startTime, endTime);

  const reconciliationSelected =
    (usageView === "global" || usageView === "my-usage") && selectedTab === "reconciliation";
  const dailyActivityRequest = useMemo<DailyActivityRequest | null>(
    () =>
      accessToken && startTime && endTime
        ? {
            accessToken,
            startTime,
            endTime,
            entityIds: effectiveUserId ? [effectiveUserId] : null,
          }
        : null,
    [accessToken, startTime, endTime, effectiveUserId],
  );
  const {
    data: aggregatedRaw,
    loading: aggregatedLoading,
    failed: aggregatedFailed,
    errorMessage: aggregatedError,
    reload: reloadAggregated,
  } = useAggregatedDailyActivity({
    fetch: (signal) => ENTITY_API.user.aggregated({ ...(dailyActivityRequest as DailyActivityRequest), signal }),
    enabled: dailyActivityRequest !== null && !reconciliationSelected,
    deps: [accessToken, startTime, endTime, effectiveUserId],
  });
  const showGlobalTopAgents = isAdmin && usageView === "global" && effectiveUserId === null;
  const globalClientScope = clientUserId === null && clientTeamId === null && !clientScope.error;
  const globalClientSelected = isAdmin && selectedClient !== null && globalClientScope;
  const needsAgentSummary = showGlobalTopAgents || globalClientSelected;
  const tagDailyRequest = useMemo<DailyActivityRequest | null>(
    () => (accessToken && startTime && endTime ? { accessToken, startTime, endTime, entityIds: null } : null),
    [accessToken, startTime, endTime],
  );
  const { data: tagDailyRaw, loading: tagDailyLoading } = useAggregatedDailyActivity({
    fetch: (signal) => ENTITY_API.tag.aggregated({ ...(tagDailyRequest as DailyActivityRequest), signal }),
    enabled: tagDailyRequest !== null && needsAgentSummary,
    deps: [accessToken, startTime, endTime, needsAgentSummary],
  });
  const tagDaily = useMemo(() => toDailyData(tagDailyRaw), [tagDailyRaw]);
  const openAgentActivity = useCallback(
    (agent: AgentRow) => {
      const client = parseUsageClient(agent.id);
      if (client) {
        rememberUsageContext();
        void setUrlParams(clientPanelPatch(client), { scroll: false });
        return;
      }
      void setUrlParams({
        ...usageViewPatch("user-agent-activity"),
        ...entitySelectionPatch("tag", agent.tags),
      });
    },
    [setUrlParams, rememberUsageContext],
  );

  // Gateway request counts (SGR). Admin-only: the source table is
  // deployment-wide, so a non-admin must not see it.
  const gatewayRequest = useMemo(() => {
    if (controlPlane) return null;
    return accessToken && startTime && endTime ? { accessToken, startTime, endTime } : null;
  }, [controlPlane, accessToken, startTime, endTime]);
  const gatewayFetchIdRef = useRef(0);
  useEffect(() => {
    if (!isAdmin || !gatewayRequest) return;
    const fetchId = ++gatewayFetchIdRef.current;
    gatewayDailyActivityCall(gatewayRequest.accessToken, gatewayRequest.startTime, gatewayRequest.endTime)
      .then((data) => {
        if (gatewayFetchIdRef.current !== fetchId) return;
        setGatewayActivityData({ rangeKey: currentGatewayRangeKey, value: data as GatewayActivity });
      })
      .catch(() => {
        if (gatewayFetchIdRef.current !== fetchId) return;
        setGatewayActivityData(null);
      });
  }, [isAdmin, gatewayRequest, currentGatewayRangeKey]);

  const gatewayActivity = selectGatewayActivity(
    isAdmin && effectiveUserId === null,
    gatewayActivityData,
    currentGatewayRangeKey,
  );

  const [requestErrorData, setRequestErrorData] = useState<FetchedForRange<RequestErrorActivity | null> | null>(null);
  const requestErrorFetchIdRef = useRef(0);
  useEffect(() => {
    if (!isAdmin || !gatewayRequest) return;
    const fetchId = ++requestErrorFetchIdRef.current;
    requestErrorActivityCall(gatewayRequest.accessToken, gatewayRequest.startTime, gatewayRequest.endTime)
      .then((data) => {
        if (requestErrorFetchIdRef.current !== fetchId) return;
        setRequestErrorData({ rangeKey: currentGatewayRangeKey, value: data as RequestErrorActivity });
      })
      .catch(() => {
        if (requestErrorFetchIdRef.current !== fetchId) return;
        setRequestErrorData({ rangeKey: currentGatewayRangeKey, value: null });
      });
  }, [isAdmin, gatewayRequest, currentGatewayRangeKey]);
  const requestErrorsForRange = isAdmin ? requestErrorData : null;
  const requestErrorsFailed =
    requestErrorsForRange?.rangeKey === currentGatewayRangeKey && requestErrorsForRange.value === null;
  const requestErrorActivity =
    requestErrorsForRange?.rangeKey === currentGatewayRangeKey ? requestErrorsForRange.value : null;

  const userSpendData = useMemo(
    () => ({
      results: toDailyData(aggregatedRaw),
      metadata: aggregatedRaw.metadata ?? EMPTY_DAILY_ACTIVITY_METADATA,
    }),
    [aggregatedRaw],
  );

  const loading = aggregatedLoading;
  const requestCountsPending = loading && gatewayActivity === null;

  const summaryMetrics = useMemo(
    () => overallUsageMetrics(userSpendData.results, userSpendData.metadata),
    [userSpendData],
  );

  const handleDateChange = useCallback(
    (newValue: DateRangePickerValue, presetShortLabel: string | null) =>
      void setUrlParams(dateRangePatch(newValue, presetShortLabel)),
    [setUrlParams],
  );

  const totals = useMemo(
    () => overviewTotals(userSpendData.metadata, gatewayActivity),
    [userSpendData.metadata, gatewayActivity],
  );
  const openModels = () => void setUrlParams(usageTabPatch("models"));
  const openKeys = () => void setUrlParams(usageTabPatch("keys"));
  const openUsers = () => void setUrlParams(usageTabPatch("users"));
  const openErrors = () => void setUrlParams(usageTabPatch("errors"));
  const providerSpend = useMemo(() => providerSpendRows(userSpendData.results), [userSpendData.results]);
  const {
    data: tagSummary,
    isLoading: tagSummaryLoading,
    isError: tagSummaryFailed,
    refetch: reloadTagSummary,
  } = useTagSummary(startTime, endTime, needsAgentSummary);

  const clientAgent = useMemo(
    () => topAgents(tagSummary ?? []).find((agent) => agent.id === selectedClient) ?? null,
    [tagSummary, selectedClient],
  );

  // Calculate top API keys from the breakdown data
  const topKeys = useMemo<TopKeyItem[]>(
    () => getGlobalTopKeys(userSpendData.results, topKeysLimit),
    [userSpendData.results, topKeysLimit],
  );

  const sortedDailyResults = useMemo(
    () => [...userSpendData.results].sort((a, b) => new Date(a.date).getTime() - new Date(b.date).getTime()),
    [userSpendData.results],
  );
  const gatewayRequestsByRoute = useMemo(() => topGatewayRoutes(gatewayActivity), [gatewayActivity]);
  const modelMetrics = useMemo(
    () => processActivityData(userSpendData, modelViewType === "groups" ? "model_groups" : "models", teams),
    [userSpendData, modelViewType, teams],
  );
  const filteredModelMetrics = useMemo(() => filterModelActivity(modelMetrics, modelQuery), [modelMetrics, modelQuery]);
  const trimmedModelQuery = modelQuery.trim();
  const mcpServerMetrics = useMemo(
    () => processActivityData(userSpendData, "mcp_servers", teams),
    [userSpendData, teams],
  );
  const promptCachingAnalytics = useMemo(
    () =>
      computePromptCachingAnalytics(
        sortedDailyResults,
        modelViewType === "groups" ? "model_groups" : "models",
        cacheAlertThreshold,
      ),
    [sortedDailyResults, modelViewType, cacheAlertThreshold],
  );

  const overflowTabs = useMemo(() => {
    const items: Array<{ value: UsageTab; label: string; disabled?: boolean; tooltip?: string; beta?: boolean }> = [
      { value: "mcp", label: t("usage.pageView.tabs.mcpServerActivity") },
      { value: "endpoints", label: t("usage.pageView.tabs.endpointActivity") },
    ];
    if (isAdmin) {
      const errorsTab = {
        value: "errors" as const,
        label: t("usage.pageView.tabs.errors"),
        disabled: !canViewErrors,
        tooltip: controlPlane ? t("controlPlane.actionUnavailable") : undefined,
      };
      items.push(errorsTab);
      if (spendReconciliationEnabled) {
        items.push({
          value: "reconciliation",
          label: t("usage.pageView.tabs.providerCostReconciliation"),
          beta: true,
        });
      }
    }
    return items;
  }, [t, isAdmin, canViewErrors, controlPlane, spendReconciliationEnabled]);
  const activeOverflowTab = overflowTabs.find((tab) => tab.value === selectedTab) ?? null;

  const fetchTopApiKeys = useCallback(
    (model: string) =>
      ENTITY_API.user.modelTopKeys(dailyActivityRequest as DailyActivityRequest, model, modelViewType === "groups"),
    [dailyActivityRequest, modelViewType],
  );
  const searchKeys = useCallback(
    (query: string) =>
      dailyActivityRequest === null
        ? Promise.resolve({ api_keys: [] })
        : ENTITY_API.user.searchKeys(dailyActivityRequest, query),
    [dailyActivityRequest],
  );
  const fetchKeyPage = useCallback(
    (offset: number, limit: number) => {
      if (dailyActivityRequest === null) {
        const emptyPage = { api_keys: [], total_api_keys: 0, offset, limit };
        return Promise.resolve(emptyPage);
      }
      return ENTITY_API.user.keyPage(dailyActivityRequest, offset, limit);
    },
    [dailyActivityRequest],
  );
  const fetchUserPage = useCallback(
    (offset: number, limit: number) => {
      if (dailyActivityRequest === null) {
        const emptyPage = { users: [], total_users: 0, offset, limit };
        return Promise.resolve(emptyPage);
      }
      return userDailyActivityUserPageCall(dailyActivityRequest, offset, limit);
    },
    [dailyActivityRequest],
  );
  const fetchKeyDetail = useCallback(
    async (apiKey: string, signal: AbortSignal) => {
      if (dailyActivityRequest === null) return undefined;
      const detailRequest = { ...dailyActivityRequest, apiKey, apiKeyLimit: 1, signal };
      const response = await ENTITY_API.user.aggregated(detailRequest);
      return keyDetailFromResponse(response, apiKey, teams);
    },
    [dailyActivityRequest, teams],
  );

  return (
    <>
      <div ref={pageRef} className="space-y-5">
        <PageHeader
          aside={
            <>
              {(usageView === "global" || usageView === "my-usage") && (
                <>
                  <AriaUsageTrigger />
                  <Button variant="outline" size="sm" onClick={() => setIsGlobalExportModalOpen(true)}>
                    <Download />
                    {t("usage.pageView.exportData")}
                  </Button>
                </>
              )}
              <Button
                variant="ghost"
                size="icon-sm"
                aria-label={t("usage.pageView.copyShareLink")}
                title={t("usage.pageView.copyShareLink")}
                onClick={() => void copyToClipboard(window.location.href, t("usage.pageView.linkCopied"))}
              >
                <Link2 />
              </Button>
            </>
          }
        >
          <PageHeaderTitle>
            <BarChart3 />
            {t("usage.viewSelect.title")}
          </PageHeaderTitle>
          <PageHeaderDescription>{t("usage.overview.description")}</PageHeaderDescription>
        </PageHeader>
        <PageHeaderControls className="mt-0">
          <UsageViewSelect
            title={null}
            value={usageView}
            onChange={(value) => void setUrlParams(usageViewPatch(value))}
            userRole={userRole}
            canViewTagUsage={canViewTagUsage}
            isOrgAdmin={isOrgAdmin}
          />
          {isAdmin && usageView === "global" && (
            <div className="flex items-center gap-2">
              <div className="w-56 max-w-full">
                <UserDropdown value={urlParams.user} onChange={(user) => void setUrlParams({ user })} />
              </div>
              {urlParams.user && <UserRecordLink userId={urlParams.user} />}
            </div>
          )}
          {CLIENT_USAGE_VIEWS.includes(usageView) && (
            <div className="w-44">
              <ClientUsageSelect value={selectedClient} onChange={openClientPanel} />
            </div>
          )}
          {!reconciliationSelected && (
            <AdvancedDatePicker
              value={dateValue}
              onValueChange={handleDateChange}
              presetShortLabel={presetShortLabel}
              className="max-w-full flex-wrap"
            />
          )}
        </PageHeaderControls>
      </div>
      <PageContent>
        {aggregatedFailed && (
          <ErrorState
            title={t("usage.pageView.spendLoadFailed")}
            message={aggregatedError}
            onRetry={reloadAggregated}
          />
        )}
        <div>
          <div>
            {/* Your Usage / Global Usage Panel */}
            {(usageView === "global" || usageView === "my-usage") && (
              <>
                <Tabs
                  value={selectedTab}
                  onValueChange={(tab: string) => void setUrlParams(usageTabPatch(tab))}
                  className="gap-3"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex min-w-0 max-w-full flex-wrap items-center gap-0.5">
                      <TabsList
                        variant="line"
                        className="max-w-full flex-wrap justify-start group-data-horizontal/tabs:h-auto"
                      >
                        <TabsTrigger value="cost" className="flex-none px-3">
                          {t("usage.pageView.tabs.overview")}
                        </TabsTrigger>
                        <TabsTrigger value="models" className="flex-none px-3">
                          {t("usage.pageView.tabs.modelActivity")}
                        </TabsTrigger>
                        {promptCacheAlertsEnabled && (
                          <TabsTrigger value="prompt-caching" className="flex-none px-3">
                            <span className="inline-flex items-center gap-1.5">
                              <span>{t("usage.pageView.tabs.promptCaching")}</span>
                              {!loading && promptCachingAnalytics.flaggedRows.length > 0 && (
                                <Badge variant="destructive" className="h-4 px-1.5 text-[10px]">
                                  {t("usage.pageView.promptCaching.lowBadge", {
                                    count: promptCachingAnalytics.flaggedRows.length,
                                  })}
                                </Badge>
                              )}
                              <BetaBadge />
                            </span>
                          </TabsTrigger>
                        )}
                        <TabsTrigger value="keys" className="flex-none px-3">
                          {t("usage.pageView.tabs.keyActivity")}
                        </TabsTrigger>
                        <TabsTrigger value="users" className="flex-none px-3">
                          {t("usage.pageView.tabs.userActivity")}
                        </TabsTrigger>
                      </TabsList>
                      <DropdownMenu>
                        <DropdownMenuTrigger
                          className={cn(
                            "relative inline-flex h-8 shrink-0 items-center gap-1.5 rounded-md px-3 text-sm font-medium whitespace-nowrap transition-colors outline-none hover:text-foreground focus-visible:border-ring focus-visible:ring-[3px] focus-visible:ring-ring/50 after:absolute after:inset-x-0 after:bottom-[-5px] after:h-0.5 after:bg-foreground after:transition-opacity",
                            activeOverflowTab
                              ? "text-foreground after:opacity-100"
                              : "text-foreground/60 after:opacity-0 dark:text-muted-foreground",
                          )}
                        >
                          <span>{activeOverflowTab ? activeOverflowTab.label : t("usage.pageView.tabs.more")}</span>
                          {activeOverflowTab?.beta && (
                            <>
                              {" "}
                              <BetaBadge />
                            </>
                          )}
                          <ChevronDown className="size-3.5" />
                        </DropdownMenuTrigger>
                        <DropdownMenuContent align="start" className="w-auto min-w-52">
                          {overflowTabs.map((item) => {
                            const menuItem = (
                              <DropdownMenuItem
                                key={item.value}
                                disabled={item.disabled}
                                onClick={() => void setUrlParams(usageTabPatch(item.value))}
                                className="justify-between gap-3"
                              >
                                <span className="inline-flex items-center gap-2">
                                  <span>{item.label}</span>
                                  {item.beta && (
                                    <>
                                      {" "}
                                      <BetaBadge />
                                    </>
                                  )}
                                </span>
                                {selectedTab === item.value && <Check className="size-3.5 text-primary" />}
                              </DropdownMenuItem>
                            );
                            if (item.tooltip) {
                              return (
                                <ControlPlaneActionTooltip key={item.value} reason={item.tooltip}>
                                  {menuItem}
                                </ControlPlaneActionTooltip>
                              );
                            }
                            return menuItem;
                          })}
                        </DropdownMenuContent>
                      </DropdownMenu>
                    </div>
                  </div>
                  <TabsContent value="cost" keepMounted>
                    <UsageOverview
                      results={sortedDailyResults}
                      totals={totals}
                      loading={loading}
                      requestCountsPending={requestCountsPending}
                      ownBudget={
                        currentUser && effectiveUserId !== null && effectiveUserId === userID
                          ? ownSpendBudget(currentUser)
                          : undefined
                      }
                      onOpenModels={openModels}
                      onOpenKeys={openKeys}
                      onOpenUsers={openUsers}
                      onOpenErrors={canViewErrors && effectiveUserId === null ? openErrors : undefined}
                      promptCachingAlert={
                        promptCacheAlertsEnabled && !loading && promptCachingAnalytics.flaggedRows.length > 0 ? (
                          <div
                            role="alert"
                            className="flex flex-col gap-2 rounded-lg border border-warning/30 bg-warning/10 px-3 py-2 text-xs sm:flex-row sm:items-center sm:justify-between sm:gap-3 dark:border-warning/40 dark:bg-warning/15"
                          >
                            <div className="flex min-w-0 flex-1 flex-wrap items-center gap-x-2 gap-y-1">
                              <AlertTriangle className="size-3.5 shrink-0 text-warning" />
                              <span className="font-medium text-foreground">
                                {t("usage.pageView.promptCaching.overviewAlertTitle", {
                                  count: promptCachingAnalytics.flaggedRows.length,
                                  threshold: cacheAlertThreshold,
                                })}
                              </span>
                              {promptCachingAnalytics.flaggedRows.slice(0, 2).map((row) => (
                                <span
                                  key={row.model}
                                  className="inline-flex items-center gap-1 rounded border bg-background/80 px-1.5 py-0.5 text-xs text-foreground"
                                >
                                  <ProviderLogo provider={row.provider} className="size-3 rounded-[2px]" />
                                  <span className="max-w-[160px] truncate font-mono">{row.model}</span>
                                  <span className="font-semibold text-destructive tabular-nums">
                                    {`${row.hitRate.toFixed(1)}%`}
                                    {!row.isLow && row.isRegression && row.deltaPct !== null
                                      ? ` (${t("usage.pageView.promptCaching.deltaPp", { delta: row.deltaPct.toFixed(0) })})`
                                      : ""}
                                  </span>
                                </span>
                              ))}
                              {promptCachingAnalytics.flaggedRows.length > 2 && (
                                <span className="text-muted-foreground">
                                  {t("usage.pageView.promptCaching.moreFlagged", {
                                    count: promptCachingAnalytics.flaggedRows.length - 2,
                                  })}
                                </span>
                              )}
                            </div>
                            <Button
                              size="sm"
                              variant="outline"
                              className="h-7 shrink-0 self-start px-2.5 text-xs sm:self-center"
                              onClick={() => void setUrlParams(usageTabPatch("prompt-caching"))}
                            >
                              {t("usage.pageView.promptCaching.openTab")}
                            </Button>
                          </div>
                        ) : null
                      }
                      subscriptionCosts={
                        <SubscriptionCosts
                          accessToken={accessToken}
                          startTime={startTime}
                          endTime={endTime}
                          enabled={isAdmin && effectiveUserId === null}
                          meteredSpend={totals.spend}
                          canEdit={!isViewOnly && isProxyAdminRole(userRole || "")}
                        />
                      }
                      topKeys={
                        <TopKeyView
                          compact
                          topKeys={topKeys}
                          teams={null}
                          topKeysLimit={topKeysLimit}
                          setTopKeysLimit={setTopKeysLimit}
                        />
                      }
                      topUsers={<TopUsersView compact fetchUserPage={fetchUserPage} />}
                      topTeams={
                        showTopAgents && tagDailyRequest ? (
                          <TopTeams
                            request={tagDailyRequest}
                            onOpen={(teamId) =>
                              void setUrlParams({
                                ...usageViewPatch("team"),
                                ...entitySelectionPatch("team", teamId ? [teamId] : []),
                              })
                            }
                          />
                        ) : null
                      }
                      gatewayByEndpoint={
                        gatewayActivity && gatewayActivity.by_route.length > 0 ? (
                          <Panel
                            testId="gateway-requests-by-endpoint"
                            title={t("usage.pageView.gatewayByEndpoint.title")}
                            subtitle={t("usage.pageView.gatewayByEndpoint.subtitle")}
                            bodyClassName="px-2 pt-4"
                          >
                            <StackedUsageChart
                              data={gatewayRequestsByRoute.map((row) => ({
                                route: row.route,
                                [t("usage.pageView.gatewayByEndpoint.successful")]: row.successful_requests,
                                [t("usage.pageView.gatewayByEndpoint.failed")]: row.failed_requests,
                              }))}
                              series={[
                                t("usage.pageView.gatewayByEndpoint.successful"),
                                t("usage.pageView.gatewayByEndpoint.failed"),
                              ]}
                              colors={GATEWAY_ENDPOINT_COLORS}
                              xKey="route"
                              format={(value) => value.toLocaleString()}
                              className="h-64"
                            />
                          </Panel>
                        ) : null
                      }
                      topAgents={
                        showGlobalTopAgents ? (
                          <TopAgents
                            compact
                            rows={tagSummary}
                            daily={tagDaily}
                            loading={tagSummaryLoading || tagDailyLoading}
                            totalTokens={totals.tokens}
                            onOpenAgent={openAgentActivity}
                          />
                        ) : (
                          effectiveUserId && (
                            <UserTopAgents
                              accessToken={accessToken}
                              userId={effectiveUserId}
                              startTime={startTime}
                              endTime={endTime}
                            />
                          )
                        )
                      }
                      providerBreakdown={
                        <SpendByProvider loading={loading} isDateChanging={false} providerSpend={providerSpend} />
                      }
                    />
                  </TabsContent>

                  {/* Activity Panel */}
                  <TabsContent value="models" keepMounted>
                    <div className="mt-2 mb-4 flex flex-wrap items-center justify-between gap-3">
                      <InputGroup className="max-w-md">
                        <InputGroupAddon>
                          <Search className="size-4 text-muted-foreground" />
                        </InputGroupAddon>
                        <InputGroupInput
                          aria-label={t("usage.pageView.modelSearch.label")}
                          placeholder={t("usage.pageView.modelSearch.placeholder")}
                          value={modelQuery}
                          onChange={(event) => setModelQuery(event.target.value)}
                        />
                        {trimmedModelQuery !== "" && (
                          <InputGroupAddon align="inline-end">
                            <InputGroupButton
                              size="icon-xs"
                              aria-label={t("usage.pageView.modelSearch.clear")}
                              onClick={() => setModelQuery("")}
                            >
                              <X />
                            </InputGroupButton>
                          </InputGroupAddon>
                        )}
                      </InputGroup>
                      <ModelViewToggle value={modelViewType} onChange={setModelViewType} />
                    </div>
                    {trimmedModelQuery !== "" &&
                    Object.keys(modelMetrics).length > 0 &&
                    Object.keys(filteredModelMetrics).length === 0 ? (
                      <p className="rounded-lg border p-6 text-center text-sm text-muted-foreground">
                        {t("usage.pageView.modelSearch.noMatch", { query: trimmedModelQuery })}
                      </p>
                    ) : (
                      <ActivityMetrics
                        modelMetrics={filteredModelMetrics}
                        fetchTopApiKeys={dailyActivityRequest ? fetchTopApiKeys : undefined}
                      />
                    )}
                  </TabsContent>
                  <TabsContent value="prompt-caching">
                    <div className="mt-2 mb-3 flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <span className="text-xs font-medium text-muted-foreground">
                          {t("usage.pageView.promptCaching.alertThreshold")}
                        </span>
                        <Segmented
                          label={t("usage.pageView.promptCaching.alertThresholdLabel")}
                          value={String(cacheAlertThreshold)}
                          options={[10, 20, 30, 40].map((threshold) => ({
                            value: String(threshold),
                            label: t("usage.pageView.promptCaching.thresholdOption", { threshold }),
                          }))}
                          onChange={(val) => setCacheAlertThreshold(Number(val))}
                        />
                        {![10, 20, 30, 40].includes(cacheAlertThreshold) && (
                          <Badge variant="outline" className="font-mono text-xs tabular-nums">
                            {t("usage.pageView.promptCaching.customThreshold", {
                              threshold: cacheAlertThreshold,
                            })}
                          </Badge>
                        )}
                      </div>
                      <ModelViewToggle value={modelViewType} onChange={setModelViewType} />
                    </div>
                    <PromptCachingTab
                      analytics={promptCachingAnalytics}
                      loading={loading}
                      thresholdPct={cacheAlertThreshold}
                      onThresholdChange={setCacheAlertThreshold}
                      dimension={modelViewType === "groups" ? "model_groups" : "models"}
                      claudeSettingsAccessToken={
                        isProxyAdminRole(userRole || "") && hasCapability(userRole, "viewProxyWideCostData")
                          ? accessToken
                          : null
                      }
                    />
                  </TabsContent>
                  <TabsContent value="keys" keepMounted>
                    <KeyActivityPanel
                      summary={summaryMetrics}
                      summaryLoading={loading}
                      fetchKeyPage={fetchKeyPage}
                      fetchKeyDetail={fetchKeyDetail}
                      teams={teams}
                      searchKeys={searchKeys}
                    />
                  </TabsContent>
                  <TabsContent value="users" keepMounted>
                    <UserActivityPanel fetchUserPage={fetchUserPage} />
                  </TabsContent>
                  <TabsContent value="mcp" keepMounted>
                    <ActivityMetrics modelMetrics={mcpServerMetrics} />
                  </TabsContent>
                  <TabsContent value="endpoints" keepMounted>
                    <EndpointUsage userSpendData={userSpendData} />
                  </TabsContent>
                  {canViewErrors && (
                    <TabsContent value="errors">
                      <ErrorsTab
                        activity={requestErrorActivity}
                        loading={requestErrorActivity === null && !requestErrorsFailed}
                        failed={requestErrorsFailed}
                        userScoped={effectiveUserId !== null}
                      />
                    </TabsContent>
                  )}
                  {isAdmin && spendReconciliationEnabled && (
                    <TabsContent value="reconciliation">
                      <ProviderCostReconciliation />
                    </TabsContent>
                  )}
                </Tabs>
              </>
            )}
            {/* Organization Usage Panel */}

            {usageView === "organization" && (
              <EntityUsage
                accessToken={accessToken}
                entityType="organization"
                {...entitySelection("organization")}
                userID={userID}
                userRole={userRole}
                isOrgAdmin={isOrgAdmin}
                dateValue={dateValue}
                entityList={
                  organizations?.map((organization) => ({
                    label: organization.organization_alias,
                    value: organization.organization_id,
                  })) || null
                }
                premiumUser={premiumUser}
              />
            )}

            {/* Team Usage Panel */}
            {usageView === "team" && (
              <EntityUsage
                accessToken={accessToken}
                entityType="team"
                {...entitySelection("team")}
                userID={userID}
                userRole={userRole}
                entityList={
                  teams?.map((team) => ({
                    label: team.team_alias,
                    value: team.team_id,
                  })) || null
                }
                premiumUser={premiumUser}
                dateValue={dateValue}
              />
            )}

            {/* Customer Usage Panel */}
            {usageView === "customer" && (
              <EntityUsage
                accessToken={accessToken}
                entityType="customer"
                {...entitySelection("customer")}
                userID={userID}
                userRole={userRole}
                entityList={null}
                premiumUser={premiumUser}
                dateValue={dateValue}
              />
            )}
            {/* Tag Usage Panel */}
            {usageView === "tag" && (
              <>
                {showCredentialBanner && (
                  <Alert variant="info" className="mb-5">
                    <AlertTitle>{t("usage.pageView.credentialBanner.title")}</AlertTitle>
                    <AlertDescription className="text-inherit">
                      <Trans
                        i18nKey="usage.pageView.credentialBanner.description"
                        components={{
                          prefix: (
                            <code className="rounded bg-black/5 px-1 py-0.5 font-mono text-xs">Credential: </code>
                          ),
                        }}
                      />
                    </AlertDescription>
                    <AlertAction>
                      <Button
                        variant="ghost"
                        size="icon-xs"
                        aria-label={t("usage.pageView.credentialBanner.close")}
                        onClick={() => setShowCredentialBanner(false)}
                      >
                        <X />
                      </Button>
                    </AlertAction>
                  </Alert>
                )}
                <EntityUsage
                  accessToken={accessToken}
                  entityType="tag"
                  {...entitySelection("tag")}
                  userID={userID}
                  userRole={userRole}
                  entityList={allTags}
                  premiumUser={premiumUser}
                  dateValue={dateValue}
                />
              </>
            )}
            {usageView === "agent" && canViewAgentUsage && (
              <EntityUsage
                accessToken={accessToken}
                entityType="agent"
                {...entitySelection("agent")}
                userID={userID}
                userRole={userRole}
                entityList={
                  agentsResponse?.agents?.map((agent) => ({ label: agent.agent_name, value: agent.agent_id })) || null
                }
                premiumUser={premiumUser}
                dateValue={dateValue}
              />
            )}
            {/* User Usage Panel */}
            {usageView === "user" && (
              <EntityUsage
                accessToken={accessToken}
                entityType="user"
                {...entitySelection("user")}
                userID={userID}
                userRole={userRole}
                entityList={null}
                premiumUser={premiumUser}
                dateValue={dateValue}
              />
            )}
            {/* User Agent Activity Panel */}
            {usageView === "user-agent-activity" && (
              <UserAgentActivity
                accessToken={accessToken}
                userRole={userRole}
                dateValue={dateValue}
                selectedTags={selectedEntitiesFromParams(urlParams, "tag")}
                onSelectedTagsChange={(tags) => void setUrlParams(entitySelectionPatch("tag", tags))}
              />
            )}
          </div>
        </div>

        {selectedClient && accessSettled && (
          <ClientUsagePanel
            client={selectedClient}
            userId={clientUserId}
            canChooseUser={clientScope.canChooseGlobalUser && clientTeamId === null}
            teamId={clientTeamId}
            scopeError={clientScope.error}
            teams={usageView === "my-usage" ? [] : clientScope.administeredTeams}
            members={clientScope.members}
            defaultScopeLabel={
              isAdmin ? t("usage.pageView.clientScope.allUsers") : t("usage.pageView.clientScope.myUsage")
            }
            onTeamChange={(teamId) => void setUrlParams({ client_team: teamId, client_user: "" }, { scroll: false })}
            onUserChange={(userId) => void setUrlParams({ client_user: userId ?? "" }, { scroll: false })}
            onClose={() => void setUrlParams(clientPanelPatch(null), { scroll: false })}
            accessToken={accessToken}
            startTime={clientStartTime}
            endTime={clientEndTime}
            dateValue={clientDateValue}
            presetShortLabel={client_range ?? (clientInheritsRange ? presetShortLabel : null)}
            onDateChange={(value, preset) => void setUrlParams(clientDateRangePatch(value, preset), { scroll: false })}
            agent={clientInheritsRange ? clientAgent : null}
            daily={clientInheritsRange ? tagDaily : []}
            colorSource={userSpendData.results}
            loading={!accessSettled || tagSummaryLoading || tagDailyLoading}
            summaryFailed={clientInheritsRange && tagSummaryFailed}
            onRetry={() => void reloadTagSummary()}
          />
        )}

        {/* CloudZero Export Modal */}
        <CloudZeroExportModal
          isOpen={isCloudZeroModalOpen}
          onClose={() => setIsCloudZeroModalOpen(false)}
          accessToken={accessToken}
        />

        {/* Global Usage Export Modal */}
        <EntityUsageExportModal
          isOpen={isGlobalExportModalOpen}
          onClose={() => setIsGlobalExportModalOpen(false)}
          entityType="user"
          onExport={(exportType, format, includeMetadata) =>
            dailyActivityRequest
              ? ENTITY_API.user.exportRows(dailyActivityRequest, exportType, format, includeMetadata)
              : Promise.reject(new Error("Missing access token or date range"))
          }
          dateRange={dateValue}
          selectedFilters={[]}
          customTitle={t("usage.pageView.exportTitle")}
          canIncludeMetadata={isAdmin}
        />
      </PageContent>
    </>
  );
};

// Add this helper function to process model-specific activity data

export default UsagePage;

function UserTopAgents(props: {
  accessToken: string | null;
  userId: string;
  startTime: Date | null;
  endTime: Date | null;
}) {
  const { agents, data, loading, error } = useClientUsage({ ...props, client: "all" });
  const daily = useMemo(() => toDailyData(data), [data]);
  const { t } = useTranslation();
  if (error) {
    return (
      <Alert variant="warning">
        <AlertTitle>{t("usage.topAgents.title")}</AlertTitle>
        <AlertDescription>{error}</AlertDescription>
      </Alert>
    );
  }
  return <TopAgents rows={agents} daily={daily} loading={loading} totalTokens={data.metadata?.total_tokens ?? 0} />;
}
