"use client";

import { useModelCostMap } from "@/app/(dashboard)/hooks/models/useModelCostMap";
import { useTeams } from "@/app/(dashboard)/hooks/teams/useTeams";
import { useCredentials } from "@/app/(dashboard)/hooks/credentials/useCredentials";
import { credentialLabelsByName } from "@/components/shared/credentialOptions";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import DeleteResourceModal from "@/components/common_components/DeleteResourceModal";
import i18n from "@/i18n/i18n";
import ModelSettingsModal from "@/components/model_dashboard/ModelSettingsModal/ModelSettingsModal";
import { ModelData } from "@/components/model_dashboard/types";
import { toast } from "@/lib/toast";
import { isProxyAdminRole } from "@/utils/roles";
import { uiHref } from "@/utils/uiHref";
import { modelDeleteCall, modelPatchUpdateCall } from "@/components/networking";
import { useQueryClient } from "@tanstack/react-query";
import { useDebouncedValue } from "@tanstack/react-pacer/debouncer";
import { ColumnFiltersState, functionalUpdate, OnChangeFn, PaginationState, SortingState } from "@tanstack/react-table";
import { Info } from "lucide-react";
import { createParser, parseAsInteger, parseAsString, parseAsStringLiteral, useQueryStates } from "nuqs";
import { useCallback, useMemo, useState } from "react";
import { Trans, useTranslation } from "react-i18next";

import { useModelsInfo } from "../../hooks/models/useModels";
import { ROUTING_STATUS_FILTER_ID, routingStatusToBlocked } from "../utils/routingStatus";
import { transformModelData } from "../utils/modelDataTransformer";
import {
  ALL_MODEL_GROUPS_VALUE,
  AllModelsTable,
  ModelViewMode,
  PERSONAL_TEAM_VALUE,
  WILDCARD_MODEL_GROUP_VALUE,
} from "./AllModelsTable";
import {
  ACCESS_GROUPS_COLUMN_ID,
  isModelTableSortColumnId,
  MODEL_NAME_COLUMN_ID,
  MODEL_TABLE_SORT_COLUMN_IDS,
  toServerSortField,
} from "./ModelsTableColumns";

const SEARCH_DEBOUNCE_WAIT_MS = 200;
const DEFAULT_PAGE_SIZE = 50;
const MAX_PAGE_SIZE = 100;
const MAX_PAGE = 100_000;

const MODEL_VIEW_MODES = ["current_team", "all"] as const satisfies readonly ModelViewMode[];

const boundedInteger = (min: number, max: number, fallback: number) =>
  createParser({
    parse: (value: string) => {
      const parsed = parseAsInteger.parse(value);
      return parsed === null ? null : Math.min(Math.max(parsed, min), max);
    },
    serialize: String,
  }).withDefault(fallback);

const TABLE_STATE = {
  model_search: parseAsString.withDefault(""),
  view_mode: parseAsStringLiteral(MODEL_VIEW_MODES).withDefault("current_team"),
  filter_team: parseAsString.withDefault(PERSONAL_TEAM_VALUE),
  access_group: parseAsString.withDefault(""),
  status: parseAsString.withDefault(""),
  sort_by: parseAsStringLiteral(MODEL_TABLE_SORT_COLUMN_IDS),
  sort_order: parseAsStringLiteral(["asc", "desc"] as const).withDefault("asc"),
  page: boundedInteger(1, MAX_PAGE, 1),
  page_size: boundedInteger(1, MAX_PAGE_SIZE, DEFAULT_PAGE_SIZE),
};

interface AllModelsTabProps {
  selectedModelGroup: string | null;
  setSelectedModelGroup: (selectedModelGroup: string) => void;
  availableModelGroups: string[];
  availableModelAccessGroups: string[];
  setSelectedModelId: (id: string) => void;
  setSelectedTeamId: (id: string) => void;
}

const storedSpelling = (name: string, knownNames: readonly string[]): string =>
  knownNames.includes(name) ? name : name.trim();

const AllModelsTab = ({
  selectedModelGroup,
  setSelectedModelGroup,
  availableModelGroups,
  availableModelAccessGroups,
  setSelectedModelId,
  setSelectedTeamId,
}: AllModelsTabProps) => {
  const { t } = useTranslation();
  const { data: modelCostMapData, isLoading: isLoadingModelCostMap } = useModelCostMap();
  const { accessToken, userId, userRole, isViewOnly, premiumUser } = useAuthorized();
  const { data: teams, isLoading: isLoadingTeams } = useTeams();
  const { data: credentialsResponse } = useCredentials({ enabled: isProxyAdminRole(userRole ?? "") });
  const credentialLabels = useMemo(
    () => credentialLabelsByName(credentialsResponse?.credentials ?? []),
    [credentialsResponse],
  );
  const queryClient = useQueryClient();

  const [tableState, setTableState] = useQueryStates(TABLE_STATE);
  const modelNameSearch = tableState.model_search;
  const [debouncedSearch] = useDebouncedValue(modelNameSearch, { wait: SEARCH_DEBOUNCE_WAIT_MS });
  const modelViewMode = tableState.view_mode;
  const selectedTeamValue = tableState.filter_team;
  const selectedModelAccessGroupFilter = tableState.access_group || null;
  const routingStatusFilter =
    tableState.status === "active" || tableState.status === "paused" ? tableState.status : null;
  const blockedForQuery: boolean | undefined = routingStatusToBlocked(routingStatusFilter);
  const pagination = useMemo<PaginationState>(
    () => ({ pageIndex: tableState.page - 1, pageSize: tableState.page_size }),
    [tableState.page, tableState.page_size],
  );
  const sorting = useMemo<SortingState>(
    () => (tableState.sort_by ? [{ id: tableState.sort_by, desc: tableState.sort_order === "desc" }] : []),
    [tableState.sort_by, tableState.sort_order],
  );
  const [isModelSettingsModalVisible, setIsModelSettingsModalVisible] = useState(false);
  const [deleteModalModelId, setDeleteModalModelId] = useState<string | null>(null);
  const [deleteLoading, setDeleteLoading] = useState(false);
  const [pausingModelId, setPausingModelId] = useState<string | null>(null);

  // Scoped by the view mode, not just by the team picker: in "all available
  // models" the team must not narrow the query, or the tab shows the current
  // team's models under a heading that promises every model the user can reach.
  const teamIdForQuery =
    modelViewMode === "current_team" && selectedTeamValue !== PERSONAL_TEAM_VALUE ? selectedTeamValue : undefined;
  const isConcreteModelGroup =
    Boolean(selectedModelGroup) &&
    selectedModelGroup !== ALL_MODEL_GROUPS_VALUE &&
    selectedModelGroup !== WILDCARD_MODEL_GROUP_VALUE;
  const modelNameForQuery =
    isConcreteModelGroup && selectedModelGroup ? storedSpelling(selectedModelGroup, availableModelGroups) : undefined;
  const accessGroupForQuery =
    selectedModelAccessGroupFilter && selectedModelAccessGroupFilter !== ALL_MODEL_GROUPS_VALUE
      ? storedSpelling(selectedModelAccessGroupFilter, availableModelAccessGroups)
      : undefined;
  const wildcardOnlyForQuery = selectedModelGroup === WILDCARD_MODEL_GROUP_VALUE;

  const sortBy = useMemo(() => {
    if (sorting.length === 0) return undefined;
    return toServerSortField(sorting[0].id);
  }, [sorting]);

  const sortOrder = useMemo(() => {
    if (sorting.length === 0) return undefined;
    return sorting[0].desc ? "desc" : "asc";
  }, [sorting]);

  const {
    data: rawModelData,
    isLoading: isLoadingModelsInfo,
    isFetching: isFetchingModelsInfo,
    refetch: refetchModels,
  } = useModelsInfo(
    pagination.pageIndex + 1,
    pagination.pageSize,
    debouncedSearch || undefined,
    undefined,
    teamIdForQuery,
    sortBy,
    sortOrder,
    // Auto-routers are routing constructs, not deployments; the sibling Auto-Routers tab
    // lists and manages them. Excluded server-side so total_count stays honest.
    true,
    modelNameForQuery,
    accessGroupForQuery,
    wildcardOnlyForQuery,
    blockedForQuery,
  );
  const isLoading = isLoadingModelsInfo || isLoadingModelCostMap;

  const getProviderFromModel = useCallback(
    (model: string) => {
      if (modelCostMapData !== null && modelCostMapData !== undefined) {
        if (typeof modelCostMapData == "object" && model in modelCostMapData) {
          return modelCostMapData[model]["litellm_provider"];
        }
      }
      return "openai";
    },
    [modelCostMapData],
  );

  const modelData = useMemo<{ data: ModelData[] }>(() => {
    if (!rawModelData) return { data: [] };
    return transformModelData(rawModelData, getProviderFromModel);
  }, [rawModelData, getProviderFromModel]);

  const columnFilters = useMemo<ColumnFiltersState>(
    () =>
      [
        selectedModelGroup && selectedModelGroup !== ALL_MODEL_GROUPS_VALUE
          ? { id: MODEL_NAME_COLUMN_ID, value: selectedModelGroup }
          : null,
        selectedModelAccessGroupFilter ? { id: ACCESS_GROUPS_COLUMN_ID, value: selectedModelAccessGroupFilter } : null,
        routingStatusFilter ? { id: ROUTING_STATUS_FILTER_ID, value: routingStatusFilter } : null,
      ].filter((entry) => entry !== null),
    [selectedModelGroup, selectedModelAccessGroupFilter, routingStatusFilter],
  );

  const handleSearchChange = useCallback(
    (value: string) => {
      void setTableState({ model_search: value || null, page: null });
    },
    [setTableState],
  );

  const handleColumnFiltersChange: OnChangeFn<ColumnFiltersState> = (updater) => {
    const next = functionalUpdate(updater, columnFilters);
    const modelGroup = next.find((entry) => entry.id === MODEL_NAME_COLUMN_ID)?.value;
    const accessGroup = next.find((entry) => entry.id === ACCESS_GROUPS_COLUMN_ID)?.value;
    const status = next.find((entry) => entry.id === ROUTING_STATUS_FILTER_ID)?.value;
    setSelectedModelGroup(typeof modelGroup === "string" ? modelGroup : ALL_MODEL_GROUPS_VALUE);
    void setTableState({
      access_group: typeof accessGroup === "string" ? accessGroup : null,
      status: typeof status === "string" ? status : null,
      page: null,
    });
  };

  const handleSortingChange: OnChangeFn<SortingState> = (updater) => {
    const active = functionalUpdate(updater, sorting)[0];
    void setTableState({
      sort_by: active && isModelTableSortColumnId(active.id) ? active.id : null,
      sort_order: active?.desc ? "desc" : null,
      page: null,
    });
  };

  const handlePaginationChange = useCallback<OnChangeFn<PaginationState>>(
    (updater) => {
      const next = functionalUpdate(updater, pagination);
      void setTableState({ page: next.pageIndex + 1, page_size: next.pageSize });
    },
    [pagination, setTableState],
  );

  const handleTeamChange = (value: string) => {
    void setTableState({ filter_team: value, page: null });
  };

  const handleViewModeChange = (value: ModelViewMode) => {
    // `page: null` like every other handler that changes the result set --
    // without it, switching view while past page 1 keeps the old page number
    // against a different, usually shorter, list.
    void setTableState({ view_mode: value, page: null });
  };

  const resetFilters = () => {
    setSelectedModelGroup(ALL_MODEL_GROUPS_VALUE);
    void setTableState(null);
  };

  const teamOptions = useMemo(
    () => [
      { value: PERSONAL_TEAM_VALUE, label: i18n.t("modelsAndEndpoints.allModelsTab.personalTeam") },
      ...(teams ?? [])
        .filter((team) => team.team_id)
        .map((team) => ({ value: team.team_id, label: team.team_alias ? team.team_alias : team.team_id })),
    ],
    [teams],
  );

  const selectedTeam = useMemo(
    () => (teams ?? []).find((team) => team.team_id === selectedTeamValue) ?? null,
    [teams, selectedTeamValue],
  );

  const modelToDelete = useMemo(() => {
    if (!deleteModalModelId || !modelData?.data) return null;
    return modelData.data.find((model: ModelData) => model.model_info.id === deleteModalModelId);
  }, [deleteModalModelId, modelData]);

  const handleDeleteModel = async () => {
    if (!accessToken || !deleteModalModelId) return;
    try {
      setDeleteLoading(true);
      await modelDeleteCall(accessToken, deleteModalModelId);
      toast.success(t("modelsAndEndpoints.allModelsTab.toasts.deleted"));
      queryClient.invalidateQueries({ queryKey: ["models", "list"] });
      refetchModels();
    } catch (error) {
      console.error("Error deleting model:", error);
      toast.fromError(error);
    } finally {
      setDeleteLoading(false);
      setDeleteModalModelId(null);
    }
  };

  const handleTogglePause = useCallback(
    async (modelId: string, blocked: boolean) => {
      if (!accessToken) return;
      try {
        setPausingModelId(modelId);
        await modelPatchUpdateCall(accessToken, { blocked }, modelId);
        toast.success(
          blocked
            ? i18n.t("modelsAndEndpoints.allModelsTab.toasts.paused")
            : i18n.t("modelsAndEndpoints.allModelsTab.toasts.resumed"),
        );
        // invalidateQueries already schedules a refetch for active observers
        // on this key — no need to also call refetchModels() (would double-fetch).
        queryClient.invalidateQueries({ queryKey: ["models", "list"] });
      } catch (error) {
        console.error("Error toggling model pause state:", error);
        toast.fromError(error);
      } finally {
        setPausingModelId(null);
      }
    },
    [accessToken, queryClient],
  );

  const handleRefresh = useCallback(() => {
    void refetchModels();
  }, [refetchModels]);

  const handleDeleteClick = useCallback((modelId: string) => {
    setDeleteModalModelId(modelId);
  }, []);

  const handleOpenModelSettings = useCallback(() => {
    setIsModelSettingsModalVisible(true);
  }, []);

  const teamAccessLabel = selectedTeam?.team_alias || selectedTeam?.team_id || "";

  return (
    <div className="w-full">
      <div className="flex flex-col gap-3">
        <AllModelsTable
          data={modelData.data}
          rowCount={rawModelData?.total_count ?? 0}
          isLoading={isLoading}
          isRefreshing={isFetchingModelsInfo}
          onRefresh={handleRefresh}
          sorting={sorting}
          onSortingChange={handleSortingChange}
          pagination={pagination}
          onPaginationChange={handlePaginationChange}
          columnFilters={columnFilters}
          onColumnFiltersChange={handleColumnFiltersChange}
          onResetFilters={resetFilters}
          searchValue={modelNameSearch}
          onSearchChange={handleSearchChange}
          teamOptions={teamOptions}
          selectedTeamValue={selectedTeamValue}
          onTeamChange={handleTeamChange}
          isLoadingTeams={isLoadingTeams}
          viewMode={modelViewMode}
          onViewModeChange={handleViewModeChange}
          onOpenModelSettings={handleOpenModelSettings}
          availableModelGroups={availableModelGroups}
          availableModelAccessGroups={availableModelAccessGroups}
          userRole={userRole}
          userID={userId ?? ""}
          isViewOnly={isViewOnly}
          premiumUser={premiumUser}
          onModelIdClick={setSelectedModelId}
          onTeamIdClick={setSelectedTeamId}
          onDeleteClick={handleDeleteClick}
          onTogglePauseClick={handleTogglePause}
          pausingModelId={pausingModelId}
          credentialLabels={credentialLabels}
        />

        {modelViewMode === "current_team" && (
          <div className="flex items-start gap-2 px-1 text-xs text-muted-foreground">
            <Info className="mt-0.5 size-3.5 shrink-0" />
            {selectedTeamValue === PERSONAL_TEAM_VALUE ? (
              <span>
                <Trans
                  i18nKey="modelsAndEndpoints.allModelsTab.personalHint"
                  components={{
                    keys: <a href={uiHref("api-keys")} className="font-medium text-info hover:underline" />,
                  }}
                />
              </span>
            ) : (
              <span>
                <Trans
                  i18nKey="modelsAndEndpoints.allModelsTab.teamHint"
                  components={{
                    team: <>{teamAccessLabel}</>,
                    keys: <a href={uiHref("api-keys")} className="font-medium text-info hover:underline" />,
                  }}
                />
              </span>
            )}
          </div>
        )}
      </div>

      <DeleteResourceModal
        isOpen={!!deleteModalModelId}
        title={t("modelsAndEndpoints.allModelsTab.deleteModal.title")}
        alertMessage={t("modelsAndEndpoints.allModelsTab.deleteModal.alert")}
        message={t("modelsAndEndpoints.allModelsTab.deleteModal.message")}
        resourceInformationTitle={t("modelsAndEndpoints.allModelsTab.deleteModal.informationTitle")}
        resourceInformation={
          modelToDelete
            ? [
                {
                  label: t("modelsAndEndpoints.allModelsTab.deleteModal.modelName"),
                  value: modelToDelete.model_name || t("modelsAndEndpoints.allModelsTab.deleteModal.notSet"),
                },
                {
                  label: t("modelsAndEndpoints.allModelsTab.deleteModal.litellmModelName"),
                  value: modelToDelete.litellm_model_name || t("modelsAndEndpoints.allModelsTab.deleteModal.notSet"),
                },
                {
                  label: t("modelsAndEndpoints.allModelsTab.deleteModal.provider"),
                  value: modelToDelete.provider || t("modelsAndEndpoints.allModelsTab.deleteModal.notSet"),
                },
                {
                  label: t("modelsAndEndpoints.allModelsTab.deleteModal.createdBy"),
                  value:
                    modelToDelete.model_info?.created_by || t("modelsAndEndpoints.allModelsTab.deleteModal.notSet"),
                },
              ]
            : []
        }
        onCancel={() => setDeleteModalModelId(null)}
        onOk={handleDeleteModel}
        confirmLoading={deleteLoading}
      />
      <ModelSettingsModal
        isVisible={isModelSettingsModalVisible}
        onCancel={() => setIsModelSettingsModalVisible(false)}
        onSuccess={() => setIsModelSettingsModalVisible(false)}
      />
    </div>
  );
};

export default AllModelsTab;
