"use client";

import { ROUTING_STATUS_FILTER_ID } from "../utils/routingStatus";

import { ColumnFiltersState, OnChangeFn, PaginationState, SortingState } from "@tanstack/react-table";
import type { ParseKeys } from "i18next";
import { Search, Settings } from "lucide-react";
import { useMemo, useState } from "react";
import { useTranslation } from "react-i18next";

import { ModelData } from "@/components/model_dashboard/types";
import { useControlPlane } from "@/contexts/ControlPlaneContext";
import { ControlPlaneActionTooltip } from "@/components/ControlPlaneShared";
import {
  DataTable,
  DataTableFilterDrawer,
  DataTableFilterField,
  DataTableToolbar,
} from "@/components/shared/DataTable";
import { SearchSelect } from "@/components/shared/SearchSelect";
import { Button } from "@/components/ui/button";
import { Select, SelectContent, SelectItem, SelectTrigger } from "@/components/ui/select";
import { ToolbarSeparator } from "@/components/shared/ToolbarSeparator";
import i18n from "@/i18n/i18n";

import {
  ACCESS_GROUPS_COLUMN_ID,
  CREATED_BY_COLUMN_ID,
  getModelsTableColumns,
  MODEL_NAME_COLUMN_ID,
  MODEL_ID_COLUMN_ID,
  TEAM_ID_COLUMN_ID,
  STATUS_COLUMN_ID,
} from "./ModelsTableColumns";

export type ModelViewMode = "all" | "current_team";

export const PERSONAL_TEAM_VALUE = "personal";
export const ALL_MODEL_GROUPS_VALUE = "all";
export const WILDCARD_MODEL_GROUP_VALUE = "wildcard";

const PAGE_SIZE_OPTIONS = [10, 25, 50, 100];
const ALL_PROXY_MODELS_LABEL: ParseKeys = "modelsAndEndpoints.allModelsTable.allProxyModels";

const FILTER_LABELS: Record<string, ParseKeys> = {
  [MODEL_NAME_COLUMN_ID]: "modelsAndEndpoints.allModelsTable.filterLabels.publicModelName",
  [ACCESS_GROUPS_COLUMN_ID]: "modelsAndEndpoints.allModelsTable.filterLabels.modelAccessGroup",
  [ROUTING_STATUS_FILTER_ID]: "modelsAndEndpoints.allModelsTable.filterLabels.status",
};

const ROUTING_STATUS_FILTER_VALUES = {
  all: "modelsAndEndpoints.allModelsTable.status.all",
  active: "modelsAndEndpoints.allModelsTable.status.active",
  paused: "modelsAndEndpoints.allModelsTable.status.paused",
} as const;

const VIEW_MODE_LABELS: Record<ModelViewMode, ParseKeys> = {
  current_team: "modelsAndEndpoints.allModelsTable.viewModes.currentTeam",
  all: ALL_PROXY_MODELS_LABEL,
};

export interface ModelsTableTeamOption {
  value: string;
  label: string;
}

interface AllModelsTableProps {
  data: ModelData[];
  rowCount: number;
  isLoading: boolean;
  isRefreshing: boolean;
  onRefresh: () => void;
  sorting: SortingState;
  onSortingChange: OnChangeFn<SortingState>;
  pagination: PaginationState;
  onPaginationChange: OnChangeFn<PaginationState>;
  columnFilters: ColumnFiltersState;
  onColumnFiltersChange: OnChangeFn<ColumnFiltersState>;
  onResetFilters: () => void;
  searchValue: string;
  onSearchChange: (value: string) => void;
  teamOptions: ModelsTableTeamOption[];
  selectedTeamValue: string;
  onTeamChange: (value: string) => void;
  isLoadingTeams: boolean;
  viewMode: ModelViewMode;
  onViewModeChange: (viewMode: ModelViewMode) => void;
  onOpenModelSettings: () => void;
  availableModelGroups: string[];
  availableModelAccessGroups: string[];
  userRole: string;
  userID: string;
  isViewOnly: boolean;
  premiumUser: boolean;
  onModelIdClick: (modelId: string) => void;
  onTeamIdClick: (teamId: string) => void;
  onDeleteClick: (modelId: string) => void;
  onTogglePauseClick: (modelId: string, blocked: boolean) => void | Promise<void>;
  pausingModelId: string | null;
  credentialLabels?: ReadonlyMap<string, string>;
}

function EmptyState() {
  const { t } = useTranslation();
  return (
    <div className="flex flex-col items-center gap-1 py-6">
      <div className="mb-1 flex size-11 items-center justify-center rounded-xl bg-muted">
        <Search className="size-5 text-muted-foreground" />
      </div>
      <div className="text-base font-semibold text-foreground">
        {t("modelsAndEndpoints.allModelsTable.empty.title")}
      </div>
      <div className="max-w-80 text-sm text-muted-foreground">
        {t("modelsAndEndpoints.allModelsTable.empty.description")}
      </div>
    </div>
  );
}

export function AllModelsTable({
  data,
  rowCount,
  isLoading,
  isRefreshing,
  onRefresh,
  sorting,
  onSortingChange,
  pagination,
  onPaginationChange,
  columnFilters,
  onColumnFiltersChange,
  onResetFilters,
  searchValue,
  onSearchChange,
  teamOptions,
  selectedTeamValue,
  onTeamChange,
  isLoadingTeams,
  viewMode,
  onViewModeChange,
  onOpenModelSettings,
  availableModelGroups,
  availableModelAccessGroups,
  userRole,
  userID,
  isViewOnly,
  premiumUser,
  onModelIdClick,
  onTeamIdClick,
  onDeleteClick,
  onTogglePauseClick,
  pausingModelId,
  credentialLabels,
}: AllModelsTableProps) {
  const { t } = useTranslation();
  const controlPlane = useControlPlane();
  const [filtersOpen, setFiltersOpen] = useState(false);

  const columns = useMemo(() => {
    const columnDeps = {
      userRole,
      userID,
      isViewOnly,
      premiumUser,
      onModelIdClick,
      onTeamIdClick,
      onDeleteClick,
      onTogglePauseClick,
      pausingModelId,
      credentialLabels,
    };
    return getModelsTableColumns(columnDeps);
  }, [
    userRole,
    userID,
    isViewOnly,
    premiumUser,
    onModelIdClick,
    onTeamIdClick,
    onDeleteClick,
    onTogglePauseClick,
    pausingModelId,
    credentialLabels,
  ]);

  const modelGroupOptions = useMemo(
    () => [
      { label: i18n.t(ALL_PROXY_MODELS_LABEL), value: ALL_MODEL_GROUPS_VALUE },
      { label: i18n.t("modelsAndEndpoints.allModelsTable.wildcardModels"), value: WILDCARD_MODEL_GROUP_VALUE },
      ...availableModelGroups
        .filter((group) => group !== ALL_MODEL_GROUPS_VALUE && group !== WILDCARD_MODEL_GROUP_VALUE)
        .map((group) => ({ label: group, value: group })),
    ],
    [availableModelGroups],
  );

  const accessGroupOptions = useMemo(
    () => [
      { label: i18n.t("modelsAndEndpoints.allModelsTable.allAccessGroups"), value: ALL_MODEL_GROUPS_VALUE },
      ...availableModelAccessGroups
        .filter((accessGroup) => typeof accessGroup === "string" && accessGroup !== ALL_MODEL_GROUPS_VALUE)
        .map((accessGroup) => ({ label: accessGroup, value: accessGroup })),
    ],
    [availableModelAccessGroups],
  );

  const formatFilterValue = (columnId: string, value: unknown): string => {
    const raw = String(value);
    if (columnId === MODEL_NAME_COLUMN_ID && raw === WILDCARD_MODEL_GROUP_VALUE) {
      return t("modelsAndEndpoints.allModelsTable.wildcardModels");
    }
    if (columnId === ROUTING_STATUS_FILTER_ID) {
      return Object.hasOwn(ROUTING_STATUS_FILTER_VALUES, raw)
        ? t(ROUTING_STATUS_FILTER_VALUES[raw as keyof typeof ROUTING_STATUS_FILTER_VALUES])
        : raw;
    }
    return raw;
  };

  const selectedTeamLabel =
    teamOptions.find((option) => option.value === selectedTeamValue)?.label ?? teamOptions[0]?.label ?? "";

  return (
    <DataTable
      data={data}
      columns={columns}
      getRowId={(row, index) => row.model_info?.id ?? String(index)}
      sortingMode="server"
      sorting={sorting}
      onSortingChange={onSortingChange}
      enableSortingRemoval
      paginationMode="server"
      pagination={pagination}
      onPaginationChange={onPaginationChange}
      rowCount={rowCount}
      pageSizeOptions={PAGE_SIZE_OPTIONS}
      filterMode="server"
      columnFilters={columnFilters}
      onColumnFiltersChange={onColumnFiltersChange}
      defaultColumnVisibility={{
        [STATUS_COLUMN_ID]: false,
        [MODEL_ID_COLUMN_ID]: false,
        [CREATED_BY_COLUMN_ID]: false,
        [TEAM_ID_COLUMN_ID]: false,
        [ACCESS_GROUPS_COLUMN_ID]: false,
      }}
      enableColumnResizing
      isLoading={isLoading}
      loadingMessage={t("modelsAndEndpoints.allModelsTable.loading")}
      noDataMessage={<EmptyState />}
      size="default"
      toolbar={(table) => (
        <>
          <DataTableToolbar
            table={table}
            searchValue={searchValue}
            onSearchChange={onSearchChange}
            searchPlaceholder={t("modelsAndEndpoints.allModelsTable.searchPlaceholder")}
            onOpenFilters={() => setFiltersOpen(true)}
            onRefresh={onRefresh}
            isRefreshing={isRefreshing}
            filterLabels={Object.fromEntries(
              Object.entries(FILTER_LABELS).map(([columnId, labelKey]) => [columnId, t(labelKey)]),
            )}
            formatFilterValue={formatFilterValue}
          >
            <Select value={selectedTeamValue} onValueChange={(value) => onTeamChange(String(value))}>
              <SelectTrigger
                size="sm"
                aria-label={t("modelsAndEndpoints.allModelsTable.currentTeam")}
                data-testid="models-team-select"
                className="max-w-64 gap-2"
              >
                <span className="text-muted-foreground">{t("modelsAndEndpoints.allModelsTable.team")}</span>
                <span className="truncate font-medium">{selectedTeamLabel}</span>
              </SelectTrigger>
              <SelectContent>
                {teamOptions.map((option) => (
                  <SelectItem
                    key={option.value}
                    value={option.value}
                    disabled={isLoadingTeams}
                    className="[&>div]:min-w-0"
                  >
                    <span data-slot="select-item-label" className="min-w-0 truncate" title={option.label}>
                      {option.label}
                    </span>
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>

            <Select value={viewMode} onValueChange={(value) => onViewModeChange(value as ModelViewMode)}>
              <SelectTrigger
                size="sm"
                aria-label={t("modelsAndEndpoints.allModelsTable.view")}
                data-testid="models-view-select"
                className="gap-2"
              >
                <span className="text-muted-foreground">{t("modelsAndEndpoints.allModelsTable.view")}</span>
                <span className="truncate">{t(VIEW_MODE_LABELS[viewMode])}</span>
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="current_team">{t(VIEW_MODE_LABELS.current_team)}</SelectItem>
                <SelectItem value="all">{t(VIEW_MODE_LABELS.all)}</SelectItem>
              </SelectContent>
            </Select>

            <ToolbarSeparator className="mx-0.5" />

            <ControlPlaneActionTooltip reason={controlPlane ? t("controlPlane.actionUnavailable") : undefined}>
              <Button
                variant="outline"
                size="icon-sm"
                aria-label={t("modelsAndEndpoints.allModelsTable.modelSettings")}
                title={controlPlane ? undefined : t("modelsAndEndpoints.allModelsTable.modelSettings")}
                disabled={Boolean(controlPlane)}
                data-testid="models-settings-trigger"
                onClick={onOpenModelSettings}
              >
                <Settings />
              </Button>
            </ControlPlaneActionTooltip>
          </DataTableToolbar>
          <DataTableFilterDrawer
            table={table}
            open={filtersOpen}
            onOpenChange={setFiltersOpen}
            title={t("modelsAndEndpoints.allModelsTable.filters.title")}
            description={t("modelsAndEndpoints.allModelsTable.filters.description")}
            resetLabel={t("modelsAndEndpoints.allModelsTable.filters.reset")}
            onReset={onResetFilters}
          >
            {({ get, set }) => (
              <>
                <DataTableFilterField label={t("modelsAndEndpoints.allModelsTable.filters.publicModelName")}>
                  <SearchSelect
                    options={modelGroupOptions}
                    value={(get(MODEL_NAME_COLUMN_ID) as string) ?? ALL_MODEL_GROUPS_VALUE}
                    onValueChange={(value) =>
                      set(MODEL_NAME_COLUMN_ID, value === ALL_MODEL_GROUPS_VALUE ? undefined : value ?? undefined)
                    }
                    placeholder={t("modelsAndEndpoints.allModelsTable.filters.publicModelNamePlaceholder")}
                    emptyText={t("modelsAndEndpoints.allModelsTable.filters.publicModelNameEmpty")}
                  />
                </DataTableFilterField>
                <DataTableFilterField label={t("modelsAndEndpoints.allModelsTable.filters.status")}>
                  <Select
                    value={(get(ROUTING_STATUS_FILTER_ID) as string) ?? "all"}
                    onValueChange={(value) =>
                      set(ROUTING_STATUS_FILTER_ID, value === "all" ? undefined : (value as "active" | "paused"))
                    }
                  >
                    <SelectTrigger
                      aria-label={t("modelsAndEndpoints.allModelsTable.filters.statusAriaLabel")}
                      className="w-full"
                    >
                      {t(
                        ROUTING_STATUS_FILTER_VALUES[
                          (get(ROUTING_STATUS_FILTER_ID) as keyof typeof ROUTING_STATUS_FILTER_VALUES) ?? "all"
                        ] ?? ROUTING_STATUS_FILTER_VALUES.all,
                      )}
                    </SelectTrigger>
                    <SelectContent>
                      {(
                        Object.keys(ROUTING_STATUS_FILTER_VALUES) as Array<keyof typeof ROUTING_STATUS_FILTER_VALUES>
                      ).map((value) => (
                        <SelectItem key={value} value={value}>
                          {t(ROUTING_STATUS_FILTER_VALUES[value])}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </DataTableFilterField>
                <DataTableFilterField label={t("modelsAndEndpoints.allModelsTable.filters.modelAccessGroup")}>
                  <SearchSelect
                    options={accessGroupOptions}
                    value={(get(ACCESS_GROUPS_COLUMN_ID) as string) ?? ALL_MODEL_GROUPS_VALUE}
                    onValueChange={(value) =>
                      set(ACCESS_GROUPS_COLUMN_ID, value === ALL_MODEL_GROUPS_VALUE ? undefined : value ?? undefined)
                    }
                    placeholder={t("modelsAndEndpoints.allModelsTable.filters.modelAccessGroupPlaceholder")}
                    emptyText={t("modelsAndEndpoints.allModelsTable.filters.modelAccessGroupEmpty")}
                  />
                </DataTableFilterField>
              </>
            )}
          </DataTableFilterDrawer>
        </>
      )}
    />
  );
}
