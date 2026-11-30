"use client";

import { useKeyInfo } from "@/app/(dashboard)/hooks/keys/useKeyInfo";
import { useAllKeysForRollup, useKeys } from "@/app/(dashboard)/hooks/keys/useKeys";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { useOrganizations } from "@/app/(dashboard)/hooks/organizations/useOrganizations";
import { useTeamMemberBudgets } from "@/app/(dashboard)/hooks/teams/useTeamMemberBudgets";
import { useApplyUserBudgetToTeamKeys } from "@/app/(dashboard)/hooks/uiSettings/useApplyUserBudgetToTeamKeys";
import { useAllTeams } from "@/app/(dashboard)/hooks/teams/useTeams";
import { DEBOUNCE_WAIT_MS } from "@/utils/debounceConstants";
import {
  createSelectionColumn,
  DataTable,
  DataTableFilterDrawer,
  DataTableFilterField,
  type FilterDraft,
  DataTableToolbar,
  usePersistedColumnVisibility,
  useUrlTableState,
  type UrlTableStateOptions,
} from "@/components/shared/DataTable";
import { SearchSelect } from "@/components/shared/SearchSelect";
import { PageContent } from "@/components/shared/Page";
import { PageHeader, PageHeaderControls, PageHeaderDescription, PageHeaderTitle } from "@/components/shared/PageHeader";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { useDebouncedValue } from "@tanstack/react-pacer/debouncer";
import {
  ColumnFiltersState,
  functionalUpdate,
  OnChangeFn,
  type Row,
  type RowSelectionState,
  type Table,
} from "@tanstack/react-table";
import { KeyRound } from "lucide-react";
import { parseAsString, parseAsStringLiteral, useQueryState } from "nuqs";
import { useResetDetailState } from "@/hooks/useUrlTab";
import React, { useCallback, useMemo, useState } from "react";
import type { ParseKeys } from "i18next";
import { useTranslation } from "react-i18next";
import { canModifyKey } from "@/utils/keyPermissions";
import { hasProxyWideSpendView, isProxyAdminRole } from "@/utils/roles";

import { KeyResponse, Team } from "../key_team_helpers/key_list";
import KeyInfoView from "../templates/key_info_view";
import { KeyDetailSkeleton } from "../templates/key_detail/KeyDetailSkeleton";
import { getKeyTableColumns, KEY_TABLE_HIDDEN_COLUMNS, KEY_TABLE_SORT_FIELDS } from "./keyTableColumns";
import { VirtualKeysBulkActions } from "./VirtualKeysBulkActions";
import { VirtualKeysOwnerRollup } from "./VirtualKeysOwnerRollup";

interface VirtualKeysTableProps {
  headerActions?: React.ReactNode;
}

const GROUP_BY_VALUES = ["key", "owner"] as const;
type GroupByMode = (typeof GROUP_BY_VALUES)[number];
const groupByParser = parseAsStringLiteral(GROUP_BY_VALUES).withDefault("key");

function VirtualKeysViewModeToggle({
  value,
  onChange,
  label,
  byKeyLabel,
  byOwnerLabel,
}: {
  value: GroupByMode;
  onChange: (next: GroupByMode) => void;
  label: string;
  byKeyLabel: string;
  byOwnerLabel: string;
}) {
  return (
    <Tabs
      value={value}
      onValueChange={(next) => {
        if (next === "key" || next === "owner") {
          onChange(next);
        }
      }}
    >
      <TabsList className="h-8" aria-label={label}>
        <TabsTrigger value="key" className="px-2.5 text-xs">
          {byKeyLabel}
        </TabsTrigger>
        <TabsTrigger value="owner" className="px-2.5 text-xs">
          {byOwnerLabel}
        </TabsTrigger>
      </TabsList>
    </Tabs>
  );
}

function VirtualKeysFilterDrawer<TData>({
  table,
  open,
  onOpenChange,
  teamOptions,
  orgOptions,
  statusFilterItems,
}: {
  table: Table<TData>;
  open: boolean;
  onOpenChange: (open: boolean) => void;
  teamOptions: Array<{ value: string; label: string }>;
  orgOptions: Array<{ value: string; label: string }>;
  statusFilterItems: Array<{ value: string; label: string }>;
}) {
  const { t } = useTranslation();
  return (
    <DataTableFilterDrawer
      table={table}
      open={open}
      onOpenChange={onOpenChange}
      title={t("apiKeys.virtualKeysTable.filters.title")}
      description={t("apiKeys.virtualKeysTable.filters.description")}
    >
      {({ get, set }: FilterDraft<"key_hash" | "org_id" | "status" | "team_id" | "user_id">) => (
        <>
          <DataTableFilterField label={t("apiKeys.virtualKeysTable.filters.team")}>
            <SearchSelect
              options={teamOptions}
              value={(get("team_id") as string) || undefined}
              onValueChange={(value) => set("team_id", value ?? undefined)}
              placeholder={t("apiKeys.virtualKeysTable.filters.teamPlaceholder")}
              emptyText={t("apiKeys.virtualKeysTable.filters.teamEmpty")}
            />
          </DataTableFilterField>
          <DataTableFilterField label={t("apiKeys.virtualKeysTable.filters.organization")}>
            <SearchSelect
              options={orgOptions}
              value={(get("org_id") as string) || undefined}
              onValueChange={(value) => set("org_id", value ?? undefined)}
              placeholder={t("apiKeys.virtualKeysTable.filters.organizationPlaceholder")}
              emptyText={t("apiKeys.virtualKeysTable.filters.organizationEmpty")}
            />
          </DataTableFilterField>
          <DataTableFilterField label={t("apiKeys.virtualKeysTable.filters.userId")}>
            <Input
              value={(get("user_id") as string) ?? ""}
              onChange={(event) => set("user_id", event.target.value)}
              placeholder={t("apiKeys.virtualKeysTable.filters.userIdPlaceholder")}
            />
          </DataTableFilterField>
          <DataTableFilterField label={t("apiKeys.virtualKeysTable.filters.keyId")}>
            <Input
              value={(get("key_hash") as string) ?? ""}
              onChange={(event) => set("key_hash", event.target.value)}
              placeholder={t("apiKeys.virtualKeysTable.filters.keyIdPlaceholder")}
            />
          </DataTableFilterField>
          <DataTableFilterField label={t("apiKeys.virtualKeysTable.filters.status")}>
            <Select
              items={statusFilterItems}
              value={(get("status") as string) || ALL_STATUSES}
              onValueChange={(value) => set("status", value === ALL_STATUSES ? undefined : value)}
            >
              <SelectTrigger className="w-full" aria-label={t("apiKeys.virtualKeysTable.filters.status")}>
                <SelectValue placeholder={t("apiKeys.virtualKeysTable.filters.statusPlaceholder")} />
              </SelectTrigger>
              <SelectContent>
                {statusFilterItems.map((item) => (
                  <SelectItem key={item.value} value={item.value}>
                    {item.label}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </DataTableFilterField>
        </>
      )}
    </DataTableFilterDrawer>
  );
}

const FILTER_COLUMNS = ["team_id", "org_id", "user_id", "key_hash", "status"] as const;
type FilterColumn = (typeof FILTER_COLUMNS)[number];

const FILTER_LABELS: Record<FilterColumn, ParseKeys> = {
  team_id: "apiKeys.virtualKeysTable.filterLabels.team",
  org_id: "apiKeys.virtualKeysTable.filterLabels.organization",
  user_id: "apiKeys.virtualKeysTable.filterLabels.userId",
  key_hash: "apiKeys.virtualKeysTable.filterLabels.keyId",
  status: "apiKeys.virtualKeysTable.filterLabels.status",
};

const KEY_STATUS_VALUES = ["active", "expired", "revoked", "deleted"] as const;
type KeyStatusFilter = (typeof KEY_STATUS_VALUES)[number];
const ALL_STATUSES = "all";

const KEY_STATUS_LABELS: Record<KeyStatusFilter, ParseKeys> = {
  active: "apiKeys.virtualKeysTable.statuses.active",
  expired: "apiKeys.virtualKeysTable.statuses.expired",
  revoked: "apiKeys.virtualKeysTable.statuses.revoked",
  deleted: "apiKeys.virtualKeysTable.statuses.deleted",
};

const STATUS_FILTER_ITEMS: readonly { value: string; labelKey: ParseKeys }[] = [
  { value: ALL_STATUSES, labelKey: "apiKeys.virtualKeysTable.statuses.all" },
  ...KEY_STATUS_VALUES.map((value) => ({ value, labelKey: KEY_STATUS_LABELS[value] })),
];

const isKeyStatusFilter = (value: unknown): value is KeyStatusFilter =>
  (KEY_STATUS_VALUES as readonly unknown[]).includes(value);

const isUsableFilter = (filter: ColumnFiltersState[number]): boolean =>
  filter.id !== "status" || isKeyStatusFilter(filter.value);

const TABLE_STATE_OPTIONS: UrlTableStateOptions<FilterColumn> = {
  sortFields: KEY_TABLE_SORT_FIELDS,
  defaultSort: { id: "created_at", desc: true },
  defaultPageSize: 50,
  maxPageSize: 100,
  filterColumns: FILTER_COLUMNS,
  urlKeys: {
    search: "key_search",
    filter_team_id: "filter_team",
    filter_org_id: "filter_org",
    filter_user_id: "filter_user",
    filter_key_hash: "filter_key_id",
  },
};

const appliedFilter = (filters: ColumnFiltersState, column: FilterColumn): string | undefined => {
  const value = filters.find((filter) => filter.id === column)?.value;
  return typeof value === "string" ? value : undefined;
};

function useScopedRowSelection(scope: string) {
  const [selection, setSelection] = useState<{ scope: string; enabled: boolean; rows: RowSelectionState }>({
    scope,
    enabled: false,
    rows: {},
  });
  if (selection.scope !== scope) {
    setSelection({ scope, enabled: false, rows: {} });
  }
  const selectionMode = selection.scope === scope && selection.enabled;
  const rowSelection = selection.scope === scope ? selection.rows : {};
  const setSelectionMode = (enabled: boolean) => setSelection({ scope, enabled, rows: {} });
  const onRowSelectionChange: OnChangeFn<RowSelectionState> = (updater) =>
    setSelection((current) => ({
      scope,
      enabled: current.scope === scope && current.enabled,
      rows: functionalUpdate(updater, current.scope === scope ? current.rows : {}),
    }));
  return { rowSelection, onRowSelectionChange, selectionMode, setSelectionMode };
}

function buildVirtualKeyQueryOptions(
  columnFilters: ColumnFiltersState,
  searchQuery: string,
  activeSort: { id: string; desc: boolean },
) {
  const baseFilterOptions = {
    teamID: appliedFilter(columnFilters, "team_id"),
    organizationID: appliedFilter(columnFilters, "org_id"),
    userID: appliedFilter(columnFilters, "user_id"),
    keyHash: appliedFilter(columnFilters, "key_hash"),
    status: appliedFilter(columnFilters, "status"),
  };
  const keyListOptions = {
    ...baseFilterOptions,
    search: searchQuery.trim() || undefined,
    sortBy: activeSort.id,
    sortOrder: activeSort.desc ? "desc" : "asc",
    expand: "user",
  };
  return { baseFilterOptions, keyListOptions };
}

function computeBulkSelectionFlags({
  accessToken,
  userId,
  isViewOnly,
  isAuthorized,
  isAuthLoading,
  status,
  isPending,
  isPlaceholderData,
  hasKeys,
  searchInput,
  searchQuery,
}: {
  accessToken: string | null;
  userId: string | null;
  isViewOnly: boolean;
  isAuthorized: boolean;
  isAuthLoading: boolean;
  status: string | undefined;
  isPending: boolean;
  isPlaceholderData: boolean;
  hasKeys: boolean;
  searchInput: string;
  searchQuery: string;
}) {
  const isReadOnly = isViewOnly || !isAuthorized || isAuthLoading;
  const bulkSelectionAllowed = Boolean(accessToken && userId) && !isReadOnly && status !== "deleted";
  const hasCurrentRows = !isPending && !isPlaceholderData && hasKeys;
  const selectionReady = bulkSelectionAllowed && hasCurrentRows && searchInput === searchQuery;
  return { bulkSelectionAllowed, selectionReady };
}

function VirtualKeysSelectedKeyView({
  selectedKeyId,
  selectedKey,
  selectedKeyLoadFailed,
  userRole,
  allTeams,
  onClose,
  onDelete,
  onKeyDataUpdate,
}: {
  selectedKeyId: string;
  selectedKey: KeyResponse | undefined;
  selectedKeyLoadFailed: boolean;
  userRole: string | null | undefined;
  allTeams: Team[];
  onClose: () => void;
  onDelete: () => unknown;
  onKeyDataUpdate: (updated: Partial<KeyResponse>) => void;
}) {
  const { t } = useTranslation();
  if (!selectedKey && !selectedKeyLoadFailed) {
    return (
      <KeyDetailSkeleton
        keyId={selectedKeyId}
        backButtonText={t("keyDetail.keyInfoView.backToKeys")}
        onBack={onClose}
        showAutoRouter={hasProxyWideSpendView(userRole)}
      />
    );
  }
  return (
    <div className="w-full h-full overflow-hidden">
      <KeyInfoView
        keyId={selectedKeyId}
        onClose={onClose}
        keyData={selectedKey}
        teams={allTeams}
        onDelete={onDelete}
        onKeyDataUpdate={onKeyDataUpdate}
      />
    </div>
  );
}

export function VirtualKeysTable({ headerActions }: VirtualKeysTableProps) {
  const { t } = useTranslation();
  const { accessToken, token, userId, userRole, isViewOnly, isAuthorized, isLoading: isAuthLoading } = useAuthorized();
  const { data: fetchedOrganizations } = useOrganizations();
  const organizations = useMemo(() => fetchedOrganizations ?? [], [fetchedOrganizations]);
  const { data: fetchedTeams } = useAllTeams();
  const allTeams = useMemo<Team[]>(() => fetchedTeams ?? [], [fetchedTeams]);

  const resetDetailState = useResetDetailState();
  const [selectedKeyId, setSelectedKeyId] = useQueryState("key", parseAsString.withOptions({ history: "push" }));
  const [groupBy, setGroupBy] = useQueryState("group_by", groupByParser);
  const {
    search: searchInput,
    setSearch,
    sorting,
    onSortingChange,
    pagination,
    onPaginationChange,
    columnFilters: urlColumnFilters,
    onColumnFiltersChange: setUrlColumnFilters,
  } = useUrlTableState(TABLE_STATE_OPTIONS);
  const columnFilters = useMemo(() => urlColumnFilters.filter(isUsableFilter), [urlColumnFilters]);
  const onColumnFiltersChange = useCallback<OnChangeFn<ColumnFiltersState>>(
    (updaterOrValue) => setUrlColumnFilters(functionalUpdate(updaterOrValue, columnFilters)),
    [columnFilters, setUrlColumnFilters],
  );
  const { columnVisibility, onColumnVisibilityChange } = usePersistedColumnVisibility(
    "virtual-keys",
    KEY_TABLE_HIDDEN_COLUMNS,
  );
  const [filtersOpen, setFiltersOpen] = useState(false);
  const [searchQuery] = useDebouncedValue(searchInput, { wait: DEBOUNCE_WAIT_MS });

  const isOwnerView = groupBy === "owner";
  const [activeSort] = sorting;
  const { baseFilterOptions, keyListOptions } = buildVirtualKeyQueryOptions(columnFilters, searchQuery, activeSort);

  const useKeysArgs: Parameters<typeof useKeys> = isOwnerView
    ? [pagination.pageIndex + 1, pagination.pageSize, keyListOptions, { enabled: false }]
    : [pagination.pageIndex + 1, pagination.pageSize, keyListOptions];

  const { data: keys, isPending, isPlaceholderData, isFetching, isError, refetch } = useKeys(...useKeysArgs);

  const {
    data: rollupData,
    isPending: isRollupPending,
    isPlaceholderData: isRollupPlaceholderData,
    isFetching: isRollupFetching,
    isError: isRollupError,
    refetch: refetchRollup,
  } = useAllKeysForRollup(baseFilterOptions, { enabled: isOwnerView });

  const keyList = useMemo(() => keys?.keys ?? [], [keys]);
  const rollupKeyList = useMemo(() => rollupData?.keys ?? [], [rollupData]);
  const rowCount = keys?.total_count ?? 0;
  const refetchActiveView = useCallback(() => {
    if (isOwnerView) {
      return refetchRollup?.();
    }
    return refetch?.();
  }, [isOwnerView, refetch, refetchRollup]);

  const memberBudgetUserIds = useMemo(
    () =>
      keyList.reduce<Record<string, string[]>>(
        (byTeam, key) =>
          key.max_budget == null && key.team_id && key.user_id
            ? { ...byTeam, [key.team_id]: [...(byTeam[key.team_id] ?? []), key.user_id] }
            : byTeam,
        {},
      ),
    [keyList],
  );
  const teamMemberBudgets = useTeamMemberBudgets(memberBudgetUserIds);
  const applyUserBudgetToTeamKeys = useApplyUserBudgetToTeamKeys();

  const handleSelectKey = useCallback(
    (key: KeyResponse) => {
      resetDetailState();
      void setSelectedKeyId(key.token);
    },
    [resetDetailState, setSelectedKeyId],
  );

  const columnDeps = useMemo(
    () => ({
      allTeams,
      organizations,
      teamMemberBudgets,
      onSelectKey: handleSelectKey,
      applyUserBudgetToTeamKeys,
    }),
    [allTeams, organizations, teamMemberBudgets, handleSelectKey, applyUserBudgetToTeamKeys],
  );
  const bulkSelectionInput = {
    accessToken,
    userId,
    isViewOnly,
    isAuthorized,
    isAuthLoading,
    status: keyListOptions.status,
    isPending,
    isPlaceholderData,
    hasKeys: keys !== undefined,
    searchInput,
    searchQuery,
  };
  const { bulkSelectionAllowed, selectionReady } = computeBulkSelectionFlags(bulkSelectionInput);
  const selectionScope = JSON.stringify([
    token,
    accessToken,
    userId,
    userRole,
    isViewOnly,
    isAuthorized,
    isAuthLoading,
    pagination,
    sorting,
    searchInput,
    searchQuery,
    columnFilters,
    selectedKeyId,
  ]);
  const { rowSelection, onRowSelectionChange, selectionMode, setSelectionMode } = useScopedRowSelection(selectionScope);
  const isRowSelectable = (row: Row<KeyResponse>) => {
    const selectionActive = selectionMode && selectionReady;
    const keyIsActive = Boolean(row.original.token) && !row.original.deleted_at;
    if (!selectionActive || !keyIsActive) return false;
    return canModifyKey(row.original, allTeams, userId, userRole);
  };
  const columns = useMemo(() => {
    const keyColumns = getKeyTableColumns(columnDeps, t);
    if (!bulkSelectionAllowed || !selectionMode) return keyColumns;
    return [
      createSelectionColumn<KeyResponse>({
        rowAriaLabel: ({ original }) =>
          t("apiKeys.virtualKeysTable.bulkDelete.selectKey", { key: original.key_alias || original.token }),
      }),
      ...keyColumns,
    ];
  }, [columnDeps, t, bulkSelectionAllowed, selectionMode]);

  const selectedKeyFromList = useMemo(() => {
    const activeKeys = isOwnerView ? rollupKeyList : keyList;
    return activeKeys.find((key) => key.token === selectedKeyId);
  }, [isOwnerView, keyList, rollupKeyList, selectedKeyId]);
  const { data: fetchedSelectedKey, isError: selectedKeyLoadFailed } = useKeyInfo(selectedKeyId, {
    enabled: !selectedKeyFromList,
  });
  const selectedKey = selectedKeyFromList ?? fetchedSelectedKey;

  const teamOptions = useMemo(
    () =>
      allTeams.map((team) => ({
        label: team.team_alias || team.team_id,
        value: team.team_id,
        sublabel: team.team_alias ? team.team_id : undefined,
      })),
    [allTeams],
  );

  const orgOptions = useMemo(
    () =>
      organizations
        .filter((org) => org.organization_id)
        .map((org) => {
          const id = org.organization_id as string;
          return { label: org.organization_alias || id, value: id, sublabel: org.organization_alias ? id : undefined };
        }),
    [organizations],
  );

  const handleSelectedKeyDataUpdate = useCallback(
    (updated: Partial<KeyResponse>) => {
      const rotatedToken = updated.token ?? updated.token_id;
      if (!rotatedToken || rotatedToken === selectedKeyId) return;
      void setSelectedKeyId(rotatedToken, { history: "replace" });
      void refetchActiveView();
    },
    [refetchActiveView, selectedKeyId, setSelectedKeyId],
  );

  const formatFilterValue = useCallback(
    (columnId: string, value: unknown): string => {
      const raw = String(value);
      if (columnId === "team_id") {
        return allTeams.find((team) => team.team_id === raw)?.team_alias || raw;
      }
      if (columnId === "org_id") {
        return organizations.find((org) => org.organization_id === raw)?.organization_alias || raw;
      }
      if (columnId === "status" && isKeyStatusFilter(raw)) {
        return t(KEY_STATUS_LABELS[raw]);
      }
      return raw;
    },
    [allTeams, organizations, t],
  );
  const filterLabels = Object.fromEntries(FILTER_COLUMNS.map((column) => [column, t(FILTER_LABELS[column])]));
  const statusFilterItems = STATUS_FILTER_ITEMS.map(({ value, labelKey }) => ({ value, label: t(labelKey) }));

  if (selectedKeyId) {
    return (
      <VirtualKeysSelectedKeyView
        selectedKeyId={selectedKeyId}
        selectedKey={selectedKey}
        selectedKeyLoadFailed={selectedKeyLoadFailed}
        userRole={userRole}
        allTeams={allTeams}
        onClose={() => {
          resetDetailState();
          void setSelectedKeyId(null);
        }}
        onDelete={refetchActiveView}
        onKeyDataUpdate={handleSelectedKeyDataUpdate}
      />
    );
  }

  const viewModeToggle = (
    <VirtualKeysViewModeToggle
      value={groupBy}
      onChange={(next) => {
        void setGroupBy(next);
      }}
      label={t("apiKeys.virtualKeysTable.viewMode.label")}
      byKeyLabel={t("apiKeys.virtualKeysTable.viewMode.byKey")}
      byOwnerLabel={t("apiKeys.virtualKeysTable.viewMode.byOwner")}
    />
  );

  const renderFilterDrawer = <TData,>(table: Table<TData>) => (
    <VirtualKeysFilterDrawer
      table={table}
      open={filtersOpen}
      onOpenChange={setFiltersOpen}
      teamOptions={teamOptions}
      orgOptions={orgOptions}
      statusFilterItems={statusFilterItems}
    />
  );

  return (
    <PageContent>
      <PageHeader>
        <PageHeaderTitle>
          <KeyRound />
          {t("apiKeys.virtualKeysTable.title")}
        </PageHeaderTitle>
        <PageHeaderDescription>{t("apiKeys.virtualKeysTable.description")}</PageHeaderDescription>
        {headerActions != null && <PageHeaderControls>{headerActions}</PageHeaderControls>}
      </PageHeader>
      {isOwnerView ? (
        <VirtualKeysOwnerRollup
          keys={rollupKeyList}
          isLoading={isRollupPending || isRollupPlaceholderData}
          isFetching={isRollupFetching}
          isError={isRollupError}
          isTruncated={rollupData?.isTruncated ?? false}
          totalKeysCount={rollupData?.totalCount ?? rollupKeyList.length}
          searchInput={searchInput}
          searchQuery={searchQuery}
          onSearchChange={setSearch}
          columnFilters={columnFilters}
          onColumnFiltersChange={onColumnFiltersChange}
          filterLabels={filterLabels}
          formatFilterValue={formatFilterValue}
          onOpenFilters={() => setFiltersOpen(true)}
          onRefresh={() => refetchRollup?.()}
          onSelectKey={handleSelectKey}
          leadingActions={viewModeToggle}
          renderFilterDrawer={renderFilterDrawer}
        />
      ) : (
        <DataTable
          data={keyList}
          columns={columns}
          getRowId={(row) => row.token}
          enableRowSelection={isRowSelectable}
          rowSelection={rowSelection}
          onRowSelectionChange={onRowSelectionChange}
          columnVisibility={columnVisibility}
          onColumnVisibilityChange={onColumnVisibilityChange}
          sortingMode="server"
          sorting={sorting}
          onSortingChange={onSortingChange}
          paginationMode="server"
          pagination={pagination}
          onPaginationChange={onPaginationChange}
          rowCount={rowCount}
          filterMode="server"
          columnFilters={columnFilters}
          onColumnFiltersChange={onColumnFiltersChange}
          enableColumnResizing
          columnResizeMode="onChange"
          isLoading={isPending || isPlaceholderData}
          isError={isError}
          loadingMessage={t("apiKeys.virtualKeysTable.loading")}
          noDataMessage={t("apiKeys.virtualKeysTable.empty")}
          fillHeight
          size="compact"
          toolbar={(table) => (
            <>
              <DataTableToolbar
                table={table}
                searchValue={searchInput}
                onSearchChange={setSearch}
                searchPlaceholder={t("apiKeys.virtualKeysTable.searchPlaceholder")}
                leadingActions={viewModeToggle}
                onRefresh={() => refetch?.()}
                isRefreshing={isFetching}
                onOpenFilters={() => setFiltersOpen(true)}
                filterLabels={filterLabels}
                formatFilterValue={formatFilterValue}
              >
                {bulkSelectionAllowed && accessToken && (
                  <VirtualKeysBulkActions
                    key={selectionScope}
                    table={table}
                    accessToken={accessToken}
                    disabled={!selectionReady}
                    canEdit={isProxyAdminRole(userRole ?? "")}
                    selectionMode={selectionMode}
                    onSelectionModeChange={setSelectionMode}
                  />
                )}
              </DataTableToolbar>
              {renderFilterDrawer(table)}
            </>
          )}
        />
      )}
    </PageContent>
  );
}
