"use client";

import type {
  ColumnDef,
  ColumnFiltersState,
  ExpandedState,
  OnChangeFn,
  SortingState,
  Table,
} from "@tanstack/react-table";
import type { TFunction } from "i18next";
import { ChevronDown, ChevronRight } from "lucide-react";
import React, { useCallback, useMemo, useState } from "react";
import { useTranslation } from "react-i18next";

import { DataTable, DataTableSortHeader, DataTableToolbar } from "@/components/shared/DataTable";
import { Meter, MeterIndicator, MeterTrack } from "@/components/shared/Meter";
import { StatusBadge } from "@/components/shared/table_cells";
import { Badge } from "@/components/ui/badge";
import { getSpendString } from "@/utils/dataUtils";

import type { KeyResponse } from "../key_team_helpers/key_list";
import { rollupKeysByOwner, type OwnerKeyGroup, type OwnerRollupSort } from "./ownerRollup";

interface VirtualKeysOwnerRollupProps {
  keys: readonly KeyResponse[];
  isLoading: boolean;
  isFetching: boolean;
  isError: boolean;
  isTruncated: boolean;
  totalKeysCount: number;
  searchInput: string;
  searchQuery: string;
  onSearchChange: (value: string) => void;
  columnFilters: ColumnFiltersState;
  onColumnFiltersChange: OnChangeFn<ColumnFiltersState>;
  filterLabels: Record<string, string>;
  formatFilterValue: (columnId: string, value: unknown) => string;
  onOpenFilters: () => void;
  onRefresh: () => void;
  onSelectKey: (key: KeyResponse) => void;
  leadingActions: React.ReactNode;
  renderFilterDrawer: (table: Table<OwnerKeyGroup>) => React.ReactNode;
}

const formatRollupSpend = (value: number | null | undefined): string => {
  if (typeof value !== "number" || !Number.isFinite(value) || value === 0) {
    return "$0.00";
  }
  const decimals = Math.abs(value) < 0.01 ? 4 : 2;
  return getSpendString(value, decimals);
};

const getNonActiveKeyBadge = (key: KeyResponse, t: TFunction) => {
  if (key.deleted_at) {
    return { tone: "neutral" as const, label: t("apiKeys.keyTableColumns.status.deleted") };
  }
  if (key.blocked === true) {
    return { tone: "error" as const, label: t("apiKeys.keyTableColumns.status.blocked") };
  }
  const expiresAt = key.expires ? Date.parse(key.expires) : Number.NaN;
  if (!Number.isNaN(expiresAt) && expiresAt < Date.now()) {
    return { tone: "warning" as const, label: t("apiKeys.keyTableColumns.status.expired") };
  }
  return null;
};

export function VirtualKeysOwnerRollup({
  keys,
  isLoading,
  isFetching,
  isError,
  isTruncated,
  totalKeysCount,
  searchInput,
  searchQuery,
  onSearchChange,
  columnFilters,
  onColumnFiltersChange,
  filterLabels,
  formatFilterValue,
  onOpenFilters,
  onRefresh,
  onSelectKey,
  leadingActions,
  renderFilterDrawer,
}: VirtualKeysOwnerRollupProps) {
  const { t } = useTranslation();
  const [sorting, setSorting] = useState<SortingState>([{ id: "spend", desc: true }]);
  const [collapsedIds, setCollapsedIds] = useState<ReadonlySet<string>>(() => new Set());

  const activeSort: OwnerRollupSort = useMemo(() => {
    const first = sorting[0];
    if (first?.id === "owner") {
      return { field: "owner", desc: first.desc };
    }
    return { field: "spend", desc: first ? first.desc : true };
  }, [sorting]);

  const ownerLabels = useMemo(
    () => ({
      unassigned: t("apiKeys.virtualKeysTable.ownerRollup.unassigned"),
      defaultProxyAdmin: t("apiKeys.virtualKeysTable.ownerRollup.defaultProxyAdmin"),
    }),
    [t],
  );

  const groups = useMemo(
    () =>
      rollupKeysByOwner(keys, {
        searchQuery,
        sort: activeSort,
        labels: ownerLabels,
      }),
    [keys, searchQuery, activeSort, ownerLabels],
  );

  const expanded: ExpandedState = useMemo(
    () => Object.fromEntries(groups.filter((group) => !collapsedIds.has(group.id)).map((group) => [group.id, true])),
    [groups, collapsedIds],
  );

  const toggleGroup = useCallback((groupId: string) => {
    setCollapsedIds((previous) => {
      const next = new Set(previous);
      if (next.has(groupId)) {
        next.delete(groupId);
      } else {
        next.add(groupId);
      }
      return next;
    });
  }, []);

  const columns = useMemo<ColumnDef<OwnerKeyGroup>[]>(
    () => [
      {
        id: "owner",
        accessorKey: "displayName",
        meta: { title: t("apiKeys.virtualKeysTable.ownerRollup.columns.owner") },
        header: ({ column }) => (
          <DataTableSortHeader
            column={column}
            title={t("apiKeys.virtualKeysTable.ownerRollup.columns.owner")}
            variant="header-cycle"
          />
        ),
        enableSorting: true,
        cell: ({ row }) => {
          const group = row.original;
          const isExpanded = row.getIsExpanded();
          return (
            <div className="flex items-center gap-2.5 py-0.5">
              <button
                type="button"
                aria-expanded={isExpanded}
                aria-label={t("apiKeys.virtualKeysTable.ownerRollup.toggleOwner", { owner: group.displayName })}
                onClick={(event) => {
                  event.stopPropagation();
                  toggleGroup(group.id);
                }}
                className="inline-flex size-5 shrink-0 items-center justify-center rounded text-muted-foreground hover:bg-muted hover:text-foreground"
              >
                {isExpanded ? <ChevronDown className="size-4" /> : <ChevronRight className="size-4" />}
              </button>
              <div className="flex min-w-0 flex-wrap items-center gap-2">
                <span className="truncate text-sm font-semibold text-foreground">{group.displayName}</span>
                {group.secondaryLabel && (
                  <span className="truncate text-xs text-muted-foreground">{group.secondaryLabel}</span>
                )}
                <Badge variant="secondary" className="font-normal text-muted-foreground">
                  {t("apiKeys.virtualKeysTable.ownerRollup.keyCount", { count: group.keyCount })}
                </Badge>
              </div>
            </div>
          );
        },
      },
      {
        id: "spend_share",
        meta: { title: t("apiKeys.virtualKeysTable.ownerRollup.columns.share") },
        header: () => <span className="sr-only">{t("apiKeys.virtualKeysTable.ownerRollup.columns.share")}</span>,
        enableSorting: false,
        cell: ({ row }) => {
          const group = row.original;
          const rawPct = Math.round(group.spendShare * 100);
          const barValue = group.totalSpend > 0 ? Math.max(rawPct, 2) : 0;
          return (
            <div className="flex items-center">
              <Meter
                value={barValue}
                max={100}
                aria-label={t("apiKeys.virtualKeysTable.ownerRollup.shareAriaLabel", {
                  owner: group.displayName,
                  percent: rawPct,
                })}
                className="max-w-[220px]"
              >
                <MeterTrack>
                  <MeterIndicator />
                </MeterTrack>
              </Meter>
            </div>
          );
        },
      },
      {
        id: "spend",
        accessorKey: "totalSpend",
        meta: { title: t("apiKeys.virtualKeysTable.ownerRollup.columns.spend"), numeric: true },
        header: ({ column }) => (
          <div className="flex justify-end">
            <DataTableSortHeader
              column={column}
              title={t("apiKeys.virtualKeysTable.ownerRollup.columns.spend")}
              variant="header-cycle"
            />
          </div>
        ),
        enableSorting: true,
        cell: ({ row }) => (
          <span className="block w-full text-right text-sm font-semibold tabular-nums text-foreground">
            {formatRollupSpend(row.original.totalSpend)}
          </span>
        ),
      },
    ],
    [t, toggleGroup],
  );

  return (
    <DataTable
      data={groups}
      columns={columns}
      getRowId={(group) => group.id}
      sortingMode="server"
      sorting={sorting}
      onSortingChange={setSorting}
      paginationMode="client"
      pageSizeOptions={[25, 50, 100]}
      filterMode="server"
      columnFilters={columnFilters}
      onColumnFiltersChange={onColumnFiltersChange}
      expanded={expanded}
      getRowCanExpand={() => true}
      onRowClick={(group) => toggleGroup(group.id)}
      renderSubComponent={({ row }) => (
        <div className="bg-background pb-1.5" data-testid={`owner-keys-${row.original.id}`}>
          {row.original.keys.map((key) => {
            const label = key.key_alias || key.key_name || key.token;
            const badge = getNonActiveKeyBadge(key, t);
            return (
              <button
                key={key.token}
                type="button"
                onClick={() => onSelectKey(key)}
                className="flex w-full items-center justify-between gap-4 px-4 py-1.5 pl-11 text-left text-sm transition-colors hover:bg-muted/40 focus-visible:bg-muted/40 focus-visible:outline-none"
              >
                <span className="flex min-w-0 items-center gap-2">
                  <span className="truncate text-foreground">{label}</span>
                  {key.key_alias && key.key_name && (
                    <span className="hidden truncate font-mono text-xs text-muted-foreground sm:inline">
                      {key.key_name}
                    </span>
                  )}
                  {badge && <StatusBadge tone={badge.tone} label={badge.label} />}
                </span>
                <span className="shrink-0 tabular-nums text-muted-foreground">{formatRollupSpend(key.spend)}</span>
              </button>
            );
          })}
        </div>
      )}
      isLoading={isLoading}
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
            onSearchChange={onSearchChange}
            searchPlaceholder={t("apiKeys.virtualKeysTable.ownerRollup.searchPlaceholder")}
            leadingActions={leadingActions}
            showViewOptions={false}
            onRefresh={onRefresh}
            isRefreshing={isFetching}
            onOpenFilters={onOpenFilters}
            filterLabels={filterLabels}
            formatFilterValue={formatFilterValue}
          />
          {isTruncated && (
            <p className="mt-2 text-xs text-muted-foreground" role="status">
              {t("apiKeys.virtualKeysTable.ownerRollup.truncatedNotice", {
                loaded: keys.length,
                total: totalKeysCount,
              })}
            </p>
          )}
          {renderFilterDrawer(table)}
        </>
      )}
    />
  );
}
