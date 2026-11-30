"use client";

import {
  DataTable,
  DataTableSortHeader,
  DataTableToolbar,
} from "@/components/shared/DataTable";
import { Badge } from "@/components/ui/badge";
import { cn } from "@/lib/cva.config";
import { getSpendString } from "@/utils/dataUtils";
import { userDetailHref } from "@/utils/entityLinks";
import type { ColumnDef, ColumnFiltersState, OnChangeFn, Row, SortingState, Table } from "@tanstack/react-table";
import { ChevronDown, ChevronRight } from "lucide-react";
import Link from "next/link";
import React, { useCallback, useMemo, useState } from "react";
import { useTranslation } from "react-i18next";

import type { KeyResponse } from "../key_team_helpers/key_list";
import { groupKeysByOwner, type OwnerKeyGroup } from "./ownerRollup";

export type VirtualKeysViewMode = "key" | "owner";

const VIEW_MODE_OPTIONS: readonly VirtualKeysViewMode[] = ["key", "owner"];

interface VirtualKeysViewToggleProps {
  value: VirtualKeysViewMode;
  onChange: (value: VirtualKeysViewMode) => void;
}

export function VirtualKeysViewToggle({ value, onChange }: VirtualKeysViewToggleProps) {
  const { t } = useTranslation();

  return (
    <div
      role="group"
      aria-label={t("apiKeys.virtualKeysTable.viewToggle.label")}
      data-testid="virtual-keys-view-toggle"
      className="inline-flex h-8 items-center rounded-md border border-border/60 bg-muted/70 p-0.5 text-xs"
    >
      {VIEW_MODE_OPTIONS.map((mode) => {
        const active = value === mode;
        return (
          <button
            key={mode}
            type="button"
            aria-pressed={active}
            data-testid={`virtual-keys-view-${mode}`}
            onClick={() => {
              if (!active) onChange(mode);
            }}
            className={cn(
              "inline-flex h-full items-center rounded-sm px-2.5 transition-colors",
              active
                ? "bg-background font-medium text-foreground shadow-xs"
                : "text-muted-foreground hover:text-foreground",
            )}
          >
            {mode === "key"
              ? t("apiKeys.virtualKeysTable.viewToggle.byKey")
              : t("apiKeys.virtualKeysTable.viewToggle.byOwner")}
          </button>
        );
      })}
    </div>
  );
}

const formatRollupUsd = (value: number): string => {
  if (!Number.isFinite(value) || value <= 0) return "$0.00";
  return value >= 0.01 ? getSpendString(value, 2) : getSpendString(value, 4);
};

interface VirtualKeysOwnerRollupTableProps {
  keys: readonly KeyResponse[];
  totalKeyCount: number;
  isTruncated: boolean;
  isLoading: boolean;
  isFetching: boolean;
  isError: boolean;
  searchValue: string;
  onSearchChange: (value: string) => void;
  columnFilters: ColumnFiltersState;
  onColumnFiltersChange: OnChangeFn<ColumnFiltersState>;
  filterLabels: Record<string, string>;
  formatFilterValue: (columnId: string, value: unknown) => string;
  onOpenFilters: () => void;
  onRefresh: () => void;
  onSelectKey: (key: KeyResponse) => void;
  viewToggle: React.ReactNode;
  renderFilterDrawer: (table: Table<OwnerKeyGroup>) => React.ReactNode;
}

export function VirtualKeysOwnerRollupTable({
  keys,
  totalKeyCount,
  isTruncated,
  isLoading,
  isFetching,
  isError,
  searchValue,
  onSearchChange,
  columnFilters,
  onColumnFiltersChange,
  filterLabels,
  formatFilterValue,
  onOpenFilters,
  onRefresh,
  onSelectKey,
  viewToggle,
  renderFilterDrawer,
}: VirtualKeysOwnerRollupTableProps) {
  const { t } = useTranslation();
  const [sorting, setSorting] = useState<SortingState>([{ id: "totalSpend", desc: true }]);
  const [collapsedIds, setCollapsedIds] = useState<ReadonlySet<string>>(() => new Set());

  const unassignedLabel = t("apiKeys.virtualKeysTable.ownerRollup.unassigned");
  const groups = useMemo(() => groupKeysByOwner(keys, unassignedLabel), [keys, unassignedLabel]);

  const toggleGroup = useCallback((groupId: string) => {
    setCollapsedIds((prev) => {
      const next = new Set(prev);
      if (next.has(groupId)) {
        next.delete(groupId);
      } else {
        next.add(groupId);
      }
      return next;
    });
  }, []);

  const expanded = useMemo<Record<string, boolean>>(
    () => Object.fromEntries(groups.filter((group) => !collapsedIds.has(group.id)).map((group) => [group.id, true])),
    [groups, collapsedIds],
  );

  const columns = useMemo<ColumnDef<OwnerKeyGroup>[]>(
    () => [
      {
        id: "label",
        accessorKey: "label",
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
          const Icon = isExpanded ? ChevronDown : ChevronRight;
          const toggleLabel = isExpanded
            ? t("apiKeys.virtualKeysTable.ownerRollup.collapseOwner", { owner: group.label })
            : t("apiKeys.virtualKeysTable.ownerRollup.expandOwner", { owner: group.label });

          const ownerHref = group.ownerType === "user" && group.ownerId ? userDetailHref(group.ownerId) : undefined;

          return (
            <div className="flex items-center gap-2.5 min-w-0">
              <button
                type="button"
                aria-label={toggleLabel}
                aria-expanded={isExpanded}
                onClick={() => toggleGroup(group.id)}
                className="inline-flex size-5 shrink-0 items-center justify-center rounded-sm text-muted-foreground hover:bg-muted hover:text-foreground"
              >
                <Icon className="size-3.5" />
              </button>
              {ownerHref ? (
                <Link
                  href={ownerHref}
                  className="truncate font-semibold text-foreground hover:underline"
                >
                  {group.label}
                </Link>
              ) : (
                <span
                  className={cn(
                    "truncate font-semibold",
                    group.ownerType === "unassigned" ? "text-muted-foreground" : "text-foreground",
                  )}
                >
                  {group.label}
                </span>
              )}
              <Badge variant="secondary" className="shrink-0 font-normal text-xs">
                {t("apiKeys.virtualKeysTable.ownerRollup.keyCount", { count: group.keyCount })}
              </Badge>
            </div>
          );
        },
      },
      {
        id: "spendShare",
        accessorKey: "spendShare",
        meta: { title: t("apiKeys.virtualKeysTable.ownerRollup.columns.share") },
        header: () => null,
        enableSorting: false,
        cell: ({ row }) => {
          const group = row.original;
          const percent = Math.round(group.spendShare * 100);
          const barWidth = group.totalSpend > 0 ? Math.max(group.spendShare * 100, 2) : 0;

          return (
            <div className="flex items-center">
              <div
                role="meter"
                aria-label={t("apiKeys.virtualKeysTable.ownerRollup.shareAriaLabel", {
                  owner: group.label,
                  percent,
                })}
                aria-valuenow={percent}
                aria-valuemin={0}
                aria-valuemax={100}
                className="h-1.5 w-full max-w-56 overflow-hidden rounded-full bg-muted"
              >
                <div
                  className="h-full rounded-full bg-blue-600 transition-[width] duration-200"
                  style={{ width: `${barWidth}%` }}
                />
              </div>
            </div>
          );
        },
      },
      {
        id: "totalSpend",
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
          <span className="block w-full whitespace-nowrap text-right font-semibold tabular-nums text-foreground">
            {formatRollupUsd(row.original.totalSpend)}
          </span>
        ),
      },
    ],
    [t, toggleGroup],
  );

  const renderSubComponent = useCallback(
    ({ row }: { row: Row<OwnerKeyGroup> }) => {
      const group = row.original;
      return (
        <div className="bg-muted/20 pb-1.5" data-testid={`owner-group-keys-${group.id}`}>
          {group.keys.map((key) => {
            const label = key.key_alias || key.key_name || key.token;
            return (
              <button
                key={key.token}
                type="button"
                onClick={() => onSelectKey(key)}
                className="flex w-full items-center justify-between gap-4 py-1.5 pr-4 pl-12 text-left text-xs transition-colors hover:bg-muted/60"
              >
                <span className="flex min-w-0 items-center gap-2">
                  <span className="truncate font-medium text-foreground">{label}</span>
                  {key.key_alias && key.key_name && (
                    <span className="shrink-0 font-mono text-[11px] text-muted-foreground">{key.key_name}</span>
                  )}
                </span>
                <span className="shrink-0 tabular-nums text-muted-foreground">{formatRollupUsd(key.spend)}</span>
              </button>
            );
          })}
        </div>
      );
    },
    [onSelectKey],
  );

  return (
    <div className="flex min-h-0 flex-1 flex-col gap-2">
      {isTruncated && (
        <div
          role="status"
          className="rounded-md border border-border bg-muted/40 px-3 py-1.5 text-xs text-muted-foreground"
        >
          {t("apiKeys.virtualKeysTable.ownerRollup.truncatedNotice", {
            shown: keys.length,
            total: totalKeyCount,
          })}
        </div>
      )}
      <DataTable
        data={groups}
        columns={columns}
        getRowId={(row) => row.id}
        sortingMode="client"
        sorting={sorting}
        onSortingChange={setSorting}
        paginationMode="client"
        pageSizeOptions={[50, 100]}
        filterMode="server"
        columnFilters={columnFilters}
        onColumnFiltersChange={onColumnFiltersChange}
        getRowCanExpand={() => true}
        expanded={expanded}
        renderSubComponent={renderSubComponent}
        onRowClick={(group) => toggleGroup(group.id)}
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
              searchValue={searchValue}
              onSearchChange={onSearchChange}
              searchPlaceholder={t("apiKeys.virtualKeysTable.searchPlaceholder")}
              leadingActions={viewToggle}
              onRefresh={onRefresh}
              isRefreshing={isFetching}
              onOpenFilters={onOpenFilters}
              filterLabels={filterLabels}
              formatFilterValue={formatFilterValue}
              showViewOptions={false}
            />
            {renderFilterDrawer(table)}
          </>
        )}
      />
    </div>
  );
}
