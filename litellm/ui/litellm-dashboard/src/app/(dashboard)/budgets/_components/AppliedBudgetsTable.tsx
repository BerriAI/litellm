"use client";

import type { ColumnDef } from "@tanstack/react-table";
import type { ParseKeys, TFunction } from "i18next";
import { Inbox, ShieldAlert } from "lucide-react";
import React, { useMemo } from "react";
import { useTranslation } from "react-i18next";

import {
  ENTITY_TYPE_FILTER_ID,
  useAppliedBudgetCounts,
  useAppliedBudgetList,
  type AppliedBudget,
  type AppliedBudgetEntityType,
} from "@/app/(dashboard)/hooks/budgets/useAppliedBudgets";
import { getBudgetDurationLabel } from "@/components/common_components/budget_duration_dropdown";
import { DataTable, DataTableToolbar } from "@/components/shared/DataTable";
import { DateCell, IdCell, SpendBudgetCell } from "@/components/shared/table_cells";
import { Badge } from "@/components/ui/badge";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { ApiError } from "@/lib/http/client";

const PAGE_SIZE_OPTIONS = [25, 50, 100];
const ALL = "all";

const TYPE_LABELS: Record<AppliedBudgetEntityType, { one: ParseKeys; many: ParseKeys }> = {
  key: { one: "budgets.applied.types.key", many: "budgets.applied.typesPlural.key" },
  user: { one: "budgets.applied.types.user", many: "budgets.applied.typesPlural.user" },
  customer: { one: "budgets.applied.types.customer", many: "budgets.applied.typesPlural.customer" },
  organization: { one: "budgets.applied.types.organization", many: "budgets.applied.typesPlural.organization" },
  team: { one: "budgets.applied.types.team", many: "budgets.applied.typesPlural.team" },
  team_member: { one: "budgets.applied.types.teamMember", many: "budgets.applied.typesPlural.teamMember" },
  project: { one: "budgets.applied.types.project", many: "budgets.applied.typesPlural.project" },
  tag: { one: "budgets.applied.types.tag", many: "budgets.applied.typesPlural.tag" },
};
const ENTITY_TYPES = Object.keys(TYPE_LABELS) as AppliedBudgetEntityType[];

const CUSTOM_LABELS: Partial<Record<AppliedBudgetEntityType, ParseKeys>> = {
  key: "budgets.applied.custom.key",
  user: "budgets.applied.custom.user",
  team: "budgets.applied.custom.team",
};

function Muted({ children }: { children: React.ReactNode }) {
  return <span className="text-muted-foreground">{children}</span>;
}

function AppliedToCell({ row }: { row: AppliedBudget }) {
  const { t } = useTranslation();
  const isMember = row.entity_type === "team_member";
  const id = isMember ? row.entity_name : row.entity_id;
  const name = isMember ? null : row.entity_name;
  return (
    <div className="flex flex-col gap-0.5">
      {name && <span className="text-sm font-medium text-foreground">{name}</span>}
      <IdCell value={id} variant="plain" copyable />
      {isMember && row.parent_id && (
        <span className="text-xs text-muted-foreground">{t("budgets.applied.inTeam", { team: row.parent_id })}</span>
      )}
    </div>
  );
}

function ResetsCell({ row }: { row: AppliedBudget }) {
  const { t } = useTranslation();
  if (row.budget_reset_at) return <DateCell value={row.budget_reset_at} />;
  if (row.budget_duration) {
    return <span className="whitespace-nowrap">{getBudgetDurationLabel(row.budget_duration)}</span>;
  }
  return <Muted>{t("budgets.table.cells.notSet")}</Muted>;
}

const getColumns = (t: TFunction): ColumnDef<AppliedBudget>[] => [
  {
    id: "entity",
    header: t("budgets.applied.columns.appliedTo"),
    enableSorting: false,
    cell: ({ row }) => <AppliedToCell row={row.original} />,
  },
  {
    id: ENTITY_TYPE_FILTER_ID,
    header: t("budgets.applied.columns.type"),
    enableSorting: false,
    cell: ({ row }) => <Badge variant="secondary">{t(TYPE_LABELS[row.original.entity_type].one)}</Badge>,
  },
  {
    id: "budget_id",
    header: t("budgets.applied.columns.template"),
    enableSorting: false,
    cell: ({ row }) => {
      const custom = CUSTOM_LABELS[row.original.entity_type];
      return row.original.budget_id ? (
        <IdCell value={row.original.budget_id} copyable truncate={false} />
      ) : (
        <Muted>{custom ? t(custom) : t("budgets.table.cells.notSet")}</Muted>
      );
    },
  },
  {
    id: "spend",
    header: t("budgets.applied.columns.spend"),
    enableSorting: false,
    cell: ({ row }) => (
      <SpendBudgetCell spend={row.original.spend} maxBudget={row.original.max_budget} budgetDecimals={2} />
    ),
  },
  {
    id: "tpm_limit",
    header: t("budgets.table.columns.tpm"),
    enableSorting: false,
    cell: ({ row }) => row.original.tpm_limit ?? <Muted>{t("budgets.table.cells.notApplicable")}</Muted>,
  },
  {
    id: "rpm_limit",
    header: t("budgets.table.columns.rpm"),
    enableSorting: false,
    cell: ({ row }) => row.original.rpm_limit ?? <Muted>{t("budgets.table.cells.notApplicable")}</Muted>,
  },
  {
    id: "budget_duration",
    header: t("budgets.applied.columns.resets"),
    enableSorting: false,
    cell: ({ row }) => <ResetsCell row={row.original} />,
  },
];

function Message({ icon, title, description }: { icon: React.ReactNode; title: string; description: string }) {
  return (
    <div className="flex flex-col items-center gap-1 py-6">
      <div className="mb-1 flex size-10 items-center justify-center rounded-lg bg-muted">{icon}</div>
      <div className="text-sm font-medium text-foreground">{title}</div>
      <div className="text-sm text-muted-foreground">{description}</div>
    </div>
  );
}

const AppliedBudgetsTable: React.FC = () => {
  const { t } = useTranslation();
  const list = useAppliedBudgetList();
  const counts = useAppliedBudgetCounts();
  const columns = useMemo(() => getColumns(t), [t]);

  const selectedType = list.columnFilters.find((filter) => filter.id === ENTITY_TYPE_FILTER_ID)?.value ?? ALL;
  const total = counts.data ? Object.values(counts.data).reduce((sum, count) => sum + (count ?? 0), 0) : null;
  const refresh = () => {
    list.refetch();
    void counts.refetch();
  };

  const forbidden = list.error instanceof ApiError && list.error.status === 403;
  const hasQuery = list.searchValue.trim() !== "" || selectedType !== ALL;
  const iconClass = "size-5 text-muted-foreground";
  const emptyMessage =
    list.error === null ? (
      <Message
        icon={<Inbox className={iconClass} />}
        title={hasQuery ? t("budgets.applied.empty.noMatchTitle") : t("budgets.applied.empty.title")}
        description={hasQuery ? t("budgets.applied.empty.noMatchDescription") : t("budgets.applied.empty.description")}
      />
    ) : (
      <Message
        icon={<ShieldAlert className={iconClass} />}
        title={forbidden ? t("budgets.table.errorState.forbiddenTitle") : t("budgets.applied.errorTitle")}
        description={forbidden ? t("budgets.table.errorState.forbiddenDescription") : list.error.message}
      />
    );

  return (
    <DataTable
      data={list.rows}
      columns={columns}
      getRowId={(row) => `${row.entity_type}:${row.entity_id}`}
      fillHeight
      paginationMode="server"
      pagination={list.pagination}
      onPaginationChange={list.onPaginationChange}
      rowCount={list.rowCount}
      pageSizeOptions={PAGE_SIZE_OPTIONS}
      isLoading={list.isLoading}
      loadingMessage={t("budgets.applied.loading")}
      noDataMessage={emptyMessage}
      size="compact"
      toolbar={(table) => (
        <>
          <ToggleGroup
            variant="outline"
            size="sm"
            className="w-full flex-wrap"
            aria-label={t("budgets.applied.typeFilterLabel")}
            value={[selectedType as string]}
            onValueChange={([next]) =>
              list.onColumnFiltersChange(next && next !== ALL ? [{ id: ENTITY_TYPE_FILTER_ID, value: next }] : [])
            }
          >
            <ToggleGroupItem value={ALL}>
              {t("budgets.applied.all")}
              {total !== null && <Muted>{total}</Muted>}
            </ToggleGroupItem>
            {ENTITY_TYPES.map((type) => (
              <ToggleGroupItem key={type} value={type}>
                {t(TYPE_LABELS[type].many)}
                {counts.data && <Muted>{counts.data[type] ?? 0}</Muted>}
              </ToggleGroupItem>
            ))}
          </ToggleGroup>
          <DataTableToolbar
            table={table}
            searchValue={list.searchValue}
            onSearchChange={list.onSearchChange}
            searchPlaceholder={t("budgets.applied.searchPlaceholder")}
            onRefresh={refresh}
            isRefreshing={list.isFetching}
          />
        </>
      )}
    />
  );
};

export default AppliedBudgetsTable;
