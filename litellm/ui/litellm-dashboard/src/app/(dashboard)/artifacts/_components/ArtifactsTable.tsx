"use client";

import { FileCode2 } from "lucide-react";
import React, { useMemo } from "react";
import { useTranslation } from "react-i18next";

import { ArtifactSummary, ArtifactVisibility } from "../api";
import { DataTable, DataTableToolbar } from "@/components/shared/DataTable";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";

import { ARTIFACT_VISIBILITIES } from "../utils";
import { getArtifactsTableColumns } from "./ArtifactsTableColumns";

const ANY_VISIBILITY = "any";

interface ArtifactsTableProps {
  data: ArtifactSummary[];
  isLoading: boolean;
  isRefreshing: boolean;
  onRefresh: () => void;
  searchValue: string;
  onSearchChange: (value: string) => void;
  tagValue: string;
  onTagChange: (value: string) => void;
  visibility: ArtifactVisibility | null;
  onVisibilityChange: (value: ArtifactVisibility | null) => void;
  hasActiveFilter: boolean;
  onViewClick: (artifact: ArtifactSummary) => void;
  onShareClick: (artifact: ArtifactSummary) => void;
  onDeleteClick: (artifact: ArtifactSummary) => void;
}

function ArtifactsEmptyState({ hasActiveFilter }: { hasActiveFilter: boolean }) {
  const { t } = useTranslation();
  return (
    <div className="flex flex-col items-center gap-1 py-6">
      <div className="mb-1 flex size-10 items-center justify-center rounded-lg bg-muted">
        <FileCode2 className="size-5 text-muted-foreground" />
      </div>
      <div className="text-sm font-medium text-foreground">
        {hasActiveFilter ? t("artifacts.table.empty.titleFiltered") : t("artifacts.table.empty.title")}
      </div>
      <div className="text-sm text-muted-foreground">
        {hasActiveFilter ? t("artifacts.table.empty.descriptionFiltered") : t("artifacts.table.empty.description")}
      </div>
    </div>
  );
}

export function ArtifactsTable({
  data,
  isLoading,
  isRefreshing,
  onRefresh,
  searchValue,
  onSearchChange,
  tagValue,
  onTagChange,
  visibility,
  onVisibilityChange,
  hasActiveFilter,
  onViewClick,
  onShareClick,
  onDeleteClick,
}: ArtifactsTableProps) {
  const { t } = useTranslation();
  const columns = useMemo(() => {
    const handlers = { onViewClick, onShareClick, onDeleteClick, onTagClick: onTagChange, t };
    return getArtifactsTableColumns(handlers);
  }, [onViewClick, onShareClick, onDeleteClick, onTagChange, t]);
  const visibilityItems = useMemo(
    () => [
      { value: ANY_VISIBILITY, label: t("artifacts.table.filters.anyVisibility") },
      ...ARTIFACT_VISIBILITIES.map((value) => ({ value, label: t(`artifacts.visibility.${value}`) })),
    ],
    [t],
  );

  return (
    <DataTable
      data={data}
      columns={columns}
      getRowId={(row) => row.artifact_id}
      paginationMode="client"
      isLoading={isLoading}
      loadingMessage={t("artifacts.table.loading")}
      noDataMessage={<ArtifactsEmptyState hasActiveFilter={hasActiveFilter} />}
      toolbar={(table) => (
        <DataTableToolbar
          table={table}
          searchValue={searchValue}
          onSearchChange={onSearchChange}
          searchPlaceholder={t("artifacts.table.searchPlaceholder")}
          onRefresh={onRefresh}
          isRefreshing={isRefreshing}
          showViewOptions={false}
        >
          <Input
            aria-label={t("artifacts.table.filters.tag")}
            placeholder={t("artifacts.table.filters.tag")}
            value={tagValue}
            onChange={(event) => onTagChange(event.target.value)}
            className="h-8 w-40"
          />
          <Select
            items={visibilityItems}
            value={visibility ?? ANY_VISIBILITY}
            onValueChange={(next) => onVisibilityChange(next === ANY_VISIBILITY ? null : (next as ArtifactVisibility))}
          >
            <SelectTrigger aria-label={t("artifacts.table.filters.visibility")} size="sm" className="w-40">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {visibilityItems.map((item) => (
                <SelectItem key={item.value} value={item.value}>
                  {item.label}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </DataTableToolbar>
      )}
    />
  );
}

export default ArtifactsTable;
