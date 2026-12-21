"use client";

import { FileCode2 } from "lucide-react";
import React, { useMemo } from "react";
import { useTranslation } from "react-i18next";

import { Artifact } from "../api";
import { DataTable, DataTableToolbar } from "@/components/shared/DataTable";

import { getArtifactsTableColumns } from "./ArtifactsTableColumns";

interface ArtifactsTableProps {
  data: Artifact[];
  isLoading: boolean;
  isRefreshing: boolean;
  onRefresh: () => void;
  searchValue: string;
  onSearchChange: (value: string) => void;
  onShareClick: (artifact: Artifact) => void;
  onDeleteClick: (artifact: Artifact) => void;
}

export function ArtifactsEmptyState({ isSearching }: { isSearching: boolean }) {
  const { t } = useTranslation();
  return (
    <div className="flex flex-col items-center gap-1 py-6">
      <div className="mb-1 flex size-10 items-center justify-center rounded-lg bg-muted">
        <FileCode2 className="size-5 text-muted-foreground" />
      </div>
      <div className="text-sm font-medium text-foreground">
        {isSearching ? t("artifacts.table.empty.titleFiltered") : t("artifacts.table.empty.title")}
      </div>
      <div className="text-sm text-muted-foreground">
        {isSearching ? t("artifacts.table.empty.descriptionFiltered") : t("artifacts.table.empty.description")}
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
  onShareClick,
  onDeleteClick,
}: ArtifactsTableProps) {
  const { t } = useTranslation();
  const columns = useMemo(
    () => getArtifactsTableColumns({ onShareClick, onDeleteClick, t }),
    [onShareClick, onDeleteClick, t],
  );

  return (
    <DataTable
      data={data}
      columns={columns}
      getRowId={(row) => row.artifact_id}
      paginationMode="client"
      isLoading={isLoading}
      loadingMessage={t("artifacts.table.loading")}
      noDataMessage={<ArtifactsEmptyState isSearching={!!searchValue.trim()} />}
      toolbar={(table) => (
        <DataTableToolbar
          table={table}
          searchValue={searchValue}
          onSearchChange={onSearchChange}
          searchPlaceholder={t("artifacts.table.searchPlaceholder")}
          onRefresh={onRefresh}
          isRefreshing={isRefreshing}
          showViewOptions={false}
        />
      )}
    />
  );
}

export default ArtifactsTable;
