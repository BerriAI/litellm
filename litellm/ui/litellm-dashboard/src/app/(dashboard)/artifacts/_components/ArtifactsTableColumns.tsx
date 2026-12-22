"use client";

import { ColumnDef } from "@tanstack/react-table";
import type { TFunction } from "i18next";
import type { Artifact } from "../api";
import { DateCell, UserPopoverCell } from "@/components/shared/table_cells";
import { Badge } from "@/components/ui/badge";

import { artifactViewerHref, sharedLabel } from "../utils";
import { ArtifactActions } from "./ArtifactActions";

export interface ArtifactsTableColumnsDeps {
  onShareClick: (artifact: Artifact) => void;
  onDeleteClick: (artifact: Artifact) => void;
  t: TFunction;
}

export const getArtifactsTableColumns = ({
  onShareClick,
  onDeleteClick,
  t,
}: ArtifactsTableColumnsDeps): ColumnDef<Artifact>[] => [
  {
    id: "title",
    accessorKey: "title",
    meta: { title: t("artifacts.table.columns.title") },
    header: t("artifacts.table.columns.title"),
    enableSorting: false,
    cell: ({ row }) => (
      <div>
        <a
          className="block max-w-96 truncate text-sm font-medium text-foreground hover:underline"
          title={row.original.title}
          href={artifactViewerHref(row.original.artifact_id)}
          target="_blank"
          rel="noopener noreferrer"
        >
          {row.original.title}
        </a>
        {row.original.shared_via && (
          <span className="text-xs text-muted-foreground">{sharedLabel(row.original.shared_via, t)}</span>
        )}
      </div>
    ),
  },
  {
    id: "visibility",
    accessorKey: "visibility",
    meta: { title: t("artifacts.table.columns.visibility") },
    header: t("artifacts.table.columns.visibility"),
    size: 180,
    enableSorting: false,
    cell: ({ row }) => (
      <Badge variant={row.original.visibility === "public" ? "destructive" : "outline"}>
        {t(`artifacts.visibility.${row.original.visibility}`)}
      </Badge>
    ),
  },
  {
    id: "owner",
    accessorFn: (row) => row.owner_user_email ?? row.owner_user_id,
    meta: { title: t("artifacts.table.columns.owner") },
    header: t("artifacts.table.columns.owner"),
    size: 220,
    enableSorting: false,
    cell: ({ row }) => (
      <UserPopoverCell
        userAlias={null}
        userEmail={row.original.owner_user_email ?? null}
        userId={row.original.owner_user_id}
        width={220}
      />
    ),
  },
  {
    id: "updated_at",
    accessorKey: "updated_at",
    meta: { title: t("artifacts.table.columns.updated") },
    header: t("artifacts.table.columns.updated"),
    size: 170,
    enableSorting: false,
    cell: ({ row }) => <DateCell value={row.original.updated_at ?? undefined} />,
  },
  {
    id: "actions",
    meta: { className: "text-right", headerClassName: "text-right" },
    header: () => <span className="sr-only">{t("artifacts.table.columns.actions")}</span>,
    size: 64,
    enableSorting: false,
    enableHiding: false,
    cell: ({ row }) => (
      <div className="flex justify-end">
        <ArtifactActions artifact={row.original} onShareClick={onShareClick} onDeleteClick={onDeleteClick} />
      </div>
    ),
  },
];
