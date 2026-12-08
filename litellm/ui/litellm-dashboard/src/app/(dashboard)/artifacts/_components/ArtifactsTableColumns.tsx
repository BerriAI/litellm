"use client";

import { ColumnDef } from "@tanstack/react-table";
import type { TFunction } from "i18next";
import { ExternalLink, Eye, MoreHorizontal, Share2, Trash2 } from "lucide-react";
import { useTranslation } from "react-i18next";

import { ArtifactSummary } from "../api";
import { DateCell, IdCell } from "@/components/shared/table_cells";
import { Badge } from "@/components/ui/badge";
import { buttonVariants } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { cn } from "@/lib/cva.config";
import { userDetailHref } from "@/utils/entityLinks";

import { artifactPageUrl } from "../utils";

interface ArtifactRowActionsProps {
  artifact: ArtifactSummary;
  onViewClick: (artifact: ArtifactSummary) => void;
  onShareClick: (artifact: ArtifactSummary) => void;
  onDeleteClick: (artifact: ArtifactSummary) => void;
}

function ArtifactRowActions({ artifact, onViewClick, onShareClick, onDeleteClick }: ArtifactRowActionsProps) {
  const { t } = useTranslation();
  return (
    <DropdownMenu>
      <DropdownMenuTrigger
        aria-label={t("artifacts.table.actions.open", { name: artifact.title })}
        className={cn(buttonVariants({ variant: "ghost", size: "icon-sm" }), "text-muted-foreground")}
      >
        <MoreHorizontal className="size-4" />
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" className="w-44">
        <DropdownMenuItem onClick={() => onViewClick(artifact)}>
          <Eye />
          {t("artifacts.table.actions.view")}
        </DropdownMenuItem>
        <DropdownMenuItem
          onClick={() => window.open(artifactPageUrl(artifact.artifact_id), "_blank", "noopener,noreferrer")}
        >
          <ExternalLink />
          {t("artifacts.table.actions.openInNewTab")}
        </DropdownMenuItem>
        {artifact.can_edit && (
          <>
            <DropdownMenuItem onClick={() => onShareClick(artifact)}>
              <Share2 />
              {t("artifacts.table.actions.share")}
            </DropdownMenuItem>
            <DropdownMenuSeparator />
            <DropdownMenuItem variant="destructive" onClick={() => onDeleteClick(artifact)}>
              <Trash2 />
              {t("artifacts.table.actions.delete")}
            </DropdownMenuItem>
          </>
        )}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

export interface ArtifactsTableColumnsDeps {
  onViewClick: (artifact: ArtifactSummary) => void;
  onShareClick: (artifact: ArtifactSummary) => void;
  onDeleteClick: (artifact: ArtifactSummary) => void;
  onTagClick: (tag: string) => void;
  t: TFunction;
}

export const getArtifactsTableColumns = ({
  onViewClick,
  onShareClick,
  onDeleteClick,
  onTagClick,
  t,
}: ArtifactsTableColumnsDeps): ColumnDef<ArtifactSummary>[] => [
  {
    id: "title",
    accessorKey: "title",
    meta: { title: t("artifacts.table.columns.title") },
    header: t("artifacts.table.columns.title"),
    enableSorting: false,
    cell: ({ row }) => (
      <div className="flex max-w-96 flex-col">
        <button
          type="button"
          className="truncate text-left text-sm font-medium text-foreground hover:underline"
          title={row.original.title}
          onClick={() => onViewClick(row.original)}
        >
          {row.original.title}
        </button>
        {row.original.description && (
          <span className="truncate text-xs text-muted-foreground" title={row.original.description}>
            {row.original.description}
          </span>
        )}
      </div>
    ),
  },
  {
    id: "tags",
    accessorKey: "tags",
    meta: { title: t("artifacts.table.columns.tags") },
    header: t("artifacts.table.columns.tags"),
    enableSorting: false,
    cell: ({ row }) => (
      <div className="flex max-w-64 flex-wrap gap-1">
        {row.original.tags.map((tag) => (
          <Badge
            key={tag}
            variant="secondary"
            render={<button type="button" title={t("artifacts.table.filterByTag", { tag })} />}
            onClick={() => onTagClick(tag)}
          >
            {tag}
          </Badge>
        ))}
      </div>
    ),
  },
  {
    id: "visibility",
    accessorKey: "visibility",
    meta: { title: t("artifacts.table.columns.visibility") },
    header: t("artifacts.table.columns.visibility"),
    size: 120,
    enableSorting: false,
    cell: ({ row }) => (
      <Badge variant={row.original.visibility === "public" ? "destructive" : "outline"}>
        {t(`artifacts.visibility.${row.original.visibility}`)}
      </Badge>
    ),
  },
  {
    id: "owner",
    accessorKey: "owner_user_id",
    meta: { title: t("artifacts.table.columns.owner") },
    header: t("artifacts.table.columns.owner"),
    size: 180,
    enableSorting: false,
    cell: ({ row }) =>
      row.original.is_owner ? (
        <span className="text-sm text-foreground">{t("artifacts.table.you")}</span>
      ) : (
        <IdCell value={row.original.owner_user_id} href={userDetailHref(row.original.owner_user_id)} />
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
        <ArtifactRowActions
          artifact={row.original}
          onViewClick={onViewClick}
          onShareClick={onShareClick}
          onDeleteClick={onDeleteClick}
        />
      </div>
    ),
  },
];
