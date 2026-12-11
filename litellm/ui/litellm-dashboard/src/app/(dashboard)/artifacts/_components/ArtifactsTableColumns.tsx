"use client";

import { ColumnDef } from "@tanstack/react-table";
import type { TFunction } from "i18next";
import { ExternalLink, Link2, MoreHorizontal, Share2, Trash2 } from "lucide-react";
import { useTranslation } from "react-i18next";

import { Artifact } from "../api";
import { DateCell, UserPopoverCell } from "@/components/shared/table_cells";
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
import { toast } from "@/lib/toast";

import { artifactViewerHref } from "../utils";

function sharedLabel(share: NonNullable<Artifact["shared_via"]>, t: TFunction): string {
  switch (share.kind) {
    case "direct":
      return t("artifacts.browse.sharedDirect");
    case "team":
      return t("artifacts.browse.via", { team: share.team_alias ?? share.team_id });
  }
}

interface ArtifactRowActionsProps {
  artifact: Artifact;
  onShareClick: (artifact: Artifact) => void;
  onDeleteClick: (artifact: Artifact) => void;
}

function ArtifactRowActions({ artifact, onShareClick, onDeleteClick }: ArtifactRowActionsProps) {
  const { t } = useTranslation();
  const href = artifactViewerHref(artifact.artifact_id);
  return (
    <DropdownMenu>
      <DropdownMenuTrigger
        aria-label={t("artifacts.table.actions.open", { name: artifact.title })}
        className={cn(buttonVariants({ variant: "ghost", size: "icon-sm" }), "text-muted-foreground")}
      >
        <MoreHorizontal className="size-4" />
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" className="w-44">
        <DropdownMenuItem onClick={() => window.open(href, "_blank", "noopener,noreferrer")}>
          <ExternalLink />
          {t("artifacts.table.actions.view")}
        </DropdownMenuItem>
        <DropdownMenuItem
          onClick={() => {
            void navigator.clipboard.writeText(new URL(href, window.location.origin).toString());
            toast.success(t("artifacts.view.toasts.linkCopied"));
          }}
        >
          <Link2 />
          {t("artifacts.table.actions.copyLink")}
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
        <ArtifactRowActions artifact={row.original} onShareClick={onShareClick} onDeleteClick={onDeleteClick} />
      </div>
    ),
  },
];
