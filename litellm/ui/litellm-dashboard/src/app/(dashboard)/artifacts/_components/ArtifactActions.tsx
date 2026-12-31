"use client";

import { ExternalLink, Link2, MoreHorizontal, Share2, Trash2 } from "lucide-react";
import { useTranslation } from "react-i18next";

import type { Artifact } from "../api";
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

interface ArtifactActionsProps {
  artifact: Artifact;
  onShareClick: (artifact: Artifact) => void;
  onDeleteClick: (artifact: Artifact) => void;
}

export function ArtifactActions({ artifact, onShareClick, onDeleteClick }: ArtifactActionsProps) {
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
