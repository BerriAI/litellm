"use client";

import { Copy, ExternalLink, Share2 } from "lucide-react";
import React from "react";
import { useTranslation } from "react-i18next";

import { ArtifactSummary } from "../api";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle } from "@/components/ui/sheet";
import { copyToClipboard } from "@/utils/dataUtils";

import { artifactPageUrl } from "../utils";

interface ArtifactViewerSheetProps {
  artifact: ArtifactSummary | null;
  onClose: () => void;
  onShareClick: (artifact: ArtifactSummary) => void;
}

export function ArtifactViewerSheet({ artifact, onClose, onShareClick }: ArtifactViewerSheetProps) {
  const { t } = useTranslation();
  const url = artifact ? artifactPageUrl(artifact.artifact_id) : "";
  return (
    <Sheet
      open={!!artifact}
      onOpenChange={(open) => {
        if (!open) onClose();
      }}
    >
      <SheetContent className="flex flex-col gap-0 data-[side=right]:w-full data-[side=right]:max-w-full data-[side=right]:sm:w-[80vw] data-[side=right]:sm:max-w-full">
        <SheetHeader className="border-b">
          <SheetTitle>{artifact?.title ?? t("artifacts.viewer.title")}</SheetTitle>
          {artifact?.description && <SheetDescription>{artifact.description}</SheetDescription>}
          {artifact && (
            <div className="flex flex-wrap items-center gap-2 pt-1">
              <Badge variant={artifact.visibility === "public" ? "destructive" : "outline"}>
                {t(`artifacts.visibility.${artifact.visibility}`)}
              </Badge>
              {artifact.tags.map((tag) => (
                <Badge key={tag} variant="secondary">
                  {tag}
                </Badge>
              ))}
              <div className="ml-auto flex items-center gap-2">
                <Button
                  variant="outline"
                  size="sm"
                  onClick={() => copyToClipboard(url, t("artifacts.viewer.linkCopied"))}
                >
                  <Copy />
                  {t("artifacts.viewer.copyLink")}
                </Button>
                <Button
                  variant="outline"
                  size="sm"
                  nativeButton={false}
                  render={<a href={url} target="_blank" rel="noopener noreferrer" />}
                >
                  <ExternalLink />
                  {t("artifacts.viewer.openInNewTab")}
                </Button>
                {artifact.can_edit && (
                  <Button size="sm" onClick={() => onShareClick(artifact)}>
                    <Share2 />
                    {t("artifacts.viewer.share")}
                  </Button>
                )}
              </div>
            </div>
          )}
        </SheetHeader>
        {artifact && (
          // This frames the gateway's own wrapper page, which carries no script and frames the artifact itself in a
          // sandbox. Sandboxing this outer frame too would make the wrapper cross-site to the gateway, and its
          // request for the artifact would arrive without the session cookie.
          <iframe
            key={`${artifact.artifact_id}-${artifact.updated_at ?? ""}`}
            title={artifact.title}
            src={url}
            referrerPolicy="no-referrer"
            className="min-h-0 w-full flex-1 border-0 bg-white"
          />
        )}
      </SheetContent>
    </Sheet>
  );
}

export default ArtifactViewerSheet;
