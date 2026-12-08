"use client";

import React, { useMemo, useState } from "react";
import { useTranslation } from "react-i18next";

import { ArtifactSummary, ArtifactVisibility } from "../api";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Textarea } from "@/components/ui/textarea";

import { parseShareList, selectableVisibilities } from "../utils";

interface ArtifactShareDialogProps {
  artifact: ArtifactSummary | null;
  allowPublicLinks: boolean;
  isSaving: boolean;
  onClose: () => void;
  onSave: (visibility: ArtifactVisibility, shareWith: string[]) => void;
}

export function ArtifactShareDialog({
  artifact,
  allowPublicLinks,
  isSaving,
  onClose,
  onSave,
}: ArtifactShareDialogProps) {
  const { t } = useTranslation();
  const [visibility, setVisibility] = useState<ArtifactVisibility>(artifact?.visibility ?? "private");
  const [shareText, setShareText] = useState(artifact?.shared_with.join("\n") ?? "");

  const visibilityItems = useMemo(
    () =>
      selectableVisibilities(allowPublicLinks, !!artifact?.team_id, artifact?.visibility ?? "private").map((value) => ({
        value,
        label: t(`artifacts.visibility.${value}`),
      })),
    [allowPublicLinks, artifact, t],
  );

  return (
    <Dialog
      open={!!artifact}
      onOpenChange={(open) => {
        if (!open && !isSaving) onClose();
      }}
    >
      <DialogContent>
        <DialogHeader>
          <DialogTitle>{t("artifacts.shareDialog.title", { name: artifact?.title ?? "" })}</DialogTitle>
          <DialogDescription>{t("artifacts.shareDialog.description")}</DialogDescription>
        </DialogHeader>
        <div className="flex flex-col gap-4">
          <div className="flex flex-col gap-2">
            <Label htmlFor="artifact-visibility">{t("artifacts.shareDialog.visibility")}</Label>
            <Select
              items={visibilityItems}
              value={visibility}
              onValueChange={(next) => setVisibility(next as ArtifactVisibility)}
            >
              <SelectTrigger id="artifact-visibility" className="w-full">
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
            <p className="text-xs text-muted-foreground">{t(`artifacts.visibilityHelp.${visibility}`)}</p>
          </div>
          <div className="flex flex-col gap-2">
            <Label htmlFor="artifact-share-with">{t("artifacts.shareDialog.invite")}</Label>
            <Textarea
              id="artifact-share-with"
              rows={4}
              placeholder={t("artifacts.shareDialog.invitePlaceholder")}
              value={shareText}
              onChange={(event) => setShareText(event.target.value)}
            />
            <p className="text-xs text-muted-foreground">{t("artifacts.shareDialog.inviteHelp")}</p>
          </div>
        </div>
        <DialogFooter>
          <Button variant="outline" onClick={onClose} disabled={isSaving}>
            {t("artifacts.shareDialog.cancel")}
          </Button>
          <Button onClick={() => onSave(visibility, parseShareList(shareText))} disabled={isSaving}>
            {t("artifacts.shareDialog.save")}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

export default ArtifactShareDialog;
