"use client";

import { noop, useQuery } from "@tanstack/react-query";
import React, { useMemo, useState } from "react";
import { Controller, useWatch } from "react-hook-form";
import { useTranslation } from "react-i18next";

import { Artifact, ArtifactRecipient, ArtifactVisibility, searchInvitableUsers } from "../api";
import { PaginatedMultiSelect } from "@/components/shared/PaginatedMultiSelect";
import type { SearchSelectOption } from "@/components/shared/SearchSelect";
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

import { useZodForm } from "@/lib/forms/useZodForm";

import { allowsNewInvites, selectableVisibilities } from "../utils";
import { toArtifactShareForm, toRecipientIds } from "./artifact-share/mapper";
import { artifactShareSchema } from "./artifact-share/schema";

interface ArtifactShareDialogProps {
  scope: string;
  artifact: Artifact | null;
  allowPublicLinks: boolean;
  allowSharingWithEveryone: boolean;
  isSaving: boolean;
  onClose: () => void;
  onSave: (visibility: ArtifactVisibility, shareWith: string[]) => Promise<unknown>;
}

const INVITABLE_USERS_KEY = "artifactInvitableUsers" as const;

const toOption = (user: ArtifactRecipient): SearchSelectOption => ({
  value: user.user_id,
  label: user.user_email || user.user_id,
  sublabel: user.user_email ? user.user_id : undefined,
});

export function ArtifactShareDialog({
  scope,
  artifact,
  allowPublicLinks,
  allowSharingWithEveryone,
  isSaving,
  onClose,
  onSave,
}: ArtifactShareDialogProps) {
  const { t } = useTranslation();
  const form = useZodForm(artifactShareSchema, { defaultValues: toArtifactShareForm(artifact) });
  const [visibility, recipients] = useWatch({ control: form.control, name: ["visibility", "recipients"] });
  const [search, setSearch] = useState("");
  const invitesOpen = allowsNewInvites(artifact?.max_audience);
  const userSearch = {
    queryKey: [INVITABLE_USERS_KEY, scope, search],
    queryFn: () => searchInvitableUsers(search),
    enabled: !!artifact && invitesOpen,
    retry: false,
  };
  const users = useQuery(userSearch);

  const visibilityItems = useMemo(() => {
    const allowed = {
      publicLinks: allowPublicLinks,
      everyone: allowSharingWithEveryone,
      team: !!artifact?.team_id,
      org: !!artifact?.organization_id,
      maxAudience: artifact?.max_audience,
    };
    return selectableVisibilities(allowed, artifact?.visibility ?? "private").map((value) => ({
      value,
      label: t(`artifacts.visibility.${value}`),
    }));
  }, [allowPublicLinks, allowSharingWithEveryone, artifact, t]);
  const known = useMemo(() => {
    const offered = invitesOpen ? users.data ?? [] : artifact?.shared_with ?? [];
    return new Map([...offered, ...recipients].map((user) => [user.user_id, user]));
  }, [users.data, recipients, invitesOpen, artifact]);
  const options = useMemo(() => Array.from(known.values(), toOption), [known]);
  const searchError = users.isError ? users.error.message : undefined;
  const submit = form.handleSubmit((values) =>
    onSave(values.visibility, toRecipientIds(values.recipients)).catch(noop),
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
            <Controller
              control={form.control}
              name="visibility"
              render={({ field }) => (
                <Select items={visibilityItems} value={field.value} onValueChange={field.onChange}>
                  <SelectTrigger ref={field.ref} id="artifact-visibility" className="w-full">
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
              )}
            />
            <p className="text-xs text-muted-foreground">{t(`artifacts.visibilityHelp.${visibility}`)}</p>
          </div>
          <div className="flex flex-col gap-2">
            <Label htmlFor="artifact-share-with">{t("artifacts.shareDialog.invite")}</Label>
            <Controller
              control={form.control}
              name="recipients"
              render={({ field }) => (
                <PaginatedMultiSelect
                  inputId="artifact-share-with"
                  options={options}
                  value={toRecipientIds(field.value)}
                  onValueChange={(userIds) =>
                    field.onChange(userIds.map((userId) => known.get(userId) ?? { user_id: userId, user_email: null }))
                  }
                  onSearchChange={setSearch}
                  onLoadMore={() => {}}
                  isLoading={users.isLoading}
                  placeholder={t("artifacts.shareDialog.invitePlaceholder")}
                  emptyText={t("artifacts.shareDialog.inviteEmpty")}
                  errorText={searchError}
                  loadingText={t("artifacts.shareDialog.inviteLoading")}
                  clearAllLabel={t("artifacts.shareDialog.inviteClear")}
                  disabled={isSaving}
                />
              )}
            />
            {searchError && (
              <p role="alert" className="text-sm text-destructive">
                {searchError}
              </p>
            )}
            <p className="text-xs text-muted-foreground">
              {t(invitesOpen ? "artifacts.shareDialog.inviteHelp" : "artifacts.shareDialog.inviteOff")}
            </p>
          </div>
        </div>
        <DialogFooter>
          <Button variant="outline" onClick={onClose} disabled={isSaving}>
            {t("artifacts.shareDialog.cancel")}
          </Button>
          <Button onClick={() => void submit()} disabled={form.formState.isSubmitting || isSaving}>
            {t("artifacts.shareDialog.save")}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

export default ArtifactShareDialog;
