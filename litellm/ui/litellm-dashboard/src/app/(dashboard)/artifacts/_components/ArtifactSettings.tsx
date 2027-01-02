"use client";

import { noop, useMutation } from "@tanstack/react-query";
import { Settings2 } from "lucide-react";
import { useState } from "react";
import { Controller, useWatch } from "react-hook-form";
import { useTranslation } from "react-i18next";

import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Textarea } from "@/components/ui/textarea";
import { useZodForm } from "@/lib/forms/useZodForm";
import { toast } from "@/lib/toast";
import { type ArtifactDomains, type ArtifactListResponse, saveArtifactSettings } from "../api";
import { domainFields, parseDomains, toArtifactSettingsForm, toChangedDomains } from "./artifact-settings/mapper";
import {
  type ArtifactCapacity,
  artifactCapacitySchema,
  artifactCapacityValue,
  artifactSettingsSchema,
  type DomainDraft,
  type DomainKind,
} from "./artifact-settings/schema";

function DomainField({
  kind,
  value,
  onChange,
  managed,
}: {
  kind: DomainKind;
  value: DomainDraft;
  onChange: (value: DomainDraft) => void;
  managed: boolean;
}) {
  const { t } = useTranslation();
  const [specificText, setSpecificText] = useState("");
  const modes = [
    { value: "off", label: t("artifacts.settings.off") },
    {
      value: "specific",
      label: kind === "data" ? t("artifacts.settings.specificOrigins") : t("artifacts.settings.specific"),
    },
    ...(kind === "links" ? [{ value: "any", label: t("artifacts.settings.any") }] : []),
  ];
  const invalid = value.text.trim() !== "" && !parseDomains(kind, value);
  const hint = kind === "data" ? t("artifacts.settings.dataHint") : t("artifacts.settings.hint");
  const error = kind === "data" ? t("artifacts.settings.dataInvalid") : t("artifacts.settings.invalid");
  const id = `artifact-${kind}`;
  return (
    <section className="flex flex-col gap-2">
      <div className="flex items-center justify-between gap-2">
        <Label htmlFor={id}>{t(`artifacts.settings.${kind}`)}</Label>
        {managed && <span className="text-xs text-muted-foreground">{t("artifacts.settings.managed")}</span>}
      </div>
      <Select
        items={modes}
        disabled={managed}
        value={value.mode}
        onValueChange={(mode) => {
          if (mode === value.mode) return;
          if (mode === "off" || mode === "specific" || mode === "any") {
            if (value.mode === "specific") setSpecificText(value.text);
            onChange({ mode, text: mode === "specific" ? specificText : "" });
          }
        }}
      >
        <SelectTrigger id={id} className="w-full">
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          {modes.map(({ value, label }) => (
            <SelectItem key={value} value={value}>
              {label}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
      {value.mode === "specific" && (
        <>
          <Textarea
            aria-label={kind === "data" ? t("artifacts.settings.dataOrigins") : t(`artifacts.settings.${kind}Domains`)}
            aria-describedby={`${id}-hint`}
            aria-invalid={invalid}
            value={value.text}
            disabled={managed}
            spellCheck={false}
            rows={3}
            className="font-mono text-sm"
            onChange={(event) => onChange({ ...value, text: event.target.value })}
          />
          <p id={`${id}-hint`} className={invalid ? "text-xs text-destructive" : "text-xs text-muted-foreground"}>
            {invalid ? error : hint}
          </p>
        </>
      )}
      <p className="text-sm text-muted-foreground">{t(`artifacts.settings.${kind}Help`)}</p>
    </section>
  );
}

interface Props {
  policy: ArtifactDomains;
  managed: string[];
  capacity?: ArtifactCapacity;
  onSaved: () => void;
}

function SettingsDialog({ policy, managed, capacity, onSaved, close }: Props & { close: () => void }) {
  const { t } = useTranslation();
  const form = useZodForm(artifactSettingsSchema, {
    values: toArtifactSettingsForm(policy),
    resetOptions: { keepDirtyValues: true },
  });
  const [links, images, data] = useWatch({ control: form.control, name: ["links", "images", "data"] });
  const [editedCapacity, setEditedCapacity] = useState<string>();
  const capacityDraft = editedCapacity ?? capacity?.max_artifacts_per_user ?? "";
  const parsedCapacity = artifactCapacityValue.safeParse(Number(capacityDraft));
  const editableCapacity = capacity?.managed_by_config === false;
  const invalidCapacity = editableCapacity && !parsedCapacity.success;
  const changedCapacity =
    editableCapacity && parsedCapacity.success && parsedCapacity.data !== capacity.max_artifacts_per_user
      ? parsedCapacity.data
      : undefined;
  const save = useMutation({
    mutationFn: saveArtifactSettings,
    onSuccess: () => {
      onSaved();
      close();
      toast.success(t("artifacts.settings.saved"));
    },
  });
  const changedDomains = toChangedDomains({ links, images, data }, policy, managed);
  const hasChanges = changedCapacity !== undefined || Object.keys(changedDomains ?? {}).length > 0;
  const canSave = !invalidCapacity && changedDomains !== null && hasChanges;
  const submit = form.handleSubmit(async (values) => {
    const changes = toChangedDomains(values, policy, managed);
    if (canSave && changes) await save.mutateAsync({ changes, capacity: changedCapacity }).catch(noop);
  });
  return (
    <Dialog
      open
      onOpenChange={(open) => {
        if (!open && !save.isPending) close();
      }}
    >
      <DialogContent className="max-h-[90dvh] overflow-y-auto">
        <DialogHeader>
          <DialogTitle>{t("artifacts.settings.title")}</DialogTitle>
          <DialogDescription>{t("artifacts.settings.description")}</DialogDescription>
        </DialogHeader>
        {capacity && (
          <section className="grid gap-2">
            <div className="flex items-center gap-2">
              <Label htmlFor="artifact-capacity">{t("artifacts.settings.capacity")}</Label>
              {capacity.managed_by_config && (
                <span className="text-xs text-muted-foreground">{t("artifacts.settings.managed")}</span>
              )}
            </div>
            <Input
              id="artifact-capacity"
              type="number"
              min={1}
              step={1}
              value={capacityDraft}
              onChange={({ currentTarget }) =>
                setEditedCapacity(
                  currentTarget.valueAsNumber === capacity.max_artifacts_per_user ? undefined : currentTarget.value,
                )
              }
              disabled={capacity.managed_by_config}
              aria-invalid={invalidCapacity}
              aria-describedby="artifact-capacity-help"
            />
            <p
              id="artifact-capacity-help"
              className={invalidCapacity ? "text-sm text-destructive" : "text-sm text-muted-foreground"}
            >
              {t(invalidCapacity ? "artifacts.settings.capacityInvalid" : "artifacts.settings.capacityHelp")}
            </p>
          </section>
        )}
        {domainFields.map(({ kind, name }) => (
          <Controller
            key={kind}
            control={form.control}
            name={kind}
            render={({ field }) => (
              <DomainField kind={kind} value={field.value} onChange={field.onChange} managed={managed.includes(name)} />
            )}
          />
        ))}
        {save.error && (
          <p role="alert" className="text-sm text-destructive">
            {save.error.message}
          </p>
        )}
        <DialogFooter>
          <Button variant="outline" disabled={save.isPending} onClick={close}>
            {t("artifacts.shareDialog.cancel")}
          </Button>
          <Button disabled={!canSave || form.formState.isSubmitting || save.isPending} onClick={() => void submit()}>
            {t("artifacts.settings.save")}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

export function ArtifactSettings({
  isAdmin,
  page,
  onSaved,
}: {
  isAdmin: boolean;
  page: ArtifactListResponse | undefined;
  onSaved: () => void;
}) {
  const { t } = useTranslation();
  const [open, setOpen] = useState(false);
  if (!isAdmin || !page?.viewer_policy) return null;
  const capacity = "artifact_capacity" in page ? artifactCapacitySchema.safeParse(page.artifact_capacity) : undefined;
  return (
    <>
      <Button variant="outline" size="sm" onClick={() => setOpen(true)}>
        <Settings2 aria-hidden="true" />
        {t("artifacts.settings.title")}
      </Button>
      {open && (
        <SettingsDialog
          policy={page.viewer_policy}
          managed={page.managed_viewer_fields}
          capacity={capacity?.data}
          onSaved={onSaved}
          close={() => setOpen(false)}
        />
      )}
    </>
  );
}
