"use client";

import { useMutation } from "@tanstack/react-query";
import { Settings2 } from "lucide-react";
import { useState } from "react";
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
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Textarea } from "@/components/ui/textarea";
import { toast } from "@/lib/toast";
import { type ArtifactDomains, type ArtifactListResponse, saveArtifactDomains } from "../api";
import { isDomain } from "../domains";

type Mode = "off" | "specific" | "any";
type Draft = { mode: Mode; text: string };

function draft(domains: string[]): Draft {
  if (domains[0] === "*") return { mode: "any", text: "" };
  return { mode: domains.length ? "specific" : "off", text: domains.join("\n") };
}

function parse({ mode, text }: Draft) {
  if (mode === "off") return [];
  if (mode === "any") return ["*"];
  const domains = [
    ...new Set(
      text
        .trim()
        .toLowerCase()
        .split(/[\s,]+/),
    ),
  ];
  return domains.length <= 100 && domains.every(isDomain) ? domains : null;
}

function DomainField({
  kind,
  value,
  onChange,
  managed,
}: {
  kind: "links" | "images";
  value: Draft;
  onChange: (value: Draft) => void;
  managed: boolean;
}) {
  const { t } = useTranslation();
  const modes = [
    { value: "off", label: t("artifacts.settings.off") },
    { value: "specific", label: t("artifacts.settings.specific") },
    ...(kind === "links" ? [{ value: "any", label: t("artifacts.settings.any") }] : []),
  ];
  const invalid = value.text.trim() !== "" && !parse(value);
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
          if (mode === "off" || mode === "specific" || mode === "any") onChange({ ...value, mode });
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
            aria-label={t(`artifacts.settings.${kind}Domains`)}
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
            {invalid ? t("artifacts.settings.invalid") : t("artifacts.settings.hint")}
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
  onSaved: () => void;
}

function SettingsDialog({ policy, managed, onSaved, close }: Props & { close: () => void }) {
  const { t } = useTranslation();
  const [links, setLinks] = useState(() => draft(policy.allowed_link_domains));
  const [images, setImages] = useState(() => draft(policy.allowed_image_domains));
  const save = useMutation({
    mutationFn: saveArtifactDomains,
    onSuccess: () => {
      onSaved();
      close();
      toast.success(t("artifacts.settings.saved"));
    },
  });
  const linkDomains = parse(links);
  const imageDomains = parse(images);
  const changes: Partial<ArtifactDomains> = {};
  if (
    linkDomains &&
    !managed.includes("allowed_link_domains") &&
    linkDomains.join() !== policy.allowed_link_domains.join()
  )
    changes.allowed_link_domains = linkDomains;
  if (
    imageDomains &&
    !managed.includes("allowed_image_domains") &&
    imageDomains.join() !== policy.allowed_image_domains.join()
  )
    changes.allowed_image_domains = imageDomains;
  const hasChanges = Object.keys(changes).length > 0 && linkDomains !== null && imageDomains !== null;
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
        <DomainField
          kind="links"
          value={links}
          onChange={setLinks}
          managed={managed.includes("allowed_link_domains")}
        />
        <DomainField
          kind="images"
          value={images}
          onChange={setImages}
          managed={managed.includes("allowed_image_domains")}
        />
        {save.error && (
          <p role="alert" className="text-sm text-destructive">
            {save.error.message}
          </p>
        )}
        <DialogFooter>
          <Button variant="outline" disabled={save.isPending} onClick={close}>
            {t("artifacts.shareDialog.cancel")}
          </Button>
          <Button disabled={!hasChanges || save.isPending} onClick={() => save.mutate(changes)}>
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
          onSaved={onSaved}
          close={() => setOpen(false)}
        />
      )}
    </>
  );
}
