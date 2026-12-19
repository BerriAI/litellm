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
import { dataOrigin, isDomain } from "../domains";

const fields = [
  { kind: "links", name: "allowed_link_domains" },
  { kind: "images", name: "allowed_image_domains" },
  { kind: "data", name: "allowed_data_origins" },
] as const;
type Kind = (typeof fields)[number]["kind"];

type Mode = "off" | "specific" | "any";
type Draft = { mode: Mode; text: string };

function draft(domains: string[]): Draft {
  if (domains[0] === "*") return { mode: "any", text: "" };
  return { mode: domains.length ? "specific" : "off", text: domains.join("\n") };
}

function parse(kind: Kind, { mode, text }: Draft): string[] | null {
  if (mode === "off") return [];
  if (mode === "any") return kind === "links" ? ["*"] : null;
  const entries = text
    .trim()
    .toLowerCase()
    .split(/[\s,]+/);
  const values = entries.map((entry) => {
    if (kind === "data") return dataOrigin(entry);
    return isDomain(entry) ? entry : undefined;
  });
  if (!values.every((value) => value !== undefined)) return null;
  const unique = [...new Set(values)];
  return unique.length <= 100 ? unique : null;
}

function DomainField({
  kind,
  value,
  onChange,
  managed,
}: {
  kind: Kind;
  value: Draft;
  onChange: (value: Draft) => void;
  managed: boolean;
}) {
  const { t } = useTranslation();
  const modes = [
    { value: "off", label: t("artifacts.settings.off") },
    {
      value: "specific",
      label: kind === "data" ? t("artifacts.settings.specificOrigins") : t("artifacts.settings.specific"),
    },
    ...(kind === "links" ? [{ value: "any", label: t("artifacts.settings.any") }] : []),
  ];
  const invalid = value.text.trim() !== "" && !parse(kind, value);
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
  onSaved: () => void;
}

function changedFields(drafts: Record<Kind, Draft>, policy: ArtifactDomains, managed: string[]) {
  const changes: Partial<ArtifactDomains> = {};
  for (const { kind, name } of fields) {
    if (managed.includes(name)) continue;
    const entries = parse(kind, drafts[kind]);
    if (!entries) return null;
    if (entries.join() !== (policy[name] ?? []).join()) changes[name] = entries;
  }
  return Object.keys(changes).length ? changes : null;
}

function SettingsDialog({ policy, managed, onSaved, close }: Props & { close: () => void }) {
  const { t } = useTranslation();
  const [drafts, setDrafts] = useState(() => ({
    links: draft(policy.allowed_link_domains),
    images: draft(policy.allowed_image_domains),
    data: draft(policy.allowed_data_origins ?? []),
  }));
  const save = useMutation({
    mutationFn: saveArtifactDomains,
    onSuccess: () => {
      onSaved();
      close();
      toast.success(t("artifacts.settings.saved"));
    },
  });
  const changes = changedFields(drafts, policy, managed);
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
        {fields.map(({ kind, name }) => (
          <DomainField
            key={kind}
            kind={kind}
            value={drafts[kind]}
            onChange={(value) => setDrafts((current) => ({ ...current, [kind]: value }))}
            managed={managed.includes(name)}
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
          <Button disabled={!changes || save.isPending} onClick={() => changes && save.mutate(changes)}>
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
