"use client";

import { useId } from "react";
import { useTranslation } from "react-i18next";
import { TabsTrigger } from "@/components/ui/tabs";
import { Switch } from "@/components/ui/switch";
import { Label } from "@/components/ui/label";
import { Select, SelectTrigger, SelectValue, SelectContent, SelectItem } from "@/components/ui/select";
import { $api, fetchClient } from "@/lib/http/api";
import { useLensService } from "./LensProductLink";

export function LensTabTrigger() {
  const { t } = useTranslation();
  return <TabsTrigger value="lens">{t("lensControls.title")}</TabsTrigger>;
}

export function useLensScopeMode(admin: boolean) {
  const service = useLensService(admin);
  const status = $api.useQuery("get", "/lens/collection", undefined, {
    enabled: admin && service.data?.connected === true,
  });
  return admin && service.data?.connected ? status.data?.mode : undefined;
}

export async function saveCollectionRule(kind: "key" | "team", id: string, enabled: boolean): Promise<void> {
  await fetchClient.PUT("/lens/collection/rules/{kind}/{entity_id}", {
    params: { path: { kind, entity_id: id } },
    body: { enabled },
  });
}

export function LensCreateField({
  mode,
  policy,
  onChange,
}: {
  mode: ReturnType<typeof useLensScopeMode>;
  policy: boolean | null;
  onChange: (value: boolean | null) => void;
}) {
  const { t } = useTranslation();
  const id = useId();
  if (!mode) return null;
  if (mode !== "selected")
    return (
      <p className="py-2 text-xs text-muted-foreground">
        {mode === "paused" ? t("lensCollection.formPaused") : t("lensCollection.keyInherits")}
      </p>
    );
  return (
    <div className="space-y-2 py-3 text-sm">
      <div className="flex items-center justify-between gap-3">
        <Label htmlFor={id}>{t("lensCollection.override")}</Label>
        <Switch id={id} checked={policy !== null} onCheckedChange={(v) => onChange(v ? true : null)} />
      </div>
      {policy !== null && (
        <Select
          value={policy ? "on" : "off"}
          items={[
            { value: "on", label: t("lensControls.on") },
            { value: "off", label: t("lensControls.off") },
          ]}
          onValueChange={(v) => {
            if (v) onChange(v === "on");
          }}
        >
          <SelectTrigger aria-label={t("lensCollection.rule")}>
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value="on">{t("lensControls.on")}</SelectItem>
            <SelectItem value="off">{t("lensControls.off")}</SelectItem>
          </SelectContent>
        </Select>
      )}
    </div>
  );
}
