"use client";

import Image from "next/image";
import Link from "next/link";
import { useId, useState } from "react";
import { ExternalLink } from "lucide-react";
import { useTranslation } from "react-i18next";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import lensSymbol from "../../../public/assets/logos/lens-symbol.svg";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { SimpleTooltip, Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from "@/components/ui/tooltip";
import { TabsTrigger } from "@/components/ui/tabs";
import { useControlPlane } from "@/contexts/ControlPlaneContext";
import { $api, backgroundFetchClient } from "@/lib/http/api";
import { toast } from "@/lib/toast";
import { effectiveLensEnabled, type LensPolicy } from "./lensPolicy";

function LensSymbol({ size = 20 }: { size?: 20 | 28 }) {
  return <Image src={lensSymbol} alt="" width={size} height={size} loading="eager" unoptimized />;
}

export function LensTabTrigger() {
  const { t } = useTranslation();
  const tooltipId = useId();
  return (
    <TooltipProvider>
      <Tooltip>
        <TooltipTrigger
          aria-describedby={tooltipId}
          render={<TabsTrigger value="lens" className="flex-none rounded-none px-4 py-2" />}
        >
          <LensSymbol />
          {t("lensControls.title")}
          <Badge variant="secondary" className="h-4 rounded-sm px-1 text-xs text-muted-foreground">
            {t("lensControls.new")}
          </Badge>
        </TooltipTrigger>
        <TooltipContent id={tooltipId} role="tooltip" side="bottom">
          {t("lensControls.description")}
        </TooltipContent>
      </Tooltip>
    </TooltipProvider>
  );
}

const rulesPath = "/lens/collection/rules" as const;

/** What the gateway decides once an administrator has saved a Lens collection default. */
function useGatewayCollection(kind?: "team" | "key", entityId?: string | null) {
  const { data: service } = $api.useQuery("get", "/lens/service", undefined, { staleTime: 30_000 });
  const mineQuery = {
    queryKey: ["get", "/lens/collection/me"],
    queryFn: async ({ signal }: { signal: AbortSignal }) =>
      (await backgroundFetchClient.GET("/lens/collection/me", { signal })).data,
    enabled: service?.connected === true,
    retry: false,
    staleTime: 30_000,
  };
  const mine = useQuery(mineQuery);
  const mode = mine.data?.gateway_default ?? null;
  const query = { kind, entity_id: entityId ?? undefined };
  const ruleQuery = {
    queryKey: ["get", rulesPath, { params: { query } }],
    queryFn: async ({ signal }: { signal: AbortSignal }) =>
      (await backgroundFetchClient.GET(rulesPath, { params: { query }, signal })).data,
    enabled: mode !== null && Boolean(kind && entityId),
    retry: false,
  };
  const rule = useQuery(ruleQuery);
  const decision = mode === null ? undefined : rule.data?.[0]?.effective;
  const byDefault = mode === null ? service?.configured ?? false : mode === "everyone";
  return {
    mode,
    decision,
    /** Whether Lens collects with these switches: the gateway's answer for a saved key or team, else a prediction. */
    enabled: (policy: LensPolicy, teamPolicy: LensPolicy) =>
      decision?.enabled ?? (mode !== "paused" && effectiveLensEnabled(policy, teamPolicy, byDefault)),
    /** A paused gateway collects nothing, and once a default is saved only an administrator changes a switch.
     * Until the gateway has answered, nobody does. */
    locked: mine.isLoading || mode === "paused" || mine.data?.can_change_switches === false,
  };
}

interface LensControlsProps {
  kind: "team" | "key";
  entityId?: string | null;
  policy: LensPolicy;
  teamPolicy?: LensPolicy;
  teamPolicyStatus?: "ready" | "loading" | "error";
  canEdit: boolean;
  href: string | null;
  onPolicyChange: (policy: LensPolicy) => Promise<void>;
}

function helperKey(kind: LensControlsProps["kind"], inherited: boolean) {
  if (kind === "team") return "lensControls.teamDefault";
  if (inherited) return "lensControls.keyInherited";
  return "lensControls.keyCustom";
}

type LensStatusKey = "lensControls.on" | "lensControls.off" | "lensControls.loading" | "lensControls.unknown";

function statusKey(enabled: boolean, loading: boolean, unknown: boolean): LensStatusKey {
  if (unknown) return "lensControls.unknown";
  if (loading) return "lensControls.loading";
  return enabled ? "lensControls.on" : "lensControls.off";
}

function useLensControlState({
  kind,
  entityId,
  policy,
  teamPolicy = null,
  teamPolicyStatus = "ready",
  canEdit,
  onPolicyChange,
}: LensControlsProps) {
  const { t } = useTranslation();
  const cache = useQueryClient();
  const { data: service, isPending, isError } = $api.useQuery("get", "/lens/service", undefined, { staleTime: 30_000 });
  const gateway = useGatewayCollection(kind, entityId);
  const [saving, setSaving] = useState(false);
  const enabled = gateway.enabled(policy, teamPolicy);
  const inherited = kind === "key" && policy === null;
  const hasOwnSwitch = kind === "key" && policy !== null;
  const canReset = hasOwnSwitch && canEdit && !gateway.locked;
  const inheritedUnavailable = inherited && teamPolicyStatus !== "ready";
  const connectionUnavailable = isPending || isError;
  const unavailable = saving || connectionUnavailable || inheritedUnavailable;
  const disabled = !canEdit || unavailable || gateway.locked;
  const loadingPolicy = isPending || (inherited && teamPolicyStatus === "loading");
  const unknownTeamPolicy = inherited && teamPolicyStatus === "error";
  const unknownGlobalPolicy = policy === null && teamPolicy === null && isError;
  const status = statusKey(enabled, loadingPolicy, unknownTeamPolicy || unknownGlobalPolicy);
  const updatePolicy = async (next: LensPolicy): Promise<void> => {
    if (!canEdit || saving) return;
    setSaving(true);
    try {
      await onPolicyChange(next);
      void cache.invalidateQueries({ queryKey: ["get", rulesPath] });
    } catch {
      toast.fromError(t("lensControls.saveFailed"));
    } finally {
      setSaving(false);
    }
  };

  return {
    service,
    isError,
    enabled,
    inherited,
    canReset,
    disabled,
    loadingPolicy,
    status,
    saving,
    updatePolicy,
    gateway,
  };
}

export function LensControls(props: LensControlsProps) {
  const controlPlane = useControlPlane();
  const { t } = useTranslation();
  if (controlPlane) return <p>{t("controlPlane.actionUnavailable")}</p>;
  return <DataplaneLensControls {...props} />;
}

function DataplaneLensControls(props: LensControlsProps) {
  const { kind, href, teamPolicyStatus = "ready" } = props;
  const { t } = useTranslation();
  const {
    service,
    isError,
    enabled,
    inherited,
    canReset,
    disabled,
    loadingPolicy,
    status,
    saving,
    updatePolicy,
    gateway,
  } = useLensControlState(props);
  const openLensContent = (
    <>
      {t("lensControls.open")}
      <ExternalLink className="size-4" />
    </>
  );

  return (
    <Card className="p-6">
      <div className="flex flex-wrap items-center gap-3">
        <LensSymbol size={28} />
        <h2 className="text-lg font-semibold">{t("lensControls.title")}</h2>
        <div className="ml-auto flex items-center gap-3">
          <span className="text-sm text-muted-foreground">{t(status)}</span>
          <Switch
            aria-label={t("lensControls.title")}
            aria-busy={loadingPolicy || saving}
            checked={enabled}
            onCheckedChange={(checked) => void updatePolicy(checked)}
            disabled={disabled}
          />
          {href ? (
            <Button nativeButton={false} role="link" render={<Link href={href} />} className="ml-3">
              {openLensContent}
            </Button>
          ) : (
            <Button disabled className="ml-3">
              {openLensContent}
            </Button>
          )}
        </div>
      </div>
      <div className="ml-10 mt-3 flex items-center gap-3 text-xs text-muted-foreground">
        <span>
          {gateway.decision ? t(`lensCollection.reasons.${gateway.decision.source}`) : t(helperKey(kind, inherited))}
        </span>
        {canReset && (
          <Button
            variant="link"
            size="sm"
            className="h-auto p-0 text-xs"
            onClick={() => void updatePolicy(null)}
            disabled={saving || teamPolicyStatus !== "ready"}
          >
            {gateway.mode ? t("lensCollection.inheritRule") : t("lensControls.useTeam")}
          </Button>
        )}
      </div>
      {inherited && teamPolicyStatus === "error" && (
        <p className="ml-10 mt-2 text-xs text-muted-foreground">{t("lensControls.teamUnavailable")}</p>
      )}
      {isError && <p className="ml-10 mt-2 text-xs text-muted-foreground">{t("lensControls.statusUnavailable")}</p>}
      {service && !service.configured && (
        <p className="ml-10 mt-2 text-xs text-muted-foreground">{t("lensControls.notConfigured")}</p>
      )}
    </Card>
  );
}

/** On a gateway with a saved default a new key or team follows the Lens settings unless an administrator sets its
 * switch here. Nothing is predicted, because user and organization rules also decide. */
function ManagedCreateField({
  mode,
  locked,
  policy,
  onChange,
}: {
  mode: "selected" | "everyone" | "paused";
  locked: boolean;
  policy: LensPolicy;
  onChange: (policy: LensPolicy) => void;
}) {
  const { t } = useTranslation();
  const id = useId();
  const choices = [
    { value: "on", label: t("lensControls.on") },
    { value: "off", label: t("lensControls.off") },
  ];
  if (locked)
    return (
      <p className="mb-6 text-xs text-muted-foreground">
        {mode === "paused" ? t("lensCollection.formPaused") : t("lensCollection.keyInherits")}
      </p>
    );
  return (
    <div className="mb-6 space-y-2 rounded-md border border-border p-3 text-sm">
      <div className="flex items-center justify-between gap-3">
        <Label htmlFor={id}>{t("lensCollection.override")}</Label>
        <Switch
          id={id}
          checked={policy !== null}
          onCheckedChange={(set) => onChange(set ? mode === "selected" : null)}
        />
      </div>
      {policy !== null && (
        <Select
          value={policy ? "on" : "off"}
          items={choices}
          onValueChange={(value) => {
            if (value) onChange(value === "on");
          }}
        >
          <SelectTrigger aria-label={t("lensCollection.rule")}>
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {choices.map((choice) => (
              <SelectItem key={choice.value} value={choice.value}>
                {choice.label}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      )}
    </div>
  );
}

type LensCreateFieldProps = {
  policy: LensPolicy;
  teamPolicy?: LensPolicy;
  onChange: (policy: LensPolicy) => void;
};

export function LensCreateField(props: LensCreateFieldProps) {
  const controlPlane = useControlPlane();
  return controlPlane ? null : <DataplaneLensCreateField {...props} />;
}

function DataplaneLensCreateField({ policy, teamPolicy = null, onChange }: LensCreateFieldProps) {
  const { t } = useTranslation();
  const { data: service, isPending, isError } = $api.useQuery("get", "/lens/service", undefined, { staleTime: 30_000 });
  const gateway = useGatewayCollection();
  const enabled = effectiveLensEnabled(policy, teamPolicy, service?.configured ?? false);
  const status = statusKey(enabled, isPending, isError);
  if (gateway.mode)
    return <ManagedCreateField mode={gateway.mode} locked={gateway.locked} policy={policy} onChange={onChange} />;
  return (
    <div className="mb-6 flex items-center gap-3 rounded-md border border-border p-3">
      <LensSymbol />
      <div>
        <div className="flex items-center">
          <p className="text-sm font-medium">{t("lensControls.title")}</p>
          <SimpleTooltip content={t("lensControls.info")} />
        </div>
        <p className="text-xs text-muted-foreground">{t("lensControls.tracing")}</p>
        {isError && <p className="text-xs text-muted-foreground">{t("lensControls.statusUnavailable")}</p>}
      </div>
      <span className="ml-auto text-xs text-muted-foreground">{t(status)}</span>
      <Switch
        aria-label={t("lensControls.title")}
        checked={enabled}
        onCheckedChange={onChange}
        disabled={isPending || isError || gateway.locked}
      />
    </div>
  );
}
