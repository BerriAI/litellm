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
import { Switch } from "@/components/ui/switch";
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from "@/components/ui/tooltip";
import { TabsTrigger } from "@/components/ui/tabs";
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
  const keysLocked = mine.data?.can_change_keys === false;
  const decision = mode === null ? undefined : rule.data?.[0]?.effective;
  const byDefault = mode === null ? service?.configured ?? false : mode === "everyone";
  return {
    managed: mode !== null,
    decision,
    /** Whether Lens collects with these switches: the gateway's answer for a saved key or team, else a prediction. */
    enabled: (policy: LensPolicy, teamPolicy: LensPolicy) =>
      decision?.enabled ?? (mode !== "paused" && effectiveLensEnabled(policy, teamPolicy, byDefault)),
    /** Whether the viewer is kept from changing this switch. */
    locked: (scope: "team" | "key") => mode === "paused" || (scope === "key" && keysLocked),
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
  const canReset = kind === "key" && policy !== null && canEdit;
  const inheritedUnavailable = inherited && teamPolicyStatus !== "ready";
  const connectionUnavailable = isPending || isError;
  const unavailable = saving || connectionUnavailable || inheritedUnavailable;
  const disabled = !canEdit || unavailable || gateway.locked(kind);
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
            {gateway.managed ? t("lensCollection.inheritRule") : t("lensControls.useTeam")}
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

export function LensCreateField({
  policy,
  teamPolicy = null,
  onChange,
}: {
  policy: LensPolicy;
  teamPolicy?: LensPolicy;
  onChange: (enabled: boolean) => void;
}) {
  const { t } = useTranslation();
  const { data: service, isPending, isError } = $api.useQuery("get", "/lens/service", undefined, { staleTime: 30_000 });
  const gateway = useGatewayCollection();
  const enabled = gateway.enabled(policy, teamPolicy);
  const status = statusKey(enabled, isPending, isError);
  return (
    <div className="mb-6 flex items-center gap-3 rounded-md border border-border p-3">
      <LensSymbol />
      <div>
        <p className="text-sm font-medium">{t("lensControls.title")}</p>
        <p className="text-xs text-muted-foreground">{t("lensControls.tracing")}</p>
        {isError && <p className="text-xs text-muted-foreground">{t("lensControls.statusUnavailable")}</p>}
      </div>
      <span className="ml-auto text-xs text-muted-foreground">{t(status)}</span>
      <Switch
        aria-label={t("lensControls.title")}
        checked={enabled}
        onCheckedChange={onChange}
        disabled={isPending || isError || gateway.locked("key")}
      />
    </div>
  );
}
