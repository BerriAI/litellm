"use client";

import React, { useCallback, useEffect, useMemo, useState } from "react";
import { useSearchParams } from "next/navigation";
import { useTranslation } from "react-i18next";

import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import useCan from "@/app/(dashboard)/hooks/useCan";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { toast } from "@/lib/toast";
import { teamListCall } from "@/components/networking";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";

import {
  deleteAgentPolicy,
  fetchEffectiveAgentPolicy,
  listAgentPolicies,
  upsertAgentPolicy,
  type AgentPolicyScopeType,
  type EffectiveAgentPolicyResponse,
  type StoredAgentPolicy,
} from "./agentPolicyApi";
import { toggleLockedPath } from "./agentPolicyHelpers";
import { hasCustomNativeKeys, patchRuleValue, projectRuleSummaries, type ScopeTeamOption } from "./agentPolicyRules";
import FleetStatusPanel from "./FleetStatusPanel";
import ImportEmptyState from "./ImportEmptyState";
import NativeConfigTab from "./NativeConfigTab";
import type { RuleEditorSavePayload } from "./PolicyRuleEditor";
import PolicyRuleList from "./PolicyRuleList";

export interface AgentPoliciesViewProps {
  embedded?: boolean;
}

export default function AgentPoliciesView({ embedded: _embedded = true }: AgentPoliciesViewProps) {
  const { t } = useTranslation();
  const { accessToken, userRole } = useAuthorized();
  const canView = useCan("viewAgentPolicies");
  const canEdit = canView && userRole !== "proxy_admin_viewer";
  const searchParams = useSearchParams();
  const initialTeamId = searchParams?.get("team_id") || searchParams?.get("scope_id") || null;

  const [subTab, setSubTab] = useState<"policies" | "native" | "rollout">("policies");
  const [fleetReloadNonce, setFleetReloadNonce] = useState<number>(0);
  const [policies, setPolicies] = useState<StoredAgentPolicy[]>([]);
  const [teams, setTeams] = useState<ScopeTeamOption[]>([]);
  const [loading, setLoading] = useState<boolean>(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [saving, setSaving] = useState<boolean>(false);
  const [dismissedEmptyState, setDismissedEmptyState] = useState<boolean>(false);
  const [legacyEffective, setLegacyEffective] = useState<EffectiveAgentPolicyResponse | null>(null);

  const [viewAsTeamId, setViewAsTeamId] = useState<string | null>(initialTeamId);
  const [effectiveForTeam, setEffectiveForTeam] = useState<EffectiveAgentPolicyResponse | null>(null);
  const [loadingEffective, setLoadingEffective] = useState<boolean>(false);

  const refreshPolicies = useCallback(async () => {
    if (!accessToken) return;
    setLoading(true);
    setLoadError(null);
    try {
      const [listRes, effectiveRes] = await Promise.all([
        listAgentPolicies(accessToken),
        fetchEffectiveAgentPolicy(accessToken, { harness: "claude_code" }).catch(() => null),
      ]);
      setPolicies(listRes);
      setLegacyEffective(effectiveRes);
    } catch {
      const message = t("agentPolicies.loadErrorFallback");
      setLoadError(message);
      toast.error(message);
    } finally {
      setLoading(false);
    }
  }, [accessToken, t]);

  useEffect(() => {
    if (!accessToken) return;
    let cancelled = false;
    Promise.all([
      listAgentPolicies(accessToken),
      fetchEffectiveAgentPolicy(accessToken, { harness: "claude_code" }).catch(() => null),
    ])
      .then(([listRes, effectiveRes]) => {
        if (cancelled) return;
        setPolicies(listRes);
        setLegacyEffective(effectiveRes);
        setLoadError(null);
      })
      .catch(() => {
        if (!cancelled) {
          const message = t("agentPolicies.loadErrorFallback");
          setLoadError(message);
          toast.error(message);
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [accessToken, t]);

  useEffect(() => {
    if (!accessToken) return;
    let cancelled = false;
    teamListCall(accessToken, null)
      .then((res) => {
        if (cancelled) return;
        const rows = Array.isArray(res) ? res : [];
        setTeams(
          rows
            .filter((item): item is ScopeTeamOption => Boolean(item && typeof item.team_id === "string"))
            .map((item) => ({
              team_id: item.team_id,
              team_alias: item.team_alias ?? null,
              organization_id: item.organization_id ?? null,
            })),
        );
      })
      .catch(() => {
        if (!cancelled) setTeams([]);
      });
    return () => {
      cancelled = true;
    };
  }, [accessToken]);

  useEffect(() => {
    if (!accessToken || !viewAsTeamId) return;
    let cancelled = false;
    const orgId = teams.find((item) => item.team_id === viewAsTeamId)?.organization_id ?? undefined;
    fetchEffectiveAgentPolicy(accessToken, {
      team_id: viewAsTeamId,
      org_id: orgId,
      harness: "claude_code",
    })
      .then((res) => {
        if (!cancelled) setEffectiveForTeam(res);
      })
      .catch(() => {
        if (!cancelled) setEffectiveForTeam(null);
      })
      .finally(() => {
        if (!cancelled) setLoadingEffective(false);
      });
    return () => {
      cancelled = true;
    };
  }, [accessToken, viewAsTeamId, teams, policies]);

  const handleViewAsTeamChange = (nextTeamId: string | null) => {
    setViewAsTeamId(nextTeamId);
    if (!nextTeamId) {
      setEffectiveForTeam(null);
      setLoadingEffective(false);
    } else {
      setLoadingEffective(true);
    }
  };

  const summaries = useMemo(() => projectRuleSummaries(policies, teams), [policies, teams]);
  const hasCustomJson = useMemo(() => policies.some((p) => hasCustomNativeKeys(p.config)), [policies]);
  const hasLegacyGlobal = Boolean(
    legacyEffective?.layers_applied.some((layer) => layer === "global:config" || layer === "legacy_global"),
  );

  const handleSaveRule = async (payload: RuleEditorSavePayload) => {
    if (!accessToken) return;
    setSaving(true);
    try {
      const { rule, globalValue, globalLocked, exceptions, removedExceptions } = payload;

      const existingSummary = summaries.find((s) => s.rule.id === rule.id);
      const globalValueChanged = JSON.stringify(existingSummary?.globalValue) !== JSON.stringify(globalValue);
      const globalLockedChanged = Boolean(existingSummary?.globalLocked) !== globalLocked;

      if (globalValueChanged || globalLockedChanged) {
        const existingGlobal = policies.find((p) => p.scope_type === "global");
        const nextGlobalConfig = patchRuleValue(existingGlobal?.config ?? {}, rule.id, globalValue);
        const existingGlobalLocks = existingGlobal?.locked_keys ?? [];
        const nextGlobalLocks = toggleLockedPath(existingGlobalLocks, rule.lockPath, globalLocked);
        const globalReq = {
          scope_type: "global" as const,
          scope_id: "",
          config: nextGlobalConfig,
          locked_keys: nextGlobalLocks,
        };
        await upsertAgentPolicy(accessToken, globalReq);
      }

      for (const exc of exceptions) {
        const existing = policies.find((p) => p.scope_type === exc.scopeType && p.scope_id === exc.scopeId);
        const nextConfig = patchRuleValue(existing?.config ?? {}, rule.id, exc.value);
        const excReq = {
          scope_type: exc.scopeType,
          scope_id: exc.scopeId,
          config: nextConfig,
          locked_keys: existing?.locked_keys ?? [],
        };
        await upsertAgentPolicy(accessToken, excReq);
      }

      for (const removed of removedExceptions) {
        const existing = policies.find((p) => p.scope_type === removed.scopeType && p.scope_id === removed.scopeId);
        if (!existing) continue;
        const nextConfig = patchRuleValue(existing.config, rule.id, undefined);
        const removedReq = {
          scope_type: removed.scopeType,
          scope_id: removed.scopeId,
          config: nextConfig,
          locked_keys: existing.locked_keys,
        };
        await upsertAgentPolicy(accessToken, removedReq);
      }

      toast.success(t("agentPolicies.savedToast", { scope: rule.title }));
      await refreshPolicies();
    } catch {
      toast.error(t("agentPolicies.saveErrorFallback"));
    } finally {
      setSaving(false);
    }
  };

  const handleImportLegacyGlobal = async () => {
    if (!accessToken || !legacyEffective) return;
    setSaving(true);
    try {
      const importReq = {
        scope_type: "global" as const,
        scope_id: "",
        config: legacyEffective.effective_config,
        locked_keys: [],
      };
      await upsertAgentPolicy(accessToken, importReq);
      toast.success(t("agentPolicies.savedToast", { scope: "global" }));
      await refreshPolicies();
    } catch {
      toast.error(t("agentPolicies.saveErrorFallback"));
    } finally {
      setSaving(false);
    }
  };

  const handleImportJson = async (claudeConfig: Record<string, unknown>) => {
    if (!accessToken) return;
    setSaving(true);
    try {
      const importReq = {
        scope_type: "global" as const,
        scope_id: "",
        config: { claude_code: claudeConfig },
        locked_keys: [],
      };
      await upsertAgentPolicy(accessToken, importReq);
      toast.success(t("agentPolicies.savedToast", { scope: "global" }));
      await refreshPolicies();
    } catch {
      toast.error(t("agentPolicies.saveErrorFallback"));
    } finally {
      setSaving(false);
    }
  };

  const handleSaveNativeScope = async (
    scopeType: AgentPolicyScopeType,
    scopeId: string,
    config: Record<string, unknown>,
    lockedKeys: string[],
  ) => {
    if (!accessToken) return;
    setSaving(true);
    try {
      const nativeReq = {
        scope_type: scopeType,
        scope_id: scopeId,
        config,
        locked_keys: lockedKeys,
      };
      await upsertAgentPolicy(accessToken, nativeReq);
      toast.success(t("agentPolicies.savedToast", { scope: scopeType }));
      await refreshPolicies();
    } catch {
      toast.error(t("agentPolicies.saveErrorFallback"));
    } finally {
      setSaving(false);
    }
  };

  const handleDeleteNativeScope = async (scopeType: AgentPolicyScopeType, scopeId: string) => {
    if (!accessToken) return;
    setSaving(true);
    try {
      await deleteAgentPolicy(accessToken, scopeType, scopeId);
      toast.success(t("agentPolicies.deletedToast", { scope: scopeType }));
      await refreshPolicies();
    } catch {
      toast.error(t("agentPolicies.deleteErrorFallback"));
    } finally {
      setSaving(false);
    }
  };

  const isReadyAndEmpty = !loading && !loadError && policies.length === 0;
  const showEmptyState = isReadyAndEmpty && !dismissedEmptyState && !viewAsTeamId;

  if (loadError) {
    return (
      <Alert variant="destructive">
        <AlertTitle>{t("agentPolicies.loadErrorTitle")}</AlertTitle>
        <AlertDescription className="mt-2 flex items-center justify-between gap-3">
          <span>{loadError}</span>
          <Button type="button" size="sm" variant="outline" onClick={() => void refreshPolicies()}>
            {t("agentPolicies.refresh")}
          </Button>
        </AlertDescription>
      </Alert>
    );
  }

  return (
    <div className="space-y-4">
      <Tabs value={subTab} onValueChange={(v) => setSubTab(v as "policies" | "native" | "rollout")}>
        <TabsList>
          <TabsTrigger value="policies">{t("agentPolicies.tabs.policies")}</TabsTrigger>
          <TabsTrigger value="native">{t("agentPolicies.tabs.native")}</TabsTrigger>
          <TabsTrigger value="rollout">{t("agentPolicies.tabs.fleet")}</TabsTrigger>
        </TabsList>

        <TabsContent value="policies" className="mt-4">
          {showEmptyState ? (
            <ImportEmptyState
              hasLegacyGlobal={hasLegacyGlobal}
              canEdit={canEdit}
              saving={saving}
              onImportLegacyGlobal={handleImportLegacyGlobal}
              onImportJson={handleImportJson}
              onStartFromScratch={() => setDismissedEmptyState(true)}
            />
          ) : (
            <PolicyRuleList
              summaries={summaries}
              teams={teams}
              viewAsTeamId={viewAsTeamId}
              onViewAsTeamChange={handleViewAsTeamChange}
              effectiveForTeam={effectiveForTeam}
              loadingEffective={loadingEffective}
              canEdit={canEdit}
              saving={saving}
              hasCustomJson={hasCustomJson}
              onOpenNativeConfig={() => setSubTab("native")}
              onSaveRule={handleSaveRule}
            />
          )}
        </TabsContent>

        <TabsContent value="native" className="mt-4">
          <NativeConfigTab
            accessToken={accessToken}
            policies={policies}
            teams={teams}
            initialTeamId={viewAsTeamId}
            canEdit={canEdit}
            saving={saving}
            onSaveScope={handleSaveNativeScope}
            onDeleteScope={handleDeleteNativeScope}
          />
        </TabsContent>

        <TabsContent value="rollout" className="mt-4">
          <FleetStatusPanel
            accessToken={accessToken}
            scopeType={viewAsTeamId ? "team" : "global"}
            scopeId={viewAsTeamId ?? ""}
            reloadNonce={fleetReloadNonce}
            onRefresh={() => setFleetReloadNonce((n) => n + 1)}
          />
        </TabsContent>
      </Tabs>
    </div>
  );
}
