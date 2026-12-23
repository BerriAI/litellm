"use client";

import React, { useCallback, useEffect, useMemo, useState } from "react";
import { useRouter, useSearchParams } from "next/navigation";
import { useTranslation } from "react-i18next";
import { RefreshCw, Save, ShieldCheck, Trash2 } from "lucide-react";

import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import useCan from "@/app/(dashboard)/hooks/useCan";
import { teamListCall } from "@/components/networking";
import { PageHeader, PageHeaderDescription, PageHeaderTitle } from "@/components/shared/PageHeader";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { toast } from "@/lib/toast";
import { isProxyAdminRole } from "@/utils/roles";
import { uiHref } from "@/utils/uiHref";

import {
  deleteAgentPolicy,
  fetchEffectiveAgentPolicy,
  listAgentPolicies,
  upsertAgentPolicy,
  type AgentPolicyHarness,
  type AgentPolicyScopeType,
  type EffectiveAgentPolicyResponse,
  type StoredAgentPolicy,
} from "./agentPolicyApi";
import {
  applyGuidedClaudeControls,
  buildProvenanceRows,
  extractGuidedClaudeControls,
  getHarnessSection,
  parseHarnessJsonInput,
  parseLineList,
  setHarnessSection,
  toggleLockedPath,
  type GuidedClaudeControls,
} from "./agentPolicyHelpers";
import AgentPolicyTabs, { type TextFieldKey } from "./AgentPolicyTabs";

interface TeamOption {
  team_id: string;
  team_alias?: string | null;
  organization_id?: string | null;
}

interface PolicyDraft {
  key: string;
  config: Record<string, unknown>;
  lockedKeys: string[];
  rawJsonByHarness: Partial<Record<AgentPolicyHarness, string>>;
  rawJsonErrorByHarness: Partial<Record<AgentPolicyHarness, string | null>>;
  textInputs: Partial<Record<TextFieldKey, string>>;
}

const VALID_SCOPES: readonly AgentPolicyScopeType[] = ["global", "team", "org", "user"];

type ScopeIdLabelKey = "agentPolicies.scope.team" | "agentPolicies.scope.orgId" | "agentPolicies.scope.userId";

function normalizeScope(raw: string | null): AgentPolicyScopeType {
  return VALID_SCOPES.includes(raw as AgentPolicyScopeType) ? (raw as AgentPolicyScopeType) : "global";
}

function getScopeIdLabelKey(scopeType: AgentPolicyScopeType): ScopeIdLabelKey {
  if (scopeType === "team") return "agentPolicies.scope.team";
  if (scopeType === "org") return "agentPolicies.scope.orgId";
  return "agentPolicies.scope.userId";
}

function computeEditorTextValues(
  activeDraft: PolicyDraft | null,
  guidedControls: GuidedClaudeControls,
  lockedKeys: readonly string[],
) {
  return {
    allowedMcpValue: activeDraft?.textInputs.allowedMcp ?? guidedControls.allowedMcpGatewayServers.join("\n"),
    deniedToolsValue: activeDraft?.textInputs.deniedTools ?? guidedControls.deniedTools.join("\n"),
    enabledPluginsValue: activeDraft?.textInputs.enabledPlugins ?? guidedControls.enabledPlugins.join("\n"),
    lockedKeysValue: activeDraft?.textInputs.lockedKeys ?? lockedKeys.join("\n"),
  };
}

function buildEffectiveParams(
  scopeType: AgentPolicyScopeType,
  normalizedScopeId: string,
  selectedTeamOrgId: string | undefined,
  activeHarness: AgentPolicyHarness,
) {
  const params: { org_id?: string; team_id?: string; user_id?: string; harness?: "claude_code" } = {};
  if (scopeType === "org" && normalizedScopeId) params.org_id = normalizedScopeId;
  if (scopeType === "team" && normalizedScopeId) {
    params.team_id = normalizedScopeId;
    if (selectedTeamOrgId) params.org_id = selectedTeamOrgId;
  }
  if (scopeType === "user" && normalizedScopeId) params.user_id = normalizedScopeId;
  if (activeHarness === "claude_code") params.harness = "claude_code";
  return params;
}

interface ScopeSelectorCardProps {
  scopeType: AgentPolicyScopeType;
  scopeId: string;
  normalizedScopeId: string;
  teams: readonly TeamOption[];
  policies: readonly StoredAgentPolicy[];
  hasStoredPolicy: boolean;
  canEdit: boolean;
  controlsEditable: boolean;
  saving: boolean;
  hasAnyJsonError: boolean;
  onScopeTypeChange: (next: AgentPolicyScopeType) => void;
  onScopeIdChange: (nextId: string) => void;
  onSelectStoredPolicy: (policy: StoredAgentPolicy) => void;
  onRefresh: () => void;
  onSave: () => void;
  onDelete: () => void;
}

function ScopeSelectorCard(props: ScopeSelectorCardProps) {
  const { t } = useTranslation();
  const {
    scopeType,
    scopeId,
    normalizedScopeId,
    teams,
    policies,
    hasStoredPolicy,
    canEdit,
    controlsEditable,
    saving,
    hasAnyJsonError,
    onScopeTypeChange,
    onScopeIdChange,
    onSelectStoredPolicy,
    onRefresh,
    onSave,
    onDelete,
  } = props;

  return (
    <Card>
      <CardHeader className="pb-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <CardTitle className="text-base">{t("agentPolicies.scope.title")}</CardTitle>
            <CardDescription>{t("agentPolicies.scope.description")}</CardDescription>
          </div>
          <div className="flex items-center gap-2">
            <Button type="button" variant="outline" size="sm" onClick={onRefresh}>
              <RefreshCw className="mr-1.5 h-3.5 w-3.5" />
              {t("agentPolicies.refresh")}
            </Button>
            {hasStoredPolicy && canEdit && (
              <Button
                type="button"
                variant="outline"
                size="sm"
                onClick={onDelete}
                disabled={saving || !controlsEditable}
              >
                <Trash2 className="mr-1.5 h-3.5 w-3.5" />
                {t("agentPolicies.deletePolicy")}
              </Button>
            )}
            {canEdit && (
              <Button
                type="button"
                size="sm"
                onClick={onSave}
                disabled={saving || !controlsEditable || hasAnyJsonError}
              >
                <Save className="mr-1.5 h-3.5 w-3.5" />
                {saving ? t("agentPolicies.saving") : t("agentPolicies.savePolicy")}
              </Button>
            )}
          </div>
        </div>
      </CardHeader>
      <CardContent className="space-y-4">
        <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
          <div className="space-y-1.5">
            <Label htmlFor="agent-policy-scope-type">{t("agentPolicies.scope.layerLabel")}</Label>
            <select
              id="agent-policy-scope-type"
              aria-label={t("agentPolicies.scope.layerLabel")}
              className="flex h-9 w-full rounded-md border border-input bg-background px-3 py-1 text-sm shadow-xs"
              value={scopeType}
              onChange={(e) => onScopeTypeChange(normalizeScope(e.target.value))}
            >
              <option value="global">{t("agentPolicies.scope.global")}</option>
              <option value="team">{t("agentPolicies.scope.team")}</option>
              <option value="org">{t("agentPolicies.scope.org")}</option>
              <option value="user">{t("agentPolicies.scope.user")}</option>
            </select>
          </div>

          {scopeType !== "global" && (
            <div className="space-y-1.5 md:col-span-2">
              <Label htmlFor="agent-policy-scope-id">{t(getScopeIdLabelKey(scopeType))}</Label>
              {scopeType === "team" && teams.length > 0 ? (
                <div className="flex gap-2">
                  <select
                    id="agent-policy-scope-id"
                    aria-label={t("agentPolicies.scope.team")}
                    className="flex h-9 w-full rounded-md border border-input bg-background px-3 py-1 text-sm shadow-xs"
                    value={scopeId}
                    onChange={(e) => onScopeIdChange(e.target.value)}
                  >
                    <option value="">{t("agentPolicies.scope.selectTeam")}</option>
                    {teams.map((team) => (
                      <option key={team.team_id} value={team.team_id}>
                        {team.team_alias ? `${team.team_alias} (${team.team_id})` : team.team_id}
                      </option>
                    ))}
                  </select>
                  <Input
                    aria-label={t("agentPolicies.scope.customTeamPlaceholder")}
                    placeholder={t("agentPolicies.scope.customTeamPlaceholder")}
                    value={scopeId}
                    onChange={(e) => onScopeIdChange(e.target.value)}
                    className="max-w-xs"
                  />
                </div>
              ) : (
                <Input
                  id="agent-policy-scope-id"
                  placeholder={t("agentPolicies.scope.enterScopePlaceholder", { scope: scopeType })}
                  value={scopeId}
                  onChange={(e) => onScopeIdChange(e.target.value)}
                />
              )}
            </div>
          )}
        </div>

        {policies.length > 0 && (
          <div className="flex flex-wrap items-center gap-2 pt-1">
            <span className="text-xs font-medium text-muted-foreground">{t("agentPolicies.scope.storedPolicies")}</span>
            {policies.map((policy) => {
              const isSelected = policy.scope_type === scopeType && policy.scope_id === normalizedScopeId;
              const label = policy.scope_id ? `${policy.scope_type}:${policy.scope_id}` : policy.scope_type;
              return (
                <Button
                  key={policy.policy_id}
                  type="button"
                  size="sm"
                  variant={isSelected ? "default" : "outline"}
                  className="h-7 px-2.5 text-xs"
                  onClick={() => onSelectStoredPolicy(policy)}
                >
                  {label}
                  {policy.locked_keys.length > 0 && (
                    <Badge variant="secondary" className="ml-1.5 px-1 py-0 text-[10px]">
                      {t("agentPolicies.lockedCount", { count: policy.locked_keys.length })}
                    </Badge>
                  )}
                </Button>
              );
            })}
          </div>
        )}
      </CardContent>
    </Card>
  );
}

export default function AgentPoliciesView() {
  const { t } = useTranslation();
  const { accessToken, userRole, isViewOnly } = useAuthorized();
  const canView = useCan("viewAgentPolicies");
  const isReadOnlyAdmin = isViewOnly || userRole === "Admin Viewer" || userRole === "proxy_admin_viewer";
  const canEdit = isProxyAdminRole(userRole) && !isReadOnlyAdmin;
  const router = useRouter();
  const searchParams = useSearchParams();

  const [scopeType, setScopeType] = useState<AgentPolicyScopeType>(() => normalizeScope(searchParams.get("scope")));
  const [scopeId, setScopeId] = useState<string>(() => searchParams.get("scope_id") ?? "");
  const [activeTab, setActiveTab] = useState<string>("guided");
  const [activeHarness, setActiveHarness] = useState<AgentPolicyHarness>("claude_code");

  const [policies, setPolicies] = useState<StoredAgentPolicy[]>([]);
  const [loadedToken, setLoadedToken] = useState<string | null>(null);
  const [teams, setTeams] = useState<TeamOption[]>([]);
  const [draft, setDraft] = useState<PolicyDraft | null>(null);
  const [effective, setEffective] = useState<EffectiveAgentPolicyResponse | null>(null);
  const [reloadNonce, setReloadNonce] = useState<number>(0);

  const [saving, setSaving] = useState<boolean>(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const normalizedScopeId = scopeType === "global" ? "" : scopeId.trim();
  const draftKey = `${scopeType}:${normalizedScopeId}`;
  const policiesLoaded = Boolean(accessToken) && loadedToken === accessToken;
  const controlsEditable = canEdit && policiesLoaded && !errorMessage;

  const currentStoredPolicy = useMemo(
    () => policies.find((p) => p.scope_type === scopeType && p.scope_id === normalizedScopeId) ?? null,
    [policies, scopeType, normalizedScopeId],
  );

  const selectedTeamOrgId = useMemo(() => {
    if (scopeType !== "team" || !normalizedScopeId) return undefined;
    return teams.find((team) => team.team_id === normalizedScopeId)?.organization_id ?? undefined;
  }, [scopeType, normalizedScopeId, teams]);

  const activeDraft = draft && draft.key === draftKey ? draft : null;
  const config = useMemo(
    () => activeDraft?.config ?? currentStoredPolicy?.config ?? {},
    [activeDraft, currentStoredPolicy],
  );
  const lockedKeys = useMemo(
    () => activeDraft?.lockedKeys ?? currentStoredPolicy?.locked_keys ?? [],
    [activeDraft, currentStoredPolicy],
  );
  const rawJsonText = useMemo(
    () =>
      activeDraft?.rawJsonByHarness[activeHarness] ?? JSON.stringify(getHarnessSection(config, activeHarness), null, 2),
    [activeDraft, config, activeHarness],
  );
  const rawJsonError = activeDraft?.rawJsonErrorByHarness[activeHarness] ?? null;
  const hasAnyJsonError = Boolean(
    activeDraft && Object.values(activeDraft.rawJsonErrorByHarness).some((err) => Boolean(err)),
  );

  const guidedControls = useMemo(() => extractGuidedClaudeControls(config), [config]);
  const provenanceRows = useMemo(
    () => (effective ? buildProvenanceRows(effective.effective_config, effective.provenance) : []),
    [effective],
  );

  const syncUrl = useCallback(
    (nextScope: AgentPolicyScopeType, nextScopeId: string) => {
      const params = new URLSearchParams();
      if (nextScope !== "global") {
        params.set("scope", nextScope);
        if (nextScopeId.trim()) {
          params.set("scope_id", nextScopeId.trim());
        }
      }
      const qs = params.toString();
      router.replace(qs ? `${uiHref("agent-policies")}?${qs}` : uiHref("agent-policies"));
    },
    [router],
  );

  useEffect(() => {
    if (!accessToken || !canView) return;
    let cancelled = false;
    Promise.all([listAgentPolicies(accessToken), teamListCall(accessToken, null).catch(() => [])])
      .then(([fetchedPolicies, fetchedTeams]) => {
        if (cancelled) return;
        setPolicies(fetchedPolicies);
        setLoadedToken(accessToken);
        setErrorMessage(null);
        if (Array.isArray(fetchedTeams)) {
          setTeams(fetchedTeams as TeamOption[]);
        }
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setLoadedToken(accessToken);
        setErrorMessage(err instanceof Error ? err.message : t("agentPolicies.loadErrorFallback"));
      });
    return () => {
      cancelled = true;
    };
  }, [accessToken, canView, reloadNonce, t]);

  useEffect(() => {
    if (!accessToken || !canView) return;
    let cancelled = false;
    const params = buildEffectiveParams(scopeType, normalizedScopeId, selectedTeamOrgId, activeHarness);
    fetchEffectiveAgentPolicy(accessToken, params)
      .then((result) => {
        if (!cancelled) setEffective(result);
      })
      .catch(() => {
        if (!cancelled) setEffective(null);
      });
    return () => {
      cancelled = true;
    };
  }, [accessToken, canView, scopeType, normalizedScopeId, selectedTeamOrgId, activeHarness, reloadNonce]);

  const applyDraftOverrides = (overrides: Partial<PolicyDraft>) => {
    const nextDraft: PolicyDraft = {
      key: draftKey,
      config,
      lockedKeys,
      rawJsonByHarness: activeDraft?.rawJsonByHarness ?? {},
      rawJsonErrorByHarness: activeDraft?.rawJsonErrorByHarness ?? {},
      textInputs: activeDraft?.textInputs ?? {},
      ...overrides,
    };
    setDraft(nextDraft);
  };

  const handleScopeTypeChange = (next: AgentPolicyScopeType) => {
    const nextId = next === "global" ? "" : scopeId;
    setScopeType(next);
    setScopeId(nextId);
    setDraft(null);
    syncUrl(next, nextId);
  };

  const handleScopeIdChange = (nextId: string) => {
    setScopeId(nextId);
    setDraft(null);
    syncUrl(scopeType, nextId);
  };

  const handleSelectStoredPolicy = (policy: StoredAgentPolicy) => {
    setScopeType(policy.scope_type);
    setScopeId(policy.scope_id);
    setDraft(null);
    syncUrl(policy.scope_type, policy.scope_id);
  };

  const updateGuided = (patch: Partial<GuidedClaudeControls>, textField?: [TextFieldKey, string]) => {
    const updated = applyGuidedClaudeControls(config, patch);
    const nextTextInputs = textField
      ? { ...(activeDraft?.textInputs ?? {}), [textField[0]]: textField[1] }
      : activeDraft?.textInputs ?? {};
    const draftOverrides: Partial<PolicyDraft> = {
      config: updated,
      rawJsonByHarness: {
        ...(activeDraft?.rawJsonByHarness ?? {}),
        claude_code: JSON.stringify(getHarnessSection(updated, "claude_code"), null, 2),
      },
      rawJsonErrorByHarness: {
        ...(activeDraft?.rawJsonErrorByHarness ?? {}),
        claude_code: null,
      },
      textInputs: nextTextInputs,
    };
    applyDraftOverrides(draftOverrides);
  };

  const handleToggleLock = (path: string) => {
    const nextLocked = toggleLockedPath(lockedKeys, path, !lockedKeys.includes(path));
    const nextTextInputs = { ...(activeDraft?.textInputs ?? {}) };
    delete nextTextInputs.lockedKeys;
    applyDraftOverrides({ lockedKeys: nextLocked, textInputs: nextTextInputs });
  };

  const handleLockedKeysTextChange = (text: string) => {
    applyDraftOverrides({
      lockedKeys: parseLineList(text),
      textInputs: { ...(activeDraft?.textInputs ?? {}), lockedKeys: text },
    });
  };

  const handleRawJsonChange = (text: string) => {
    const parsed = parseHarnessJsonInput(text);
    const nextConfig = parsed.value ? setHarnessSection(config, activeHarness, parsed.value) : config;
    const nextTextInputs =
      activeHarness === "claude_code" && parsed.value
        ? { lockedKeys: activeDraft?.textInputs.lockedKeys }
        : activeDraft?.textInputs ?? {};
    const draftOverrides: Partial<PolicyDraft> = {
      config: nextConfig,
      rawJsonByHarness: { ...(activeDraft?.rawJsonByHarness ?? {}), [activeHarness]: text },
      rawJsonErrorByHarness: { ...(activeDraft?.rawJsonErrorByHarness ?? {}), [activeHarness]: parsed.error ?? null },
      textInputs: nextTextInputs,
    };
    applyDraftOverrides(draftOverrides);
  };

  const handleSave = async () => {
    if (!accessToken || !controlsEditable) return;
    if (scopeType !== "global" && !normalizedScopeId) {
      toast.error(t("agentPolicies.missingScopeId", { scope: scopeType }));
      return;
    }
    if (hasAnyJsonError) {
      toast.error(t("agentPolicies.fixJsonError"));
      return;
    }
    setSaving(true);
    try {
      const upsertPayload = {
        scope_type: scopeType,
        scope_id: normalizedScopeId,
        config,
        locked_keys: lockedKeys,
      };
      await upsertAgentPolicy(accessToken, upsertPayload);
      const label = normalizedScopeId ? `${scopeType} (${normalizedScopeId})` : scopeType;
      toast.success(t("agentPolicies.savedToast", { scope: label }));
      setDraft(null);
      setReloadNonce((n) => n + 1);
    } catch (err) {
      toast.error(err instanceof Error ? err.message : t("agentPolicies.saveErrorFallback"));
    } finally {
      setSaving(false);
    }
  };

  const handleDelete = async () => {
    if (!accessToken || !controlsEditable || !currentStoredPolicy) return;
    setSaving(true);
    try {
      await deleteAgentPolicy(accessToken, scopeType, normalizedScopeId);
      const label = normalizedScopeId ? `${scopeType} (${normalizedScopeId})` : scopeType;
      toast.success(t("agentPolicies.deletedToast", { scope: label }));
      setDraft(null);
      setReloadNonce((n) => n + 1);
    } catch (err) {
      toast.error(err instanceof Error ? err.message : t("agentPolicies.deleteErrorFallback"));
    } finally {
      setSaving(false);
    }
  };

  if (!canView) {
    return (
      <PageHeader>
        <PageHeaderTitle>
          <ShieldCheck />
          {t("agentPolicies.title")}
        </PageHeaderTitle>
        <PageHeaderDescription>{t("agentPolicies.adminOnly")}</PageHeaderDescription>
      </PageHeader>
    );
  }

  const { allowedMcpValue, deniedToolsValue, enabledPluginsValue, lockedKeysValue } = computeEditorTextValues(
    activeDraft,
    guidedControls,
    lockedKeys,
  );

  return (
    <div className="space-y-6">
      <PageHeader>
        <PageHeaderTitle>
          <ShieldCheck />
          {t("agentPolicies.title")}
        </PageHeaderTitle>
        <PageHeaderDescription>{t("agentPolicies.description")}</PageHeaderDescription>
      </PageHeader>

      {errorMessage && (
        <Alert variant="destructive">
          <AlertTitle>{t("agentPolicies.loadErrorTitle")}</AlertTitle>
          <AlertDescription>{errorMessage}</AlertDescription>
        </Alert>
      )}

      <ScopeSelectorCard
        scopeType={scopeType}
        scopeId={scopeId}
        normalizedScopeId={normalizedScopeId}
        teams={teams}
        policies={policies}
        hasStoredPolicy={Boolean(currentStoredPolicy)}
        canEdit={canEdit}
        controlsEditable={controlsEditable}
        saving={saving}
        hasAnyJsonError={hasAnyJsonError}
        onScopeTypeChange={handleScopeTypeChange}
        onScopeIdChange={handleScopeIdChange}
        onSelectStoredPolicy={handleSelectStoredPolicy}
        onRefresh={() => setReloadNonce((n) => n + 1)}
        onSave={() => void handleSave()}
        onDelete={() => void handleDelete()}
      />

      <AgentPolicyTabs
        accessToken={accessToken}
        scopeType={scopeType}
        scopeId={normalizedScopeId}
        reloadNonce={reloadNonce}
        activeTab={activeTab}
        onTabChange={setActiveTab}
        activeHarness={activeHarness}
        onHarnessChange={setActiveHarness}
        controlsEditable={controlsEditable}
        guidedControls={guidedControls}
        lockedKeys={lockedKeys}
        allowedMcpValue={allowedMcpValue}
        deniedToolsValue={deniedToolsValue}
        enabledPluginsValue={enabledPluginsValue}
        lockedKeysValue={lockedKeysValue}
        rawJsonText={rawJsonText}
        rawJsonError={rawJsonError}
        effective={effective}
        provenanceRows={provenanceRows}
        onUpdateGuided={updateGuided}
        onToggleLock={handleToggleLock}
        onRawJsonChange={handleRawJsonChange}
        onLockedKeysTextChange={handleLockedKeysTextChange}
        onRefresh={() => setReloadNonce((n) => n + 1)}
      />
    </div>
  );
}
