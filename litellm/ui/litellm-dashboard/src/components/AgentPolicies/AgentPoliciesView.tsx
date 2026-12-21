"use client";

import React, { useCallback, useEffect, useMemo, useState } from "react";
import { useRouter, useSearchParams } from "next/navigation";
import { useTranslation } from "react-i18next";
import { Lock, LockOpen, RefreshCw, Save, ShieldCheck, Trash2 } from "lucide-react";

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
import { Switch } from "@/components/ui/switch";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Textarea } from "@/components/ui/textarea";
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
  GUIDED_LOCK_PATHS,
  parseHarnessJsonInput,
  parseLineList,
  setHarnessSection,
  toggleLockedPath,
  type GuidedClaudeControls,
} from "./agentPolicyHelpers";

interface TeamOption {
  team_id: string;
  team_alias?: string | null;
}

interface PolicyDraft {
  key: string;
  config: Record<string, unknown>;
  lockedKeys: string[];
  rawJsonText: string;
  rawJsonError: string | null;
}

const VALID_SCOPES: readonly AgentPolicyScopeType[] = ["global", "team", "org", "user"];

function normalizeScope(raw: string | null): AgentPolicyScopeType {
  return VALID_SCOPES.includes(raw as AgentPolicyScopeType) ? (raw as AgentPolicyScopeType) : "global";
}

function getScopeIdLabelKey(scopeType: AgentPolicyScopeType): string {
  if (scopeType === "team") return "agentPolicies.scope.team";
  if (scopeType === "org") return "agentPolicies.scope.orgId";
  return "agentPolicies.scope.userId";
}

interface LockToggleButtonProps {
  locked: boolean;
  disabled: boolean;
  label: string;
  lockedText: string;
  lockText: string;
  onToggle: () => void;
}

function LockToggleButton({ locked, disabled, label, lockedText, lockText, onToggle }: LockToggleButtonProps) {
  return (
    <Button
      type="button"
      variant={locked ? "secondary" : "ghost"}
      size="sm"
      disabled={disabled}
      onClick={onToggle}
      aria-label={label}
      className="gap-1.5 text-xs"
    >
      {locked ? <Lock className="h-3.5 w-3.5" /> : <LockOpen className="h-3.5 w-3.5" />}
      {locked ? lockedText : lockText}
    </Button>
  );
}

export default function AgentPoliciesView() {
  const { t } = useTranslation();
  const { accessToken, userRole } = useAuthorized();
  const canView = useCan("viewAgentPolicies");
  const canEdit = isProxyAdminRole(userRole) && userRole !== "proxy_admin_viewer";
  const router = useRouter();
  const searchParams = useSearchParams();

  const [scopeType, setScopeType] = useState<AgentPolicyScopeType>(() => normalizeScope(searchParams.get("scope")));
  const [scopeId, setScopeId] = useState<string>(() => searchParams.get("scope_id") ?? "");
  const [activeTab, setActiveTab] = useState<string>("guided");
  const [activeHarness, setActiveHarness] = useState<AgentPolicyHarness>("claude_code");

  const [policies, setPolicies] = useState<StoredAgentPolicy[]>([]);
  const [teams, setTeams] = useState<TeamOption[]>([]);
  const [draft, setDraft] = useState<PolicyDraft | null>(null);
  const [effective, setEffective] = useState<EffectiveAgentPolicyResponse | null>(null);
  const [reloadNonce, setReloadNonce] = useState<number>(0);

  const [saving, setSaving] = useState<boolean>(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const normalizedScopeId = scopeType === "global" ? "" : scopeId.trim();
  const draftKey = `${scopeType}:${normalizedScopeId}:${activeHarness}`;

  const currentStoredPolicy = useMemo(
    () => policies.find((p) => p.scope_type === scopeType && p.scope_id === normalizedScopeId) ?? null,
    [policies, scopeType, normalizedScopeId],
  );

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
    () => activeDraft?.rawJsonText ?? JSON.stringify(getHarnessSection(config, activeHarness), null, 2),
    [activeDraft, config, activeHarness],
  );
  const rawJsonError = activeDraft?.rawJsonError ?? null;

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
    Promise.all([
      listAgentPolicies(accessToken),
      teamListCall(accessToken, null).catch(() => []),
    ])
      .then(([fetchedPolicies, fetchedTeams]) => {
        if (cancelled) return;
        setPolicies(fetchedPolicies);
        setErrorMessage(null);
        if (Array.isArray(fetchedTeams)) {
          setTeams(fetchedTeams as TeamOption[]);
        }
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setErrorMessage(err instanceof Error ? err.message : t("agentPolicies.loadErrorFallback"));
      });
    return () => {
      cancelled = true;
    };
  }, [accessToken, canView, reloadNonce, t]);

  useEffect(() => {
    if (!accessToken || !canView) return;
    let cancelled = false;
    const params: {
      org_id?: string;
      team_id?: string;
      user_id?: string;
      harness?: "claude_code";
    } = {};
    if (scopeType === "org" && normalizedScopeId) params.org_id = normalizedScopeId;
    if (scopeType === "team" && normalizedScopeId) params.team_id = normalizedScopeId;
    if (scopeType === "user" && normalizedScopeId) params.user_id = normalizedScopeId;
    if (activeHarness === "claude_code") params.harness = "claude_code";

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
  }, [accessToken, canView, scopeType, normalizedScopeId, activeHarness, reloadNonce]);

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

  const updateGuided = (patch: Partial<GuidedClaudeControls>) => {
    const updated = applyGuidedClaudeControls(config, { ...guidedControls, ...patch });
    setDraft({
      key: draftKey,
      config: updated,
      lockedKeys,
      rawJsonText: JSON.stringify(getHarnessSection(updated, activeHarness), null, 2),
      rawJsonError: null,
    });
  };

  const handleToggleLock = (path: string) => {
    const nextLocked = toggleLockedPath(lockedKeys, path, !lockedKeys.includes(path));
    setDraft({
      key: draftKey,
      config,
      lockedKeys: nextLocked,
      rawJsonText,
      rawJsonError,
    });
  };

  const handleLockedKeysTextChange = (text: string) => {
    setDraft({
      key: draftKey,
      config,
      lockedKeys: parseLineList(text),
      rawJsonText,
      rawJsonError,
    });
  };

  const handleRawJsonChange = (text: string) => {
    const parsed = parseHarnessJsonInput(text);
    const nextConfig = parsed.value ? setHarnessSection(config, activeHarness, parsed.value) : config;
    setDraft({
      key: draftKey,
      config: nextConfig,
      lockedKeys,
      rawJsonText: text,
      rawJsonError: parsed.error ?? null,
    });
  };

  const handleSave = async () => {
    if (!accessToken || !canEdit) return;
    if (scopeType !== "global" && !normalizedScopeId) {
      toast.error(t("agentPolicies.missingScopeId", { scope: scopeType }));
      return;
    }
    if (rawJsonError) {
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
    if (!accessToken || !canEdit || !currentStoredPolicy) return;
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

  const lockedText = t("agentPolicies.locked");
  const lockText = t("agentPolicies.lock");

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

      <Card>
        <CardHeader className="pb-3">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <CardTitle className="text-base">{t("agentPolicies.scope.title")}</CardTitle>
              <CardDescription>{t("agentPolicies.scope.description")}</CardDescription>
            </div>
            <div className="flex items-center gap-2">
              <Button type="button" variant="outline" size="sm" onClick={() => setReloadNonce((n) => n + 1)}>
                <RefreshCw className="mr-1.5 h-3.5 w-3.5" />
                {t("agentPolicies.refresh")}
              </Button>
              {currentStoredPolicy && canEdit && (
                <Button type="button" variant="outline" size="sm" onClick={() => void handleDelete()} disabled={saving}>
                  <Trash2 className="mr-1.5 h-3.5 w-3.5" />
                  {t("agentPolicies.deletePolicy")}
                </Button>
              )}
              {canEdit && (
                <Button type="button" size="sm" onClick={() => void handleSave()} disabled={saving || Boolean(rawJsonError)}>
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
                onChange={(e) => handleScopeTypeChange(normalizeScope(e.target.value))}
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
                      onChange={(e) => handleScopeIdChange(e.target.value)}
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
                      onChange={(e) => handleScopeIdChange(e.target.value)}
                      className="max-w-xs"
                    />
                  </div>
                ) : (
                  <Input
                    id="agent-policy-scope-id"
                    placeholder={t("agentPolicies.scope.enterScopePlaceholder", { scope: scopeType })}
                    value={scopeId}
                    onChange={(e) => handleScopeIdChange(e.target.value)}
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
                    onClick={() => handleSelectStoredPolicy(policy)}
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

      <Tabs value={activeTab} onValueChange={setActiveTab}>
        <TabsList>
          <TabsTrigger value="guided">{t("agentPolicies.tabs.guided")}</TabsTrigger>
          <TabsTrigger value="native">{t("agentPolicies.tabs.native")}</TabsTrigger>
          <TabsTrigger value="effective">{t("agentPolicies.tabs.effective")}</TabsTrigger>
        </TabsList>

        <TabsContent value="guided" className="space-y-4 pt-3">
          <Card>
            <CardHeader>
              <CardTitle className="text-base">{t("agentPolicies.mcp.title")}</CardTitle>
              <CardDescription>{t("agentPolicies.mcp.description")}</CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="flex items-center justify-between gap-4">
                <div className="space-y-0.5">
                  <Label htmlFor="toggle-block-local-mcps">{t("agentPolicies.mcp.blockLocalLabel")}</Label>
                  <p className="text-xs text-muted-foreground">{t("agentPolicies.mcp.blockLocalHint")}</p>
                </div>
                <div className="flex items-center gap-2">
                  <LockToggleButton
                    locked={lockedKeys.includes(GUIDED_LOCK_PATHS.mcpManagedOnly)}
                    disabled={!canEdit}
                    label={t("agentPolicies.mcp.lockManagedOnly")}
                    lockedText={lockedText}
                    lockText={lockText}
                    onToggle={() => handleToggleLock(GUIDED_LOCK_PATHS.mcpManagedOnly)}
                  />
                  <Switch
                    id="toggle-block-local-mcps"
                    aria-label={t("agentPolicies.mcp.blockLocalLabel")}
                    checked={guidedControls.blockLocalMcps}
                    disabled={!canEdit}
                    onCheckedChange={(checked) => updateGuided({ blockLocalMcps: checked })}
                  />
                </div>
              </div>

              <div className="space-y-1.5">
                <div className="flex items-center justify-between">
                  <Label htmlFor="input-allowed-mcp-servers">{t("agentPolicies.mcp.allowedLabel")}</Label>
                  <LockToggleButton
                    locked={lockedKeys.includes(GUIDED_LOCK_PATHS.mcpAllowlist)}
                    disabled={!canEdit}
                    label={t("agentPolicies.mcp.lockAllowed")}
                    lockedText={lockedText}
                    lockText={lockText}
                    onToggle={() => handleToggleLock(GUIDED_LOCK_PATHS.mcpAllowlist)}
                  />
                </div>
                <Textarea
                  id="input-allowed-mcp-servers"
                  rows={2}
                  disabled={!canEdit}
                  placeholder={t("agentPolicies.mcp.allowedPlaceholder")}
                  value={guidedControls.allowedMcpGatewayServers.join("\n")}
                  onChange={(e) => updateGuided({ allowedMcpGatewayServers: parseLineList(e.target.value) })}
                />
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle className="text-base">{t("agentPolicies.safety.title")}</CardTitle>
              <CardDescription>{t("agentPolicies.safety.description")}</CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="flex items-center justify-between gap-4">
                <div className="space-y-0.5">
                  <Label htmlFor="toggle-disable-bypass">{t("agentPolicies.safety.disableBypassLabel")}</Label>
                  <p className="text-xs text-muted-foreground">{t("agentPolicies.safety.disableBypassHint")}</p>
                </div>
                <div className="flex items-center gap-2">
                  <LockToggleButton
                    locked={lockedKeys.includes(GUIDED_LOCK_PATHS.disableBypassMode)}
                    disabled={!canEdit}
                    label={t("agentPolicies.safety.lockDisableBypass")}
                    lockedText={lockedText}
                    lockText={lockText}
                    onToggle={() => handleToggleLock(GUIDED_LOCK_PATHS.disableBypassMode)}
                  />
                  <Switch
                    id="toggle-disable-bypass"
                    aria-label={t("agentPolicies.safety.disableBypassLabel")}
                    checked={guidedControls.disableBypassMode}
                    disabled={!canEdit}
                    onCheckedChange={(checked) => updateGuided({ disableBypassMode: checked })}
                  />
                </div>
              </div>

              <div className="flex items-center justify-between gap-4">
                <div className="space-y-0.5">
                  <Label htmlFor="toggle-managed-hooks-only">{t("agentPolicies.safety.managedHooksLabel")}</Label>
                  <p className="text-xs text-muted-foreground">{t("agentPolicies.safety.managedHooksHint")}</p>
                </div>
                <div className="flex items-center gap-2">
                  <LockToggleButton
                    locked={lockedKeys.includes(GUIDED_LOCK_PATHS.managedHooksOnly)}
                    disabled={!canEdit}
                    label={t("agentPolicies.safety.lockManagedHooks")}
                    lockedText={lockedText}
                    lockText={lockText}
                    onToggle={() => handleToggleLock(GUIDED_LOCK_PATHS.managedHooksOnly)}
                  />
                  <Switch
                    id="toggle-managed-hooks-only"
                    aria-label={t("agentPolicies.safety.managedHooksLabel")}
                    checked={guidedControls.allowManagedHooksOnly}
                    disabled={!canEdit}
                    onCheckedChange={(checked) => updateGuided({ allowManagedHooksOnly: checked })}
                  />
                </div>
              </div>

              <div className="space-y-1.5">
                <div className="flex items-center justify-between">
                  <Label htmlFor="input-denied-tools">{t("agentPolicies.safety.deniedToolsLabel")}</Label>
                  <LockToggleButton
                    locked={lockedKeys.includes(GUIDED_LOCK_PATHS.deniedTools)}
                    disabled={!canEdit}
                    label={t("agentPolicies.safety.lockDeniedTools")}
                    lockedText={lockedText}
                    lockText={lockText}
                    onToggle={() => handleToggleLock(GUIDED_LOCK_PATHS.deniedTools)}
                  />
                </div>
                <Textarea
                  id="input-denied-tools"
                  rows={3}
                  disabled={!canEdit}
                  placeholder={t("agentPolicies.safety.deniedToolsPlaceholder")}
                  value={guidedControls.deniedTools.join("\n")}
                  onChange={(e) => updateGuided({ deniedTools: parseLineList(e.target.value) })}
                />
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle className="text-base">{t("agentPolicies.spend.title")}</CardTitle>
              <CardDescription>{t("agentPolicies.spend.description")}</CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between">
                    <Label htmlFor="input-default-sonnet">{t("agentPolicies.spend.sonnetLabel")}</Label>
                    <LockToggleButton
                      locked={lockedKeys.includes(GUIDED_LOCK_PATHS.defaultSonnetModel)}
                      disabled={!canEdit}
                      label={t("agentPolicies.spend.lockSonnet")}
                      lockedText={lockedText}
                      lockText={lockText}
                      onToggle={() => handleToggleLock(GUIDED_LOCK_PATHS.defaultSonnetModel)}
                    />
                  </div>
                  <Input
                    id="input-default-sonnet"
                    disabled={!canEdit}
                    placeholder="claude-sonnet-4-6"
                    value={guidedControls.defaultSonnetModel}
                    onChange={(e) => updateGuided({ defaultSonnetModel: e.target.value })}
                  />
                </div>

                <div className="space-y-1.5">
                  <div className="flex items-center justify-between">
                    <Label htmlFor="input-default-opus">{t("agentPolicies.spend.opusLabel")}</Label>
                    <LockToggleButton
                      locked={lockedKeys.includes(GUIDED_LOCK_PATHS.defaultOpusModel)}
                      disabled={!canEdit}
                      label={t("agentPolicies.spend.lockOpus")}
                      lockedText={lockedText}
                      lockText={lockText}
                      onToggle={() => handleToggleLock(GUIDED_LOCK_PATHS.defaultOpusModel)}
                    />
                  </div>
                  <Input
                    id="input-default-opus"
                    disabled={!canEdit}
                    placeholder="claude-opus-4-6"
                    value={guidedControls.defaultOpusModel}
                    onChange={(e) => updateGuided({ defaultOpusModel: e.target.value })}
                  />
                </div>
              </div>

              <div className="space-y-1.5">
                <div className="flex items-center justify-between">
                  <Label htmlFor="input-enabled-plugins">{t("agentPolicies.spend.pluginsLabel")}</Label>
                  <LockToggleButton
                    locked={lockedKeys.includes(GUIDED_LOCK_PATHS.enabledPlugins)}
                    disabled={!canEdit}
                    label={t("agentPolicies.spend.lockPlugins")}
                    lockedText={lockedText}
                    lockText={lockText}
                    onToggle={() => handleToggleLock(GUIDED_LOCK_PATHS.enabledPlugins)}
                  />
                </div>
                <Textarea
                  id="input-enabled-plugins"
                  rows={2}
                  disabled={!canEdit}
                  placeholder={t("agentPolicies.spend.pluginsPlaceholder")}
                  value={guidedControls.enabledPlugins.join("\n")}
                  onChange={(e) => updateGuided({ enabledPlugins: parseLineList(e.target.value) })}
                />
              </div>
            </CardContent>
          </Card>
        </TabsContent>

        <TabsContent value="native" className="space-y-4 pt-3">
          <Card>
            <CardHeader>
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <CardTitle className="text-base">{t("agentPolicies.native.title")}</CardTitle>
                  <CardDescription>{t("agentPolicies.native.description")}</CardDescription>
                </div>
                <div className="flex gap-1.5">
                  <Button
                    type="button"
                    size="sm"
                    variant={activeHarness === "claude_code" ? "default" : "outline"}
                    onClick={() => setActiveHarness("claude_code")}
                  >
                    {t("agentPolicies.native.claudeCodeLabel")}
                  </Button>
                  <Button
                    type="button"
                    size="sm"
                    variant={activeHarness === "codex" ? "default" : "outline"}
                    onClick={() => setActiveHarness("codex")}
                  >
                    {t("agentPolicies.native.codexLabel")}
                  </Button>
                </div>
              </div>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="space-y-1.5">
                <Label htmlFor="native-harness-json">
                  {activeHarness === "claude_code"
                    ? t("agentPolicies.native.claudeJsonLabel")
                    : t("agentPolicies.native.codexJsonLabel")}
                </Label>
                <Textarea
                  id="native-harness-json"
                  rows={14}
                  disabled={!canEdit}
                  className="font-mono text-xs"
                  value={rawJsonText}
                  onChange={(e) => handleRawJsonChange(e.target.value)}
                />
                {rawJsonError && <p className="text-xs text-destructive">{rawJsonError}</p>}
              </div>

              <div className="space-y-1.5">
                <Label htmlFor="locked-keys-editor">{t("agentPolicies.native.lockedKeysLabel")}</Label>
                <Textarea
                  id="locked-keys-editor"
                  rows={4}
                  disabled={!canEdit}
                  className="font-mono text-xs"
                  placeholder={t("agentPolicies.native.lockedKeysPlaceholder")}
                  value={lockedKeys.join("\n")}
                  onChange={(e) => handleLockedKeysTextChange(e.target.value)}
                />
              </div>
            </CardContent>
          </Card>
        </TabsContent>

        <TabsContent value="effective" className="space-y-4 pt-3">
          <Card>
            <CardHeader>
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <CardTitle className="text-base">{t("agentPolicies.effective.title")}</CardTitle>
                  <CardDescription>{t("agentPolicies.effective.description")}</CardDescription>
                </div>
                <Button type="button" variant="outline" size="sm" onClick={() => setReloadNonce((n) => n + 1)}>
                  <RefreshCw className="mr-1.5 h-3.5 w-3.5" />
                  {t("agentPolicies.recompute")}
                </Button>
              </div>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-xs font-medium text-muted-foreground">{t("agentPolicies.effective.layersApplied")}</span>
                {effective && effective.layers_applied.length > 0 ? (
                  effective.layers_applied.map((layer) => (
                    <Badge key={layer} variant="secondary">
                      {layer}
                    </Badge>
                  ))
                ) : (
                  <span className="text-xs text-muted-foreground">{t("agentPolicies.effective.noPolicies")}</span>
                )}
              </div>

              {provenanceRows.length > 0 && (
                <Table>
                  <TableHeader>
                    <TableRow>
                      <TableHead>{t("agentPolicies.effective.colPath")}</TableHead>
                      <TableHead>{t("agentPolicies.effective.colValue")}</TableHead>
                      <TableHead>{t("agentPolicies.effective.colSetBy")}</TableHead>
                      <TableHead>{t("agentPolicies.effective.colLockedBy")}</TableHead>
                    </TableRow>
                  </TableHeader>
                  <TableBody>
                    {provenanceRows.map((row) => (
                      <TableRow key={row.path}>
                        <TableCell className="font-mono text-xs">{row.path}</TableCell>
                        <TableCell className="font-mono text-xs">{row.valuePreview}</TableCell>
                        <TableCell>
                          <Badge variant="outline">{row.setBy}</Badge>
                        </TableCell>
                        <TableCell>
                          {row.lockedBy ? (
                            <Badge variant="secondary" className="gap-1">
                              <Lock className="h-3 w-3" />
                              {row.lockedBy}
                            </Badge>
                          ) : (
                            <span className="text-xs text-muted-foreground">&mdash;</span>
                          )}
                        </TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              )}

              <div className="space-y-1.5">
                <Label>{t("agentPolicies.effective.mergedJsonLabel")}</Label>
                <pre className="max-h-80 overflow-auto rounded-md border bg-muted/40 p-3 font-mono text-xs">
                  {JSON.stringify(effective?.effective_config ?? {}, null, 2)}
                </pre>
              </div>
            </CardContent>
          </Card>
        </TabsContent>
      </Tabs>
    </div>
  );
}
