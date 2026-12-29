"use client";

import React, { useEffect, useMemo, useState } from "react";
import { Lock, RefreshCw, Save, Trash2 } from "lucide-react";
import { useTranslation } from "react-i18next";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Textarea } from "@/components/ui/textarea";

import {
  fetchEffectiveAgentPolicy,
  type AgentPolicyHarness,
  type AgentPolicyScopeType,
  type EffectiveAgentPolicyResponse,
  type StoredAgentPolicy,
} from "./agentPolicyApi";
import {
  buildProvenanceRows,
  getHarnessSection,
  parseHarnessJsonInput,
  parseLineList,
  setHarnessSection,
} from "./agentPolicyHelpers";
import type { ScopeTeamOption } from "./agentPolicyRules";

export interface NativeConfigTabProps {
  accessToken: string | null;
  policies: readonly StoredAgentPolicy[];
  teams: readonly ScopeTeamOption[];
  canEdit: boolean;
  saving: boolean;
  onSaveScope: (
    scopeType: AgentPolicyScopeType,
    scopeId: string,
    config: Record<string, unknown>,
    lockedKeys: string[],
  ) => Promise<void>;
  onDeleteScope: (scopeType: AgentPolicyScopeType, scopeId: string) => Promise<void>;
}

export default function NativeConfigTab({
  accessToken,
  policies,
  teams,
  canEdit,
  saving,
  onSaveScope,
  onDeleteScope,
}: NativeConfigTabProps) {
  const { t } = useTranslation();
  const [scopeType, setScopeType] = useState<AgentPolicyScopeType>("global");
  const [scopeId, setScopeId] = useState<string>("");
  const [harness, setHarness] = useState<AgentPolicyHarness>("claude_code");

  const normalizedScopeId = scopeType === "global" ? "" : scopeId.trim();
  const storedPolicy = useMemo(
    () => policies.find((p) => p.scope_type === scopeType && p.scope_id === normalizedScopeId) ?? null,
    [policies, scopeType, normalizedScopeId],
  );

  const draftKey = `${scopeType}:${normalizedScopeId}:${harness}:${storedPolicy?.updated_at ?? ""}`;
  const defaultRawJson = useMemo(() => {
    const section = storedPolicy ? getHarnessSection(storedPolicy.config, harness) : {};
    return JSON.stringify(section, null, 2);
  }, [storedPolicy, harness]);
  const defaultLockedText = useMemo(() => (storedPolicy?.locked_keys ?? []).join("\n"), [storedPolicy]);

  const [draftOverride, setDraftOverride] = useState<{
    key: string;
    rawJson: string;
    lockedText: string;
  } | null>(null);
  const rawJson = draftOverride?.key === draftKey ? draftOverride.rawJson : defaultRawJson;
  const lockedText = draftOverride?.key === draftKey ? draftOverride.lockedText : defaultLockedText;

  const [jsonError, setJsonError] = useState<string | null>(null);
  const [effective, setEffective] = useState<EffectiveAgentPolicyResponse | null>(null);
  const [loadingEffective, setLoadingEffective] = useState<boolean>(false);

  const fetchEffective = async () => {
    if (!accessToken) return null;
    if (scopeType !== "global" && !normalizedScopeId) return null;
    const teamOrg =
      scopeType === "team" ? teams.find((item) => item.team_id === normalizedScopeId)?.organization_id : undefined;
    return fetchEffectiveAgentPolicy(accessToken, {
      org_id: scopeType === "org" ? normalizedScopeId : teamOrg ?? undefined,
      team_id: scopeType === "team" ? normalizedScopeId : undefined,
      user_id: scopeType === "user" ? normalizedScopeId : undefined,
      harness: harness === "claude_code" ? "claude_code" : undefined,
    });
  };

  const loadEffective = async () => {
    setLoadingEffective(true);
    try {
      const res = await fetchEffective();
      setEffective(res);
    } catch {
      setEffective(null);
    } finally {
      setLoadingEffective(false);
    }
  };

  useEffect(() => {
    if (!accessToken || (scopeType !== "global" && !normalizedScopeId)) return;
    let cancelled = false;
    const teamOrg =
      scopeType === "team" ? teams.find((item) => item.team_id === normalizedScopeId)?.organization_id : undefined;
    fetchEffectiveAgentPolicy(accessToken, {
      org_id: scopeType === "org" ? normalizedScopeId : teamOrg ?? undefined,
      team_id: scopeType === "team" ? normalizedScopeId : undefined,
      user_id: scopeType === "user" ? normalizedScopeId : undefined,
      harness: harness === "claude_code" ? "claude_code" : undefined,
    })
      .then((res) => {
        if (!cancelled) setEffective(res);
      })
      .catch(() => {
        if (!cancelled) setEffective(null);
      });
    return () => {
      cancelled = true;
    };
  }, [accessToken, scopeType, normalizedScopeId, harness, storedPolicy?.updated_at, teams]);

  const handleSave = async () => {
    const parsed = parseHarnessJsonInput(rawJson);
    if (parsed.error || !parsed.value) {
      setJsonError(parsed.error ?? t("agentPolicies.fixJsonError"));
      return;
    }
    setJsonError(null);
    const baseConfig = storedPolicy?.config ?? {};
    const nextConfig = setHarnessSection(baseConfig, harness, parsed.value);
    const lockedKeys = parseLineList(lockedText);
    await onSaveScope(scopeType, normalizedScopeId, nextConfig, lockedKeys);
  };

  const provenanceRows = useMemo(
    () => (effective ? buildProvenanceRows(effective.effective_config, effective.provenance) : []),
    [effective],
  );

  const scopeMissing = scopeType !== "global" && !normalizedScopeId;
  let scopeInputLabel = t("agentPolicies.rules.teamIdLabel");
  if (scopeType === "org") scopeInputLabel = t("agentPolicies.scope.orgId");
  else if (scopeType === "user") scopeInputLabel = t("agentPolicies.scope.userId");

  return (
    <div className="space-y-4">
      <Card>
        <CardHeader className="pb-3">
          <CardTitle className="text-base">{t("agentPolicies.native.title")}</CardTitle>
          <CardDescription>{t("agentPolicies.native.description")}</CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="flex flex-wrap items-end gap-3">
            <div className="space-y-1">
              <Label className="text-xs">{t("agentPolicies.rules.scopeLabel")}</Label>
              <Select
                value={scopeType}
                onValueChange={(v) => {
                  setScopeType(v as AgentPolicyScopeType);
                  setScopeId("");
                }}
              >
                <SelectTrigger className="h-9 w-36">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="global">{t("agentPolicies.scope.global")}</SelectItem>
                  <SelectItem value="org">{t("agentPolicies.scope.org")}</SelectItem>
                  <SelectItem value="team">{t("agentPolicies.scope.team")}</SelectItem>
                  <SelectItem value="user">{t("agentPolicies.scope.user")}</SelectItem>
                </SelectContent>
              </Select>
            </div>

            {scopeType === "team" && teams.length > 0 && (
              <div className="space-y-1">
                <Label className="text-xs">{t("agentPolicies.scope.team")}</Label>
                <Select value={scopeId} onValueChange={(v) => setScopeId(v ?? "")}>
                  <SelectTrigger className="h-9 w-64">
                    <SelectValue placeholder={t("agentPolicies.scope.selectTeam")} />
                  </SelectTrigger>
                  <SelectContent>
                    {teams.map((team) => (
                      <SelectItem key={team.team_id} value={team.team_id}>
                        {team.team_alias || team.team_id}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
            )}

            {((scopeType === "team" && teams.length === 0) || scopeType === "org" || scopeType === "user") && (
              <div className="space-y-1">
                <Label className="text-xs">{scopeInputLabel}</Label>
                <Input
                  value={scopeId}
                  onChange={(e) => setScopeId(e.target.value)}
                  placeholder={t("agentPolicies.scope.enterScopePlaceholder", { scope: scopeType })}
                  className="h-9 w-64 font-mono text-xs"
                />
              </div>
            )}

            <div className="space-y-1">
              <Label className="text-xs">{t("agentPolicies.rules.harnessLabel")}</Label>
              <Select value={harness} onValueChange={(v) => setHarness(v as AgentPolicyHarness)}>
                <SelectTrigger className="h-9 w-40">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="claude_code">{t("agentPolicies.native.claudeCodeLabel")}</SelectItem>
                  <SelectItem value="codex">{t("agentPolicies.native.codexLabel")}</SelectItem>
                </SelectContent>
              </Select>
            </div>
          </div>

          <div className="grid gap-4 lg:grid-cols-3">
            <div className="space-y-1.5 lg:col-span-2">
              <Label className="text-xs">
                {harness === "claude_code"
                  ? t("agentPolicies.native.claudeJsonLabel")
                  : t("agentPolicies.native.codexJsonLabel")}
              </Label>
              <Textarea
                rows={12}
                value={rawJson}
                onChange={(e) => {
                  setDraftOverride({ key: draftKey, rawJson: e.target.value, lockedText });
                  setJsonError(null);
                }}
                className="font-mono text-xs"
                disabled={!canEdit || scopeMissing}
              />
              {jsonError && <p className="text-xs text-destructive">{jsonError}</p>}
            </div>

            <div className="space-y-1.5">
              <Label className="flex items-center gap-1 text-xs">
                <Lock className="h-3 w-3" />
                {t("agentPolicies.native.lockedKeysLabel")}
              </Label>
              <Textarea
                rows={12}
                value={lockedText}
                onChange={(e) => setDraftOverride({ key: draftKey, rawJson, lockedText: e.target.value })}
                placeholder={t("agentPolicies.native.lockedKeysPlaceholder")}
                className="font-mono text-xs"
                disabled={!canEdit || scopeMissing}
              />
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Button type="button" size="sm" onClick={handleSave} disabled={!canEdit || saving || scopeMissing}>
                <Save className="mr-1.5 h-3.5 w-3.5" />
                {saving ? t("agentPolicies.saving") : t("agentPolicies.rules.saveNative")}
              </Button>
              {storedPolicy && (
                <Button
                  type="button"
                  size="sm"
                  variant="outline"
                  onClick={() => onDeleteScope(scopeType, normalizedScopeId)}
                  disabled={!canEdit || saving}
                >
                  <Trash2 className="mr-1.5 h-3.5 w-3.5" />
                  {t("agentPolicies.rules.deleteScope")}
                </Button>
              )}
            </div>
            <Button type="button" size="sm" variant="ghost" onClick={loadEffective} disabled={loadingEffective}>
              <RefreshCw className="mr-1.5 h-3.5 w-3.5" />
              {t("agentPolicies.rules.refreshPreview")}
            </Button>
          </div>
        </CardContent>
      </Card>

      {effective && (
        <Card>
          <CardHeader className="pb-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <CardTitle className="text-sm">{t("agentPolicies.effective.title")}</CardTitle>
              <div className="flex items-center gap-2 text-xs text-muted-foreground">
                <span>
                  {t("agentPolicies.effective.layersApplied")}{" "}
                  {effective.layers_applied.join(" → ") || t("agentPolicies.rules.noLayers")}
                </span>
                <Badge variant="outline" className="font-mono text-[11px]">
                  {t("agentPolicies.lockedCount", { count: effective.locked_keys.length })}
                </Badge>
              </div>
            </div>
          </CardHeader>
          <CardContent className="space-y-3">
            {provenanceRows.length > 0 && (
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead className="text-xs">{t("agentPolicies.effective.colPath")}</TableHead>
                    <TableHead className="text-xs">{t("agentPolicies.effective.colSetBy")}</TableHead>
                    <TableHead className="text-xs">{t("agentPolicies.effective.colLockedBy")}</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {provenanceRows.map((row) => (
                    <TableRow key={row.path}>
                      <TableCell className="font-mono text-xs">{row.path}</TableCell>
                      <TableCell className="text-xs">{row.setBy}</TableCell>
                      <TableCell className="text-xs">{row.lockedBy ?? t("agentPolicies.rules.emptyDash")}</TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            )}
            <pre className="max-h-64 overflow-auto rounded-md border bg-muted/40 p-3 font-mono text-xs">
              {JSON.stringify(effective.effective_config, null, 2)}
            </pre>
          </CardContent>
        </Card>
      )}
    </div>
  );
}
