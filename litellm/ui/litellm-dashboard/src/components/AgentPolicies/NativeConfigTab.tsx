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
  initialTeamId?: string | null;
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

function buildEffectiveParams(
  scopeType: AgentPolicyScopeType,
  normalizedScopeId: string,
  harness: AgentPolicyHarness,
  teams: readonly ScopeTeamOption[],
) {
  const teamOrg =
    scopeType === "team" ? teams.find((item) => item.team_id === normalizedScopeId)?.organization_id : undefined;
  return {
    org_id: scopeType === "org" ? normalizedScopeId : teamOrg ?? undefined,
    team_id: scopeType === "team" ? normalizedScopeId : undefined,
    user_id: scopeType === "user" ? normalizedScopeId : undefined,
    harness: harness === "claude_code" ? ("claude_code" as const) : undefined,
  };
}

type ScopeInputLabelKey =
  | "agentPolicies.scope.orgId"
  | "agentPolicies.scope.userId"
  | "agentPolicies.rules.teamIdLabel";

function getScopeInputLabelKey(scopeType: AgentPolicyScopeType): ScopeInputLabelKey {
  if (scopeType === "org") return "agentPolicies.scope.orgId";
  if (scopeType === "user") return "agentPolicies.scope.userId";
  return "agentPolicies.rules.teamIdLabel";
}

function EffectiveProvenanceCard({ effective }: { effective: EffectiveAgentPolicyResponse }) {
  const { t } = useTranslation();
  const provenanceRows = useMemo(
    () => buildProvenanceRows(effective.effective_config, effective.provenance),
    [effective],
  );
  return (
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
  );
}

interface ScopeSelectorsRowProps {
  scopeType: AgentPolicyScopeType;
  scopeId: string;
  harness: AgentPolicyHarness;
  teams: readonly ScopeTeamOption[];
  onScopeTypeChange: (value: AgentPolicyScopeType) => void;
  onScopeIdChange: (value: string) => void;
  onHarnessChange: (value: AgentPolicyHarness) => void;
}

function getScopeLabelKey(scopeType: AgentPolicyScopeType) {
  if (scopeType === "org") return "agentPolicies.scope.org" as const;
  if (scopeType === "team") return "agentPolicies.scope.team" as const;
  if (scopeType === "user") return "agentPolicies.scope.user" as const;
  return "agentPolicies.scope.global" as const;
}

function formatSelectedTeamLabel(teams: readonly ScopeTeamOption[], teamId: string): string | undefined {
  if (!teamId) return undefined;
  const match = teams.find((team) => team.team_id === teamId);
  return match?.team_alias || match?.team_id || teamId;
}

function ScopeSelectorsRow({
  scopeType,
  scopeId,
  harness,
  teams,
  onScopeTypeChange,
  onScopeIdChange,
  onHarnessChange,
}: ScopeSelectorsRowProps) {
  const { t } = useTranslation();
  const scopeInputLabel = t(getScopeInputLabelKey(scopeType));
  const isManualTeam = scopeType === "team" && teams.length === 0;
  const showManualScopeInput = scopeType === "org" || scopeType === "user" || isManualTeam;

  return (
    <div className="flex flex-wrap items-end gap-3">
      <div className="space-y-1">
        <Label className="text-xs">{t("agentPolicies.rules.scopeLabel")}</Label>
        <Select value={scopeType} onValueChange={(v) => onScopeTypeChange(v as AgentPolicyScopeType)}>
          <SelectTrigger className="h-9 w-36">
            <SelectValue>{t(getScopeLabelKey(scopeType))}</SelectValue>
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
          <Select value={scopeId} onValueChange={(v) => onScopeIdChange(v ?? "")}>
            <SelectTrigger className="h-9 w-64">
              <SelectValue placeholder={t("agentPolicies.scope.selectTeam")}>
                {formatSelectedTeamLabel(teams, scopeId)}
              </SelectValue>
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

      {showManualScopeInput && (
        <div className="space-y-1">
          <Label className="text-xs">{scopeInputLabel}</Label>
          <Input
            value={scopeId}
            onChange={(e) => onScopeIdChange(e.target.value)}
            placeholder={t("agentPolicies.scope.enterScopePlaceholder", { scope: scopeType })}
            className="h-9 w-64 font-mono text-xs"
          />
        </div>
      )}

      <div className="space-y-1">
        <Label className="text-xs">{t("agentPolicies.rules.harnessLabel")}</Label>
        <Select value={harness} onValueChange={(v) => onHarnessChange(v as AgentPolicyHarness)}>
          <SelectTrigger className="h-9 w-40">
            <SelectValue>
              {harness === "codex" ? t("agentPolicies.native.codexLabel") : t("agentPolicies.native.claudeCodeLabel")}
            </SelectValue>
          </SelectTrigger>
          <SelectContent>
            <SelectItem value="claude_code">{t("agentPolicies.native.claudeCodeLabel")}</SelectItem>
            <SelectItem value="codex">{t("agentPolicies.native.codexLabel")}</SelectItem>
          </SelectContent>
        </Select>
      </div>
    </div>
  );
}

interface EffectivePreviewOpts {
  accessToken: string | null;
  scopeType: AgentPolicyScopeType;
  normalizedScopeId: string;
  harness: AgentPolicyHarness;
  updatedAt: string | null | undefined;
  teams: readonly ScopeTeamOption[];
}

function useEffectivePreview({
  accessToken,
  scopeType,
  normalizedScopeId,
  harness,
  updatedAt,
  teams,
}: EffectivePreviewOpts) {
  const [effective, setEffective] = useState<EffectiveAgentPolicyResponse | null>(null);
  const [loadingEffective, setLoadingEffective] = useState<boolean>(false);

  const loadEffective = async () => {
    if (!accessToken || (scopeType !== "global" && !normalizedScopeId)) return;
    setLoadingEffective(true);
    try {
      const params = buildEffectiveParams(scopeType, normalizedScopeId, harness, teams);
      const res = await fetchEffectiveAgentPolicy(accessToken, params);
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
    const params = buildEffectiveParams(scopeType, normalizedScopeId, harness, teams);
    fetchEffectiveAgentPolicy(accessToken, params)
      .then((res) => {
        if (!cancelled) setEffective(res);
      })
      .catch(() => {
        if (!cancelled) setEffective(null);
      });
    return () => {
      cancelled = true;
    };
  }, [accessToken, scopeType, normalizedScopeId, harness, updatedAt, teams]);

  return { effective, loadingEffective, loadEffective };
}

interface ScopeDraft {
  key: string;
  rawJsonByHarness: Partial<Record<AgentPolicyHarness, string>>;
  lockedText?: string;
}

function resolveScopeDraftValues(
  storedPolicy: StoredAgentPolicy | null,
  harness: AgentPolicyHarness,
  activeDraft: ScopeDraft | null,
): { rawJson: string; lockedText: string } {
  const section = storedPolicy ? getHarnessSection(storedPolicy.config, harness) : {};
  const defaultRawJson = JSON.stringify(section, null, 2);
  const defaultLockedText = (storedPolicy?.locked_keys ?? []).join("\n");
  return {
    rawJson: activeDraft?.rawJsonByHarness[harness] ?? defaultRawJson,
    lockedText: activeDraft?.lockedText ?? defaultLockedText,
  };
}

export default function NativeConfigTab({
  accessToken,
  policies,
  teams,
  initialTeamId,
  canEdit,
  saving,
  onSaveScope,
  onDeleteScope,
}: NativeConfigTabProps) {
  const { t } = useTranslation();
  const [scopeType, setScopeType] = useState<AgentPolicyScopeType>(initialTeamId ? "team" : "global");
  const [scopeId, setScopeId] = useState<string>(initialTeamId ?? "");
  const [harness, setHarness] = useState<AgentPolicyHarness>("claude_code");

  const normalizedScopeId = scopeType === "global" ? "" : scopeId.trim();
  const storedPolicy = useMemo(
    () => policies.find((p) => p.scope_type === scopeType && p.scope_id === normalizedScopeId) ?? null,
    [policies, scopeType, normalizedScopeId],
  );

  const scopeKey = `${scopeType}:${normalizedScopeId}:${storedPolicy?.updated_at ?? ""}`;
  const [draftOverride, setDraftOverride] = useState<ScopeDraft | null>(null);
  const activeDraft = draftOverride?.key === scopeKey ? draftOverride : null;
  const { rawJson, lockedText } = useMemo(
    () => resolveScopeDraftValues(storedPolicy, harness, activeDraft),
    [storedPolicy, harness, activeDraft],
  );

  const [jsonError, setJsonError] = useState<string | null>(null);
  const previewOpts: EffectivePreviewOpts = {
    accessToken,
    scopeType,
    normalizedScopeId,
    harness,
    updatedAt: storedPolicy?.updated_at,
    teams,
  };
  const { effective, loadingEffective, loadEffective } = useEffectivePreview(previewOpts);

  const handleSave = async () => {
    const editedEntries: Array<[AgentPolicyHarness, string]> = Object.entries(
      activeDraft?.rawJsonByHarness ?? {},
    ).filter((entry): entry is [AgentPolicyHarness, string] => typeof entry[1] === "string");
    if (!editedEntries.some(([entryHarness]) => entryHarness === harness)) {
      editedEntries.push([harness, rawJson]);
    }

    let nextConfig: Record<string, unknown> = storedPolicy?.config ?? {};
    for (const [entryHarness, entryText] of editedEntries) {
      const parsed = parseHarnessJsonInput(entryText);
      if (parsed.error || !parsed.value) {
        setJsonError(`${entryHarness}: ${parsed.error ?? t("agentPolicies.fixJsonError")}`);
        return;
      }
      nextConfig = setHarnessSection(nextConfig, entryHarness, parsed.value);
    }

    setJsonError(null);
    const lockedKeys = parseLineList(lockedText);
    await onSaveScope(scopeType, normalizedScopeId, nextConfig, lockedKeys);
  };

  const scopeMissing = scopeType !== "global" && !normalizedScopeId;
  const inputsDisabled = !canEdit || scopeMissing;
  const saveDisabled = inputsDisabled || saving;
  const jsonFieldLabel =
    harness === "claude_code" ? t("agentPolicies.native.claudeJsonLabel") : t("agentPolicies.native.codexJsonLabel");
  const saveLabel = saving ? t("agentPolicies.saving") : t("agentPolicies.rules.saveNative");

  const handleRawJsonChange = (nextText: string) => {
    setDraftOverride({
      key: scopeKey,
      rawJsonByHarness: {
        ...(activeDraft?.rawJsonByHarness ?? {}),
        [harness]: nextText,
      },
      lockedText: activeDraft?.lockedText,
    });
    setJsonError(null);
  };

  const handleLockedTextChange = (nextText: string) => {
    setDraftOverride({
      key: scopeKey,
      rawJsonByHarness: activeDraft?.rawJsonByHarness ?? {},
      lockedText: nextText,
    });
  };

  return (
    <div className="space-y-4">
      <Card>
        <CardHeader className="pb-3">
          <CardTitle className="text-base">{t("agentPolicies.native.title")}</CardTitle>
          <CardDescription>{t("agentPolicies.native.description")}</CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <ScopeSelectorsRow
            scopeType={scopeType}
            scopeId={scopeId}
            harness={harness}
            teams={teams}
            onScopeTypeChange={(next) => {
              setScopeType(next);
              setScopeId("");
            }}
            onScopeIdChange={setScopeId}
            onHarnessChange={setHarness}
          />

          <div className="grid gap-4 lg:grid-cols-3">
            <div className="space-y-1.5 lg:col-span-2">
              <Label className="text-xs">{jsonFieldLabel}</Label>
              <Textarea
                rows={12}
                value={rawJson}
                onChange={(e) => handleRawJsonChange(e.target.value)}
                className="font-mono text-xs"
                disabled={inputsDisabled}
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
                onChange={(e) => handleLockedTextChange(e.target.value)}
                placeholder={t("agentPolicies.native.lockedKeysPlaceholder")}
                className="font-mono text-xs"
                disabled={inputsDisabled}
              />
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Button type="button" size="sm" onClick={handleSave} disabled={saveDisabled}>
                <Save className="mr-1.5 h-3.5 w-3.5" />
                {saveLabel}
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

      {effective && <EffectiveProvenanceCard effective={effective} />}
    </div>
  );
}
