"use client";

import React, { useMemo, useState } from "react";
import { Eye, Lock, Plus } from "lucide-react";
import { useTranslation } from "react-i18next";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";

import type { EffectiveAgentPolicyResponse } from "./agentPolicyApi";
import {
  extractRuleValue,
  formatExceptionLine,
  formatRuleHeadline,
  type PolicyRuleId,
  type PolicyRuleSummary,
  type ScopeTeamOption,
} from "./agentPolicyRules";
import PolicyRuleEditor, { type RuleEditorSavePayload } from "./PolicyRuleEditor";

export interface PolicyRuleListProps {
  summaries: readonly PolicyRuleSummary[];
  teams: readonly ScopeTeamOption[];
  viewAsTeamId: string | null;
  onViewAsTeamChange: (teamId: string | null) => void;
  effectiveForTeam: EffectiveAgentPolicyResponse | null;
  loadingEffective: boolean;
  canEdit: boolean;
  saving: boolean;
  hasCustomJson: boolean;
  onOpenNativeConfig: () => void;
  onSaveRule: (payload: RuleEditorSavePayload) => Promise<void>;
}

function provenanceBadgeLabel(
  effective: EffectiveAgentPolicyResponse,
  lockPath: string,
): { text: string; locked: boolean } | null {
  const entry = effective.provenance[lockPath];
  if (!entry) return null;
  const locked = Boolean(entry.locked_by);
  if (locked) return { text: `Locked by ${entry.locked_by}`, locked: true };
  if (entry.set_by === "team") return { text: "Team exception", locked: false };
  if (entry.set_by === "org") return { text: "Org exception", locked: false };
  return { text: `Inherited from ${entry.set_by}`, locked: false };
}

export default function PolicyRuleList({
  summaries,
  teams,
  viewAsTeamId,
  onViewAsTeamChange,
  effectiveForTeam,
  loadingEffective,
  canEdit,
  saving,
  hasCustomJson,
  onOpenNativeConfig,
  onSaveRule,
}: PolicyRuleListProps) {
  const { t } = useTranslation();
  const [editingRuleId, setEditingRuleId] = useState<PolicyRuleId | null>(null);
  const [revealedOptionalIds, setRevealedOptionalIds] = useState<PolicyRuleId[]>([]);

  const visibleSummaries = useMemo(
    () => summaries.filter((s) => s.rule.core || s.hasAnyConfig || revealedOptionalIds.includes(s.rule.id)),
    [summaries, revealedOptionalIds],
  );

  const hiddenOptional = useMemo(
    () => summaries.filter((s) => !s.rule.core && !s.hasAnyConfig && !revealedOptionalIds.includes(s.rule.id)),
    [summaries, revealedOptionalIds],
  );

  const selectedTeamLabel = useMemo(() => {
    if (!viewAsTeamId) return "";
    const found = teams.find((team) => team.team_id === viewAsTeamId);
    return found?.team_alias || viewAsTeamId;
  }, [teams, viewAsTeamId]);

  const handleSave = async (payload: RuleEditorSavePayload) => {
    await onSaveRule(payload);
    setEditingRuleId(null);
  };

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <Eye className="h-4 w-4 text-muted-foreground" />
          <span className="text-xs font-medium text-muted-foreground">{t("agentPolicies.rules.viewAs")}</span>
          <Select
            value={viewAsTeamId ?? "__everyone__"}
            onValueChange={(v) => onViewAsTeamChange(v === "__everyone__" ? null : v)}
          >
            <SelectTrigger className="h-8 w-56 text-xs" aria-label={t("agentPolicies.rules.viewAsLabel")}>
              <SelectValue>
                {viewAsTeamId
                  ? teams.find((team) => team.team_id === viewAsTeamId)?.team_alias || viewAsTeamId
                  : t("agentPolicies.rules.everyoneOption")}
              </SelectValue>
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="__everyone__">{t("agentPolicies.rules.everyoneOption")}</SelectItem>
              {teams.map((team) => (
                <SelectItem key={team.team_id} value={team.team_id}>
                  {team.team_alias || team.team_id}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          {viewAsTeamId && loadingEffective && (
            <span className="text-xs text-muted-foreground">{t("agentPolicies.rules.resolving")}</span>
          )}
        </div>

        {hasCustomJson && (
          <Button type="button" size="sm" variant="ghost" className="text-xs" onClick={onOpenNativeConfig}>
            {t("agentPolicies.rules.customKeysLink")}
          </Button>
        )}
      </div>

      {viewAsTeamId && effectiveForTeam && (
        <div className="rounded-md border bg-muted/30 px-3 py-2 text-xs text-muted-foreground">
          {t("agentPolicies.rules.effectiveBanner", {
            team: selectedTeamLabel,
            layers: effectiveForTeam.layers_applied.join(" → ") || t("agentPolicies.rules.noLayers"),
            revision: t("agentPolicies.lockedCount", { count: effectiveForTeam.locked_keys.length }),
          })}
        </div>
      )}

      <div className="divide-y rounded-lg border bg-card">
        {visibleSummaries.map((summary) => {
          const { rule } = summary;
          const isEditing = editingRuleId === rule.id;

          const displayValue =
            viewAsTeamId && effectiveForTeam
              ? extractRuleValue(effectiveForTeam.effective_config, rule.id)
              : summary.globalValue;
          const headline = formatRuleHeadline(rule.id, displayValue);
          const teamProv =
            viewAsTeamId && effectiveForTeam ? provenanceBadgeLabel(effectiveForTeam, rule.lockPath) : null;

          return (
            <div key={rule.id} className="px-4 py-3.5">
              <div className="flex items-start justify-between gap-4">
                <div className="min-w-0 space-y-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-sm font-medium text-foreground">{headline}</span>
                    {!viewAsTeamId && summary.globalLocked && (
                      <Badge variant="outline" className="gap-1 text-[11px] font-normal">
                        <Lock className="h-3 w-3" />
                        {t("agentPolicies.locked")}
                      </Badge>
                    )}
                    {teamProv && (
                      <Badge
                        variant={teamProv.locked ? "outline" : "secondary"}
                        className="gap-1 text-[11px] font-normal"
                      >
                        {teamProv.locked && <Lock className="h-3 w-3" />}
                        {teamProv.text}
                      </Badge>
                    )}
                  </div>

                  {!viewAsTeamId && summary.exceptions.length > 0 && (
                    <div className="space-y-0.5 text-xs text-muted-foreground">
                      {summary.exceptions.map((exc) => (
                        <p key={`${exc.scopeType}:${exc.scopeId}`}>{formatExceptionLine(rule, exc)}</p>
                      ))}
                    </div>
                  )}
                </div>

                {!viewAsTeamId && (
                  <Button
                    type="button"
                    size="sm"
                    variant="ghost"
                    className="shrink-0 text-xs"
                    onClick={() => setEditingRuleId(isEditing ? null : rule.id)}
                  >
                    {isEditing ? t("agentPolicies.rules.close") : t("agentPolicies.rules.edit")}
                  </Button>
                )}
              </div>

              {isEditing && (
                <PolicyRuleEditor
                  summary={summary}
                  teams={teams}
                  canEdit={canEdit}
                  saving={saving}
                  onSave={handleSave}
                  onCancel={() => setEditingRuleId(null)}
                />
              )}
            </div>
          );
        })}
      </div>

      {!viewAsTeamId && hiddenOptional.length > 0 && (
        <div>
          <DropdownMenu>
            <DropdownMenuTrigger
              render={
                <Button type="button" size="sm" variant="outline">
                  <Plus className="mr-1.5 h-3.5 w-3.5" />
                  {t("agentPolicies.rules.addPolicy")}
                </Button>
              }
            />
            <DropdownMenuContent align="start">
              {hiddenOptional.map((item) => (
                <DropdownMenuItem
                  key={item.rule.id}
                  onClick={() => {
                    setRevealedOptionalIds((prev) => [...prev, item.rule.id]);
                    setEditingRuleId(item.rule.id);
                  }}
                >
                  {item.rule.title}
                </DropdownMenuItem>
              ))}
            </DropdownMenuContent>
          </DropdownMenu>
        </div>
      )}
    </div>
  );
}
