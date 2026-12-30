"use client";

import React, { useState } from "react";
import { Lock, Plus, Trash2 } from "lucide-react";
import { useTranslation } from "react-i18next";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { Textarea } from "@/components/ui/textarea";

import { parseLineList } from "./agentPolicyHelpers";
import {
  formatExceptionLine,
  resolveScopeLabel,
  type PolicyRuleDefinition,
  type PolicyRuleException,
  type PolicyRuleSummary,
  type PolicyRuleValue,
  type ScopeTeamOption,
} from "./agentPolicyRules";

export interface RuleEditorSavePayload {
  rule: PolicyRuleDefinition;
  globalValue: PolicyRuleValue;
  globalLocked: boolean;
  exceptions: PolicyRuleException[];
  removedExceptions: PolicyRuleException[];
}

export interface PolicyRuleEditorProps {
  summary: PolicyRuleSummary;
  teams: readonly ScopeTeamOption[];
  canEdit: boolean;
  saving: boolean;
  onSave: (payload: RuleEditorSavePayload) => Promise<void>;
  onCancel: () => void;
}

function defaultExceptionValue(rule: PolicyRuleDefinition, globalValue: PolicyRuleValue): PolicyRuleValue {
  if (rule.kind === "boolean") return globalValue === true ? false : true;
  if (rule.kind === "list") return [];
  if (rule.kind === "enum") return rule.enumOptions?.[1]?.value ?? "default";
  return "";
}

function ValueControl({
  rule,
  value,
  disabled,
  onChange,
  controlId,
}: {
  rule: PolicyRuleDefinition;
  value: PolicyRuleValue;
  disabled: boolean;
  onChange: (next: PolicyRuleValue) => void;
  controlId: string;
}) {
  const { t } = useTranslation();

  if (rule.kind === "boolean") {
    return (
      <div className="flex items-center gap-2">
        <Switch
          id={controlId}
          checked={value === true}
          onCheckedChange={(checked) => onChange(checked)}
          disabled={disabled}
        />
        <Label htmlFor={controlId} className="text-sm font-normal">
          {value === true ? t("agentPolicies.rules.enabled") : t("agentPolicies.rules.disabled")}
        </Label>
      </div>
    );
  }

  if (rule.kind === "enum") {
    const strVal = typeof value === "string" ? value : "";
    const enumOptions = rule.enumOptions ?? [];
    const selectedLabel = enumOptions.find((opt) => (opt.value || "__unset__") === (strVal || "__unset__"))?.label;
    return (
      <Select
        value={strVal || "__unset__"}
        onValueChange={(next) => onChange(!next || next === "__unset__" ? undefined : next)}
        disabled={disabled}
      >
        <SelectTrigger className="max-w-sm">
          <SelectValue>{selectedLabel}</SelectValue>
        </SelectTrigger>
        <SelectContent>
          {enumOptions.map((opt) => (
            <SelectItem key={opt.value || "__unset__"} value={opt.value || "__unset__"}>
              {opt.label}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
    );
  }

  if (rule.kind === "list") {
    const text = listValueToText(value);
    return (
      <Textarea
        rows={3}
        value={text}
        onChange={(e) => onChange(e.target.value)}
        placeholder={rule.placeholder}
        className="font-mono text-xs"
        disabled={disabled}
      />
    );
  }

  return (
    <Input
      value={typeof value === "string" ? value : ""}
      onChange={(e) => onChange(e.target.value || undefined)}
      placeholder={rule.placeholder}
      className="max-w-sm font-mono text-xs"
      disabled={disabled}
    />
  );
}

function listValueToText(value: PolicyRuleValue): string {
  if (typeof value === "string") return value;
  if (Array.isArray(value)) return value.join("\n");
  return "";
}

function normalizeValueForSave(rule: PolicyRuleDefinition, value: PolicyRuleValue): PolicyRuleValue {
  if (rule.kind === "list") {
    let parsed: string[] = [];
    if (typeof value === "string") parsed = parseLineList(value);
    else if (Array.isArray(value)) parsed = value;
    return parsed.length > 0 ? parsed : undefined;
  }
  return value;
}

function formatTeamOptionLabel(teams: readonly ScopeTeamOption[], teamId: string): string {
  const match = teams.find((team) => team.team_id === teamId);
  return match?.team_alias || match?.team_id || teamId;
}

export default function PolicyRuleEditor({ summary, teams, canEdit, saving, onSave, onCancel }: PolicyRuleEditorProps) {
  const { t } = useTranslation();
  const { rule } = summary;
  const [globalValue, setGlobalValue] = useState<PolicyRuleValue>(() =>
    rule.kind === "list" && Array.isArray(summary.globalValue) ? summary.globalValue.join("\n") : summary.globalValue,
  );
  const [globalLocked, setGlobalLocked] = useState<boolean>(summary.globalLocked);
  const [exceptions, setExceptions] = useState<PolicyRuleException[]>(summary.exceptions);
  const [removedExceptions, setRemovedExceptions] = useState<PolicyRuleException[]>([]);

  const [addingScopeType, setAddingScopeType] = useState<"team" | "org">("team");
  const [addingScopeId, setAddingScopeId] = useState<string>("");
  const [addingValue, setAddingValue] = useState<PolicyRuleValue>(() =>
    rule.kind === "list" ? "" : defaultExceptionValue(rule, summary.globalValue),
  );

  const handleAddException = () => {
    const scopeId = addingScopeId.trim();
    if (!scopeId) return;
    const normalizedAdding = normalizeValueForSave(rule, addingValue);
    if (rule.kind === "list" && (!Array.isArray(normalizedAdding) || normalizedAdding.length === 0)) return;
    const isScalarKind = rule.kind === "string" || rule.kind === "enum";
    const hasScalarText = Boolean(normalizedAdding && String(normalizedAdding).trim());
    if (isScalarKind && !hasScalarText) {
      return;
    }

    const label = resolveScopeLabel(addingScopeType, scopeId, teams);
    const nextExc: PolicyRuleException = {
      scopeType: addingScopeType,
      scopeId,
      label,
      value: normalizedAdding,
      locked: false,
    };
    setExceptions((prev) => [
      ...prev.filter((item) => !(item.scopeType === addingScopeType && item.scopeId === scopeId)),
      nextExc,
    ]);
    setRemovedExceptions((prev) =>
      prev.filter((item) => !(item.scopeType === addingScopeType && item.scopeId === scopeId)),
    );
    setAddingScopeId("");
    setAddingValue(rule.kind === "list" ? "" : defaultExceptionValue(rule, globalValue));
  };

  const handleRemoveException = (target: PolicyRuleException) => {
    setExceptions((prev) =>
      prev.filter((item) => !(item.scopeType === target.scopeType && item.scopeId === target.scopeId)),
    );
    if (summary.exceptions.some((item) => item.scopeType === target.scopeType && item.scopeId === target.scopeId)) {
      setRemovedExceptions((prev) => [...prev, target]);
    }
  };

  const globalControlId = `global-${rule.id}-switch`;
  const excControlId = `exc-${rule.id}-switch`;

  return (
    <div className="mt-3 space-y-4 rounded-md border bg-muted/20 p-4">
      <div className="space-y-2">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <Label className="text-xs font-medium uppercase tracking-wide text-muted-foreground">
            {t("agentPolicies.rules.defaultForEveryone")}
          </Label>
          <div className="flex items-center gap-2">
            <Switch
              id={`lock-${rule.id}`}
              checked={globalLocked}
              onCheckedChange={setGlobalLocked}
              disabled={!canEdit}
            />
            <Label htmlFor={`lock-${rule.id}`} className="flex items-center gap-1 text-xs font-normal">
              <Lock className="h-3 w-3" />
              {t("agentPolicies.rules.lockForTeams")}
            </Label>
          </div>
        </div>
        <ValueControl
          rule={rule}
          value={globalValue}
          disabled={!canEdit}
          onChange={setGlobalValue}
          controlId={globalControlId}
        />
      </div>

      <div className="space-y-2 border-t pt-3">
        <Label className="text-xs font-medium uppercase tracking-wide text-muted-foreground">
          {rule.additive ? t("agentPolicies.rules.additiveTitle") : t("agentPolicies.rules.exceptionsTitle")}
        </Label>
        {rule.additive && <p className="text-xs text-muted-foreground">{t("agentPolicies.rules.additiveHint")}</p>}

        {exceptions.length > 0 && (
          <ul className="space-y-1.5">
            {exceptions.map((exc) => (
              <li
                key={`${exc.scopeType}:${exc.scopeId}`}
                className="flex items-center justify-between gap-2 rounded border bg-background px-2.5 py-1.5 text-xs"
              >
                <span>{formatExceptionLine(rule, exc)}</span>
                {canEdit && (
                  <Button
                    type="button"
                    size="icon"
                    variant="ghost"
                    className="h-6 w-6"
                    aria-label={t("agentPolicies.rules.removeException", { label: exc.label })}
                    onClick={() => handleRemoveException(exc)}
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </Button>
                )}
              </li>
            ))}
          </ul>
        )}

        {canEdit && !globalLocked && (
          <div className="space-y-2 rounded border bg-background p-2.5">
            <div className="flex flex-wrap items-center gap-2">
              <Select
                value={addingScopeType}
                onValueChange={(v) => {
                  setAddingScopeType(v as "team" | "org");
                  setAddingScopeId("");
                }}
              >
                <SelectTrigger className="w-28">
                  <SelectValue>
                    {addingScopeType === "team" ? t("agentPolicies.scope.team") : t("agentPolicies.scope.org")}
                  </SelectValue>
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="team">{t("agentPolicies.scope.team")}</SelectItem>
                  <SelectItem value="org">{t("agentPolicies.scope.org")}</SelectItem>
                </SelectContent>
              </Select>

              {addingScopeType === "team" && teams.length > 0 ? (
                <Select value={addingScopeId} onValueChange={(v) => setAddingScopeId(v ?? "")}>
                  <SelectTrigger className="w-56">
                    <SelectValue placeholder={t("agentPolicies.scope.selectTeam")}>
                      {addingScopeId ? formatTeamOptionLabel(teams, addingScopeId) : undefined}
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
              ) : (
                <Input
                  value={addingScopeId}
                  onChange={(e) => setAddingScopeId(e.target.value)}
                  placeholder={t("agentPolicies.scope.enterScopePlaceholder", { scope: addingScopeType })}
                  className="w-56 text-xs"
                />
              )}

              <Button type="button" size="sm" variant="outline" onClick={handleAddException}>
                <Plus className="mr-1 h-3.5 w-3.5" />
                {t("agentPolicies.rules.addException")}
              </Button>
            </div>
            <ValueControl
              rule={rule}
              value={addingValue}
              disabled={!canEdit}
              onChange={setAddingValue}
              controlId={excControlId}
            />
          </div>
        )}
        {globalLocked && !rule.additive && (
          <p className="text-xs text-muted-foreground">{t("agentPolicies.rules.lockedHint")}</p>
        )}
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2 border-t pt-3">
        <div className="flex items-center gap-1.5 text-xs text-muted-foreground">
          <span>{t("agentPolicies.rules.appliesTo")}</span>
          {rule.harnesses.map((h) => (
            <Badge key={h} variant="secondary" className="text-[11px] font-normal">
              {h}
            </Badge>
          ))}
        </div>
        <div className="flex items-center gap-2">
          <Button type="button" size="sm" variant="ghost" onClick={onCancel} disabled={saving}>
            {t("agentPolicies.rules.cancel")}
          </Button>
          <Button
            type="button"
            size="sm"
            disabled={!canEdit || saving}
            onClick={() => {
              const savePayload: RuleEditorSavePayload = {
                rule,
                globalValue: normalizeValueForSave(rule, globalValue),
                globalLocked,
                exceptions,
                removedExceptions,
              };
              onSave(savePayload);
            }}
          >
            {saving ? t("agentPolicies.saving") : t("agentPolicies.rules.saveRule")}
          </Button>
        </div>
      </div>
    </div>
  );
}
