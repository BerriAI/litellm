"use client";

import React from "react";
import { useTranslation } from "react-i18next";
import { Lock, LockOpen, RefreshCw } from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Switch } from "@/components/ui/switch";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Textarea } from "@/components/ui/textarea";

import type { AgentPolicyHarness, AgentPolicyScopeType, EffectiveAgentPolicyResponse } from "./agentPolicyApi";
import { GUIDED_LOCK_PATHS, parseLineList, type GuidedClaudeControls, type ProvenanceRow } from "./agentPolicyHelpers";
import FleetStatusPanel from "./FleetStatusPanel";

export type TextFieldKey = "allowedMcp" | "deniedTools" | "enabledPlugins" | "lockedKeys";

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

export interface AgentPolicyTabsProps {
  accessToken: string | null;
  scopeType: AgentPolicyScopeType;
  scopeId: string;
  reloadNonce: number;
  activeTab: string;
  onTabChange: (next: string) => void;
  activeHarness: AgentPolicyHarness;
  onHarnessChange: (next: AgentPolicyHarness) => void;
  controlsEditable: boolean;
  guidedControls: GuidedClaudeControls;
  lockedKeys: readonly string[];
  allowedMcpValue: string;
  deniedToolsValue: string;
  enabledPluginsValue: string;
  lockedKeysValue: string;
  rawJsonText: string;
  rawJsonError: string | null;
  effective: EffectiveAgentPolicyResponse | null;
  provenanceRows: readonly ProvenanceRow[];
  onUpdateGuided: (patch: Partial<GuidedClaudeControls>, textField?: [TextFieldKey, string]) => void;
  onToggleLock: (path: string) => void;
  onRawJsonChange: (text: string) => void;
  onLockedKeysTextChange: (text: string) => void;
  onRefresh: () => void;
}

export default function AgentPolicyTabs(props: AgentPolicyTabsProps) {
  const { t } = useTranslation();
  const {
    accessToken,
    scopeType,
    scopeId,
    reloadNonce,
    activeTab,
    onTabChange,
    activeHarness,
    onHarnessChange,
    controlsEditable,
    guidedControls,
    lockedKeys,
    allowedMcpValue,
    deniedToolsValue,
    enabledPluginsValue,
    lockedKeysValue,
    rawJsonText,
    rawJsonError,
    effective,
    provenanceRows,
    onUpdateGuided,
    onToggleLock,
    onRawJsonChange,
    onLockedKeysTextChange,
    onRefresh,
  } = props;

  const lockedText = t("agentPolicies.locked");
  const lockText = t("agentPolicies.lock");

  return (
    <Tabs value={activeTab} onValueChange={onTabChange}>
      <TabsList>
        <TabsTrigger value="guided">{t("agentPolicies.tabs.guided")}</TabsTrigger>
        <TabsTrigger value="native">{t("agentPolicies.tabs.native")}</TabsTrigger>
        <TabsTrigger value="effective">{t("agentPolicies.tabs.effective")}</TabsTrigger>
        <TabsTrigger value="fleet">{t("agentPolicies.tabs.fleet")}</TabsTrigger>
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
                  disabled={!controlsEditable}
                  label={t("agentPolicies.mcp.lockManagedOnly")}
                  lockedText={lockedText}
                  lockText={lockText}
                  onToggle={() => onToggleLock(GUIDED_LOCK_PATHS.mcpManagedOnly)}
                />
                <Switch
                  id="toggle-block-local-mcps"
                  aria-label={t("agentPolicies.mcp.blockLocalLabel")}
                  checked={guidedControls.blockLocalMcps}
                  disabled={!controlsEditable}
                  onCheckedChange={(checked) => onUpdateGuided({ blockLocalMcps: checked })}
                />
              </div>
            </div>

            <div className="space-y-1.5">
              <div className="flex items-center justify-between">
                <Label htmlFor="input-allowed-mcp-servers">{t("agentPolicies.mcp.allowedLabel")}</Label>
                <LockToggleButton
                  locked={lockedKeys.includes(GUIDED_LOCK_PATHS.mcpAllowlist)}
                  disabled={!controlsEditable}
                  label={t("agentPolicies.mcp.lockAllowed")}
                  lockedText={lockedText}
                  lockText={lockText}
                  onToggle={() => onToggleLock(GUIDED_LOCK_PATHS.mcpAllowlist)}
                />
              </div>
              <Textarea
                id="input-allowed-mcp-servers"
                rows={2}
                disabled={!controlsEditable}
                placeholder={t("agentPolicies.mcp.allowedPlaceholder")}
                value={allowedMcpValue}
                onChange={(e) =>
                  onUpdateGuided({ allowedMcpGatewayServers: parseLineList(e.target.value) }, [
                    "allowedMcp",
                    e.target.value,
                  ])
                }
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
                  disabled={!controlsEditable}
                  label={t("agentPolicies.safety.lockDisableBypass")}
                  lockedText={lockedText}
                  lockText={lockText}
                  onToggle={() => onToggleLock(GUIDED_LOCK_PATHS.disableBypassMode)}
                />
                <Switch
                  id="toggle-disable-bypass"
                  aria-label={t("agentPolicies.safety.disableBypassLabel")}
                  checked={guidedControls.disableBypassMode}
                  disabled={!controlsEditable}
                  onCheckedChange={(checked) => onUpdateGuided({ disableBypassMode: checked })}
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
                  disabled={!controlsEditable}
                  label={t("agentPolicies.safety.lockManagedHooks")}
                  lockedText={lockedText}
                  lockText={lockText}
                  onToggle={() => onToggleLock(GUIDED_LOCK_PATHS.managedHooksOnly)}
                />
                <Switch
                  id="toggle-managed-hooks-only"
                  aria-label={t("agentPolicies.safety.managedHooksLabel")}
                  checked={guidedControls.allowManagedHooksOnly}
                  disabled={!controlsEditable}
                  onCheckedChange={(checked) => onUpdateGuided({ allowManagedHooksOnly: checked })}
                />
              </div>
            </div>

            <div className="space-y-1.5">
              <div className="flex items-center justify-between">
                <Label htmlFor="input-denied-tools">{t("agentPolicies.safety.deniedToolsLabel")}</Label>
                <LockToggleButton
                  locked={lockedKeys.includes(GUIDED_LOCK_PATHS.deniedTools)}
                  disabled={!controlsEditable}
                  label={t("agentPolicies.safety.lockDeniedTools")}
                  lockedText={lockedText}
                  lockText={lockText}
                  onToggle={() => onToggleLock(GUIDED_LOCK_PATHS.deniedTools)}
                />
              </div>
              <Textarea
                id="input-denied-tools"
                rows={3}
                disabled={!controlsEditable}
                placeholder={t("agentPolicies.safety.deniedToolsPlaceholder")}
                value={deniedToolsValue}
                onChange={(e) =>
                  onUpdateGuided({ deniedTools: parseLineList(e.target.value) }, ["deniedTools", e.target.value])
                }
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
                    disabled={!controlsEditable}
                    label={t("agentPolicies.spend.lockSonnet")}
                    lockedText={lockedText}
                    lockText={lockText}
                    onToggle={() => onToggleLock(GUIDED_LOCK_PATHS.defaultSonnetModel)}
                  />
                </div>
                <Input
                  id="input-default-sonnet"
                  disabled={!controlsEditable}
                  placeholder="claude-sonnet-4-6"
                  value={guidedControls.defaultSonnetModel}
                  onChange={(e) => onUpdateGuided({ defaultSonnetModel: e.target.value })}
                />
              </div>

              <div className="space-y-1.5">
                <div className="flex items-center justify-between">
                  <Label htmlFor="input-default-opus">{t("agentPolicies.spend.opusLabel")}</Label>
                  <LockToggleButton
                    locked={lockedKeys.includes(GUIDED_LOCK_PATHS.defaultOpusModel)}
                    disabled={!controlsEditable}
                    label={t("agentPolicies.spend.lockOpus")}
                    lockedText={lockedText}
                    lockText={lockText}
                    onToggle={() => onToggleLock(GUIDED_LOCK_PATHS.defaultOpusModel)}
                  />
                </div>
                <Input
                  id="input-default-opus"
                  disabled={!controlsEditable}
                  placeholder="claude-opus-4-6"
                  value={guidedControls.defaultOpusModel}
                  onChange={(e) => onUpdateGuided({ defaultOpusModel: e.target.value })}
                />
              </div>
            </div>

            <div className="space-y-1.5">
              <div className="flex items-center justify-between">
                <Label htmlFor="input-enabled-plugins">{t("agentPolicies.spend.pluginsLabel")}</Label>
                <LockToggleButton
                  locked={lockedKeys.includes(GUIDED_LOCK_PATHS.enabledPlugins)}
                  disabled={!controlsEditable}
                  label={t("agentPolicies.spend.lockPlugins")}
                  lockedText={lockedText}
                  lockText={lockText}
                  onToggle={() => onToggleLock(GUIDED_LOCK_PATHS.enabledPlugins)}
                />
              </div>
              <Textarea
                id="input-enabled-plugins"
                rows={2}
                disabled={!controlsEditable}
                placeholder={t("agentPolicies.spend.pluginsPlaceholder")}
                value={enabledPluginsValue}
                onChange={(e) =>
                  onUpdateGuided({ enabledPlugins: parseLineList(e.target.value) }, ["enabledPlugins", e.target.value])
                }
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
                  onClick={() => onHarnessChange("claude_code")}
                >
                  {t("agentPolicies.native.claudeCodeLabel")}
                </Button>
                <Button
                  type="button"
                  size="sm"
                  variant={activeHarness === "codex" ? "default" : "outline"}
                  onClick={() => onHarnessChange("codex")}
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
                disabled={!controlsEditable}
                className="font-mono text-xs"
                value={rawJsonText}
                onChange={(e) => onRawJsonChange(e.target.value)}
              />
              {rawJsonError && <p className="text-xs text-destructive">{rawJsonError}</p>}
            </div>

            <div className="space-y-1.5">
              <Label htmlFor="locked-keys-editor">{t("agentPolicies.native.lockedKeysLabel")}</Label>
              <Textarea
                id="locked-keys-editor"
                rows={4}
                disabled={!controlsEditable}
                className="font-mono text-xs"
                placeholder={t("agentPolicies.native.lockedKeysPlaceholder")}
                value={lockedKeysValue}
                onChange={(e) => onLockedKeysTextChange(e.target.value)}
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
              <Button type="button" variant="outline" size="sm" onClick={onRefresh}>
                <RefreshCw className="mr-1.5 h-3.5 w-3.5" />
                {t("agentPolicies.recompute")}
              </Button>
            </div>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-xs font-medium text-muted-foreground">
                {t("agentPolicies.effective.layersApplied")}
              </span>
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

      <TabsContent value="fleet" className="space-y-4 pt-3">
        <FleetStatusPanel
          accessToken={accessToken}
          scopeType={scopeType}
          scopeId={scopeId}
          reloadNonce={reloadNonce}
          onRefresh={onRefresh}
        />
      </TabsContent>
    </Tabs>
  );
}
