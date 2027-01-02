"use client";

import React, { useState } from "react";
import { Download, FileJson, Plus } from "lucide-react";
import { useTranslation } from "react-i18next";

import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Textarea } from "@/components/ui/textarea";

import { parseHarnessJsonInput } from "./agentPolicyHelpers";

const SAMPLE_CLAUDE_JSON =
  '{\n  "allowManagedMcpServersOnly": true,\n  "permissions": { "disableBypassPermissionsMode": "disable" }\n}';

export interface ImportEmptyStateProps {
  hasLegacyGlobal: boolean;
  canEdit: boolean;
  saving: boolean;
  onImportLegacyGlobal: () => Promise<void>;
  onImportJson: (claudeConfig: Record<string, unknown>) => Promise<void>;
  onStartFromScratch: () => void;
}

export default function ImportEmptyState({
  hasLegacyGlobal,
  canEdit,
  saving,
  onImportLegacyGlobal,
  onImportJson,
  onStartFromScratch,
}: ImportEmptyStateProps) {
  const { t } = useTranslation();
  const [showPaste, setShowPaste] = useState(false);
  const [rawJson, setRawJson] = useState("");
  const [error, setError] = useState<string | null>(null);

  const handlePasteImport = async () => {
    const parsed = parseHarnessJsonInput(rawJson);
    if (parsed.error || !parsed.value || Object.keys(parsed.value).length === 0) {
      setError(parsed.error ?? t("agentPolicies.import.invalidJson"));
      return;
    }
    setError(null);
    await onImportJson(parsed.value);
  };

  return (
    <Card className="border-dashed">
      <CardHeader>
        <CardTitle className="text-base">{t("agentPolicies.import.title")}</CardTitle>
        <CardDescription>{t("agentPolicies.import.description")}</CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        <div className="flex flex-wrap items-center gap-2">
          {hasLegacyGlobal && (
            <Button type="button" onClick={onImportLegacyGlobal} disabled={!canEdit || saving}>
              <Download className="mr-1.5 h-4 w-4" />
              {t("agentPolicies.import.importLegacy")}
            </Button>
          )}
          <Button
            type="button"
            variant={hasLegacyGlobal ? "outline" : "default"}
            onClick={() => setShowPaste((prev) => !prev)}
            disabled={!canEdit || saving}
          >
            <FileJson className="mr-1.5 h-4 w-4" />
            {t("agentPolicies.import.importJson")}
          </Button>
          <Button type="button" variant="ghost" onClick={onStartFromScratch}>
            <Plus className="mr-1.5 h-4 w-4" />
            {t("agentPolicies.import.startFromScratch")}
          </Button>
        </div>

        {showPaste && (
          <div className="space-y-2 rounded-md border bg-muted/30 p-3">
            <Textarea
              rows={7}
              value={rawJson}
              onChange={(e) => {
                setRawJson(e.target.value);
                setError(null);
              }}
              placeholder={SAMPLE_CLAUDE_JSON}
              className="font-mono text-xs"
            />
            {error && <p className="text-xs text-destructive">{error}</p>}
            <div className="flex items-center gap-2">
              <Button type="button" size="sm" onClick={handlePasteImport} disabled={!canEdit || saving}>
                {t("agentPolicies.import.importAsDefault")}
              </Button>
              <Button type="button" size="sm" variant="ghost" onClick={() => setShowPaste(false)}>
                {t("agentPolicies.import.cancel")}
              </Button>
            </div>
          </div>
        )}
      </CardContent>
    </Card>
  );
}
