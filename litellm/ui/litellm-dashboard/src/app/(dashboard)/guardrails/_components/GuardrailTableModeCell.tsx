import { useState } from "react";
import { useTranslation } from "react-i18next";

import { Guardrail, GuardrailDefinitionLocation } from "@/components/guardrails/types";
import { StatusBadge } from "@/components/shared/table_cells";
import { $api } from "@/lib/http/api";
import { formatGuardrailMode } from "./guardrail_info_helpers";

function ShadowUsage({ guardrailId }: { guardrailId: string }) {
  const { t } = useTranslation();
  const { data, isError } = $api.useQuery(
    "get",
    "/guardrails/{guardrail_id}/shadow-usage",
    { params: { path: { guardrail_id: guardrailId } } },
    { refetchInterval: 15_000 },
  );
  if (!data) {
    return (
      <span className="text-xs text-muted-foreground">
        {t(isError ? "guardrails.table.shadow.unavailable" : "guardrails.table.shadow.loading")}
      </span>
    );
  }
  return (
    <span className="text-xs text-muted-foreground">
      {t("guardrails.table.shadow.usage", {
        wouldBlock: data.would_have_blocked.toLocaleString(),
        evaluated: data.requests_evaluated.toLocaleString(),
        blocked: data.blocked.toLocaleString(),
      })}
    </span>
  );
}

interface GuardrailTableModeCellProps {
  guardrail: Guardrail;
  onShadowModeChange?: (id: string, shadowMode: boolean) => Promise<void>;
}

export function GuardrailTableModeCell({ guardrail, onShadowModeChange }: GuardrailTableModeCellProps) {
  const { t } = useTranslation();
  const [saving, setSaving] = useState(false);
  const [failed, setFailed] = useState(false);
  const shadow = guardrail.litellm_params.shadow_mode === true;
  const stages = formatGuardrailMode(guardrail.litellm_params.mode);
  const loggingOnly = stages === "logging_only";
  const canEditMode = Boolean(
    onShadowModeChange && guardrail.guardrail_definition_location === GuardrailDefinitionLocation.DB && !loggingOnly,
  );

  const save = async (enabled: boolean) => {
    setSaving(true);
    setFailed(false);
    try {
      await onShadowModeChange?.(guardrail.guardrail_id, enabled);
    } catch {
      setFailed(true);
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="flex flex-col items-start gap-1.5">
      {canEditMode ? (
        <select
          aria-label={t("guardrails.table.shadow.modeFor", {
            name: guardrail.guardrail_name || guardrail.guardrail_id,
          })}
          className="rounded-md border bg-background px-2 py-1 text-xs"
          value={shadow ? "shadow" : "enforce"}
          disabled={saving}
          onChange={(event) => void save(event.currentTarget.value === "shadow")}
        >
          <option value="enforce">{t("guardrails.table.shadow.enforce")}</option>
          <option value="shadow">{t("guardrails.table.shadow.label")}</option>
        </select>
      ) : null}
      {!canEditMode && shadow && <StatusBadge tone="neutral" label={t("guardrails.table.shadow.label")} />}
      <span className="font-mono text-xs text-muted-foreground" title={stages || undefined}>
        {stages || "-"}
      </span>
      {shadow && onShadowModeChange && <ShadowUsage guardrailId={guardrail.guardrail_id} />}
      {failed && (
        <span role="alert" className="text-xs text-destructive">
          {t("guardrails.table.shadow.updateError")}
        </span>
      )}
    </div>
  );
}
