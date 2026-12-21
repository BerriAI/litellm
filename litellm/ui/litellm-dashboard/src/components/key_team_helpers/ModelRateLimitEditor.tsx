import { CircleMinus, Plus } from "lucide-react";
import React from "react";
import { useTranslation } from "react-i18next";

import { SearchSelect } from "@/components/shared/SearchSelect";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";

export interface ModelRateLimitEntry {
  id: string;
  model: string | null;
  tpm_limit: number | null;
  rpm_limit: number | null;
}

export interface ModelRateLimits {
  model_tpm_limit: Record<string, number>;
  model_rpm_limit: Record<string, number>;
}

let nextRowId = 0;
const newRowId = (): string => `model-limit-row-${nextRowId++}`;

const limitMap = (rows: readonly ModelRateLimitEntry[], field: "tpm_limit" | "rpm_limit"): Record<string, number> =>
  Object.fromEntries(
    rows.flatMap((row) => {
      const limit = row[field];
      return row.model && typeof limit === "number" ? [[row.model, limit] as const] : [];
    }),
  );

export const modelRowsToLimits = (rows: readonly ModelRateLimitEntry[]): ModelRateLimits => ({
  model_tpm_limit: limitMap(rows, "tpm_limit"),
  model_rpm_limit: limitMap(rows, "rpm_limit"),
});

const sameLimitMap = (left: Record<string, number>, right: Record<string, number>): boolean =>
  Object.keys(left).length === Object.keys(right).length &&
  Object.entries(left).every(([model, limit]) => right[model] === limit);

export const sameModelLimits = (left: ModelRateLimits, right: ModelRateLimits): boolean =>
  sameLimitMap(left.model_tpm_limit, right.model_tpm_limit) &&
  sameLimitMap(left.model_rpm_limit, right.model_rpm_limit);

const numberEntries = (raw: unknown): ReadonlyMap<string, number> =>
  new Map(
    raw && typeof raw === "object"
      ? Object.entries(raw).filter((entry): entry is [string, number] => typeof entry[1] === "number")
      : [],
  );

export const modelLimitsToRows = (modelTpmLimit?: unknown, modelRpmLimit?: unknown): ModelRateLimitEntry[] => {
  const tpm = numberEntries(modelTpmLimit);
  const rpm = numberEntries(modelRpmLimit);
  return [...new Set([...tpm.keys(), ...rpm.keys()])].map((model) => ({
    id: newRowId(),
    model,
    tpm_limit: tpm.get(model) ?? null,
    rpm_limit: rpm.get(model) ?? null,
  }));
};

const MODEL_SENTINELS: ReadonlySet<string> = new Set(["all-proxy-models", "all-team-models", "no-default-models"]);

export const perModelLimitOptions = (models: readonly string[]): string[] =>
  models.filter((model) => !MODEL_SENTINELS.has(model) && !model.endsWith("*"));

interface ModelRateLimitEditorProps {
  value: ModelRateLimitEntry[];
  onChange: (value: ModelRateLimitEntry[]) => void;
  availableModels: readonly string[];
}

const typedLimit = (event: React.ChangeEvent<HTMLInputElement>): number | null =>
  event.target.value === "" ? null : Number(event.target.value);

export function ModelRateLimitEditor({ value, onChange, availableModels }: ModelRateLimitEditorProps) {
  const { t } = useTranslation();

  const updateRow = (id: string, patch: Partial<ModelRateLimitEntry>) =>
    onChange(value.map((row) => (row.id === id ? { ...row, ...patch } : row)));

  const usedModels = new Set(value.flatMap((row) => (row.model ? [row.model] : [])));

  return (
    <div>
      {value.map((row) => (
        <div key={row.id} className="mb-2 flex items-center gap-2">
          <div className="min-w-60 flex-1">
            <SearchSelect
              aria-label={t("keyTeamHelpers.modelRateLimitEditor.model")}
              options={[...new Set([...(row.model ? [row.model] : []), ...availableModels])]
                .filter((model) => model === row.model || !usedModels.has(model))
                .map((model) => ({ label: model, value: model }))}
              value={row.model}
              onValueChange={(model) => updateRow(row.id, { model })}
              placeholder={t("keyTeamHelpers.modelRateLimitEditor.modelPlaceholder")}
            />
          </div>
          <Input
            aria-label={t("keyTeamHelpers.modelRateLimitEditor.tpmLimit")}
            type="number"
            min={0}
            step={1}
            className="w-32"
            value={row.tpm_limit ?? ""}
            onChange={(event) => updateRow(row.id, { tpm_limit: typedLimit(event) })}
            placeholder={t("keyTeamHelpers.modelRateLimitEditor.tpmPlaceholder")}
          />
          <Input
            aria-label={t("keyTeamHelpers.modelRateLimitEditor.rpmLimit")}
            type="number"
            min={0}
            step={1}
            className="w-32"
            value={row.rpm_limit ?? ""}
            onChange={(event) => updateRow(row.id, { rpm_limit: typedLimit(event) })}
            placeholder={t("keyTeamHelpers.modelRateLimitEditor.rpmPlaceholder")}
          />
          <Button
            type="button"
            variant="ghost"
            size="icon"
            aria-label={t("keyTeamHelpers.modelRateLimitEditor.removeModelLimit")}
            className="text-destructive"
            onClick={() => onChange(value.filter((other) => other.id !== row.id))}
          >
            <CircleMinus className="size-4" />
          </Button>
        </div>
      ))}
      <Button
        type="button"
        variant="outline"
        size="sm"
        onClick={() => onChange([...value, { id: newRowId(), model: null, tpm_limit: null, rpm_limit: null }])}
      >
        <Plus className="size-3" />
        {t("keyTeamHelpers.modelRateLimitEditor.addModelLimit")}
      </Button>
    </div>
  );
}
