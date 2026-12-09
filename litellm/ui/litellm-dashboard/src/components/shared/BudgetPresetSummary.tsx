"use client";

import { useTranslation } from "react-i18next";

import { formatNumberWithCommas } from "@/utils/dataUtils";

import type { KeyBudgetPreset } from "./keyBudgetPreset";

export function BudgetPresetSummary({ preset }: { preset: KeyBudgetPreset }) {
  const { t } = useTranslation();
  const parts = [
    preset.maxBudget !== null
      ? t("shared.budgetPreset.maxBudget", { amount: formatNumberWithCommas(preset.maxBudget, 2) })
      : null,
    preset.budgetDuration ? t("shared.budgetPreset.resetsEvery", { duration: preset.budgetDuration }) : null,
    preset.rpmLimit !== null ? t("shared.budgetPreset.rpm", { limit: formatNumberWithCommas(preset.rpmLimit) }) : null,
    preset.tpmLimit !== null ? t("shared.budgetPreset.tpm", { limit: formatNumberWithCommas(preset.tpmLimit) }) : null,
  ].filter((part): part is string => part !== null);
  return <>{parts.length > 0 ? parts.join(", ") : t("shared.budgetPreset.noLimits")}</>;
}
