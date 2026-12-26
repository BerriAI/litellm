"use client";

import React from "react";
import { useTranslation } from "react-i18next";

import { useBudgetOptions } from "@/app/(dashboard)/hooks/budgets/useBudgetOptions";
import { SearchSelect, type SearchSelectOption } from "@/components/shared/SearchSelect";

import { budgetSublabel } from "./EndUserBudgetSelect";

interface KeyBudgetPresetSelectProps {
  readonly id?: string;
  readonly accessToken: string | null;
  readonly value: string | null;
  readonly onChange: (next: string | null) => void;
}

export const KeyBudgetPresetSelect: React.FC<KeyBudgetPresetSelectProps> = ({ id, accessToken, value, onChange }) => {
  const { t } = useTranslation();
  const { data: budgets } = useBudgetOptions(accessToken);
  const options: SearchSelectOption[] = (budgets ?? []).map((budget) => ({
    label: budget.budget_id,
    value: budget.budget_id,
    sublabel: budgetSublabel(budget, t),
  }));

  return (
    <SearchSelect
      inputId={id}
      aria-label={t("keyTeamHelpers.keyBudgetPresetSelect.ariaLabel")}
      placeholder={t("keyTeamHelpers.keyBudgetPresetSelect.placeholder")}
      emptyText={t("keyTeamHelpers.keyBudgetPresetSelect.empty")}
      options={options}
      value={value}
      onValueChange={onChange}
      allowClear={false}
    />
  );
};
