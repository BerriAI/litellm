"use client";

import type { ReactNode } from "react";
import { useTranslation } from "react-i18next";
import { buttonVariants } from "@/components/ui/button";
import {
  Combobox,
  ComboboxContent,
  ComboboxEmpty,
  ComboboxInput,
  ComboboxItem,
  ComboboxList,
  ComboboxTrigger,
} from "@/components/ui/combobox";
import { cn } from "@/lib/cva.config";
import { insightsFont } from "./font";

export interface FilterOption {
  value: string;
  label: string;
  icon?: ReactNode;
  note?: string;
  disabled?: boolean;
}

const MAX_ICONS = 3;

export function FilterMenu({
  label,
  options,
  selected,
  onChange,
  disabledReason,
}: {
  label: string;
  options: readonly FilterOption[];
  selected: readonly string[];
  onChange: (values: string[]) => void;
  disabledReason?: string;
}) {
  const { t } = useTranslation();
  const chosen = selected.map((value) => options.find((option) => option.value === value) ?? { value, label: value });
  const active = chosen.length > 0;
  const summary =
    chosen.length === 1 ? chosen[0].label : t("lensSpendInsights.filters.count", { count: chosen.length });
  const names = chosen.map((option) => option.label).join(", ");
  return (
    <Combobox
      multiple
      items={[...options]}
      value={chosen}
      onValueChange={(next: FilterOption[]) => onChange(next.map(({ value }) => value))}
      isItemEqualToValue={(a: FilterOption, b: FilterOption) => a.value === b.value}
      itemToStringLabel={(option: FilterOption) => option.label}
      disabled={disabledReason !== undefined}
    >
      <ComboboxTrigger
        title={disabledReason}
        aria-label={active ? t("lensSpendInsights.filters.activeLabel", { label, names }) : label}
        className={cn(
          buttonVariants({ variant: "outline" }),
          "max-w-60 px-3 font-normal",
          active &&
            "border-(--insight-accent) bg-[color-mix(in_oklab,var(--insight-accent)_7%,var(--background))] font-medium text-(--insight-accent) hover:text-(--insight-accent)/85",
        )}
      >
        {active ? (
          <span className="flex min-w-0 items-center gap-1.5">
            {chosen.slice(0, MAX_ICONS).map(
              (option) =>
                option.icon && (
                  <span key={option.value} aria-hidden="true" className="flex shrink-0">
                    {option.icon}
                  </span>
                ),
            )}
            <span className="truncate">{summary}</span>
            {chosen.length > 1 && <span className="sr-only">{label}</span>}
          </span>
        ) : (
          label
        )}
      </ComboboxTrigger>
      <ComboboxContent className={cn(insightsFont.className, "w-64 min-w-64")}>
        <ComboboxInput
          showTrigger={false}
          placeholder={t("lensSpendInsights.filters.search", { label: label.toLocaleLowerCase() })}
          aria-label={t("lensSpendInsights.filters.search", { label: label.toLocaleLowerCase() })}
        />
        <ComboboxEmpty>{t("lensSpendInsights.filters.noOptions")}</ComboboxEmpty>
        <ComboboxList className="max-h-96">
          {(option: FilterOption) => (
            <ComboboxItem key={option.value} value={option} disabled={option.disabled}>
              {option.icon && (
                <span aria-hidden="true" className="flex shrink-0">
                  {option.icon}
                </span>
              )}
              <span className="min-w-0">
                <span className="block truncate">{option.label}</span>
                {option.note && <span className="block text-xs text-muted-foreground">{option.note}</span>}
              </span>
            </ComboboxItem>
          )}
        </ComboboxList>
      </ComboboxContent>
    </Combobox>
  );
}
