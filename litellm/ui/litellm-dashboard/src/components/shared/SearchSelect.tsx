"use client";

import React, { useState } from "react";
import {
  Combobox,
  ComboboxContent,
  ComboboxEmpty,
  ComboboxInput,
  ComboboxItem,
  ComboboxList,
} from "@/components/ui/combobox";
import { InputGroupAddon } from "@/components/ui/input-group";
import i18n from "@/i18n/i18n";

export interface SearchSelectOption {
  label: string;
  value: string;
  /** Optional muted second line (e.g. an id); also matched when searching. */
  sublabel?: string;
  /** Optional leading glyph (e.g. a provider logo); not matched when searching. */
  icon?: React.ReactNode;
}

interface CustomValue {
  hint: string;
  accepts: (typed: string) => boolean;
}

interface SearchSelectProps {
  options: SearchSelectOption[];
  value?: string | null;
  onValueChange: (value: string | null) => void;
  placeholder?: string;
  emptyText?: string;
  disabled?: boolean;
  className?: string;
  inputId?: string;
  allowClear?: boolean;
  customValue?: CustomValue;
  inputValue?: string;
  onInputChange?: (typed: string) => void;
  reservedValues?: readonly string[];
  "aria-label"?: string;
  "aria-invalid"?: boolean;
  "aria-describedby"?: string;
  "aria-required"?: boolean;
  onBlur?: React.FocusEventHandler<HTMLInputElement>;
  ref?: React.Ref<HTMLInputElement>;
  id?: string;
}

const matchesQuery = (option: SearchSelectOption, query: string): boolean => {
  const q = query.trim().toLowerCase();
  if (!q) return true;
  return option.label.toLowerCase().includes(q) || (option.sublabel?.toLowerCase().includes(q) ?? false);
};

const SelectedOptionIcon = ({ option }: { option: SearchSelectOption | null }) => {
  if (!option?.icon) return null;
  return <InputGroupAddon align="inline-start">{option.icon}</InputGroupAddon>;
};

export function SearchSelect({
  options,
  value,
  onValueChange,
  placeholder = i18n.t("shared.searchSelect.placeholder"),
  emptyText = i18n.t("shared.searchSelect.empty"),
  disabled = false,
  className,
  inputId,
  allowClear = true,
  customValue,
  inputValue,
  onInputChange,
  reservedValues = [],
  "aria-label": ariaLabel,
  "aria-invalid": ariaInvalid,
  "aria-describedby": ariaDescribedBy,
  "aria-required": ariaRequired,
  onBlur,
  ref,
  id,
}: SearchSelectProps) {
  const [query, setQuery] = useState("");
  const selected =
    value == null || value === "" ? null : options.find((option) => option.value === value) ?? { label: value, value };
  const known =
    selected !== null && !options.some((option) => option.value === selected.value) ? [selected, ...options] : options;
  const typed = query.trim();
  const isNewValue = typed !== "" && !reservedValues.includes(typed) && !known.some((option) => option.value === typed);
  const items =
    customValue !== undefined && isNewValue && customValue.accepts(typed)
      ? [...known, { label: typed, value: typed, sublabel: customValue.hint }]
      : known;

  return (
    <Combobox
      items={items}
      value={selected}
      inputValue={inputValue}
      onValueChange={(item: SearchSelectOption | null, details) => {
        if (onInputChange && details.reason === "escape-key") return;
        onValueChange(item?.value ?? null);
      }}
      isItemEqualToValue={(a: SearchSelectOption, b: SearchSelectOption) => a.value === b.value}
      itemToStringLabel={(item: SearchSelectOption) => item.label}
      filter={matchesQuery}
      onInputValueChange={(text, details) => {
        setQuery(text);
        if (details.reason === "input-change") onInputChange?.(text);
      }}
      disabled={disabled}
    >
      <ComboboxInput
        ref={ref}
        id={id ?? inputId}
        aria-label={ariaLabel}
        aria-invalid={ariaInvalid}
        aria-describedby={ariaDescribedBy}
        aria-required={ariaRequired}
        onBlur={onBlur}
        placeholder={placeholder}
        showClear={allowClear && value != null && value !== ""}
        className={`h-8 w-full text-sm ${className ?? ""}`}
      >
        <SelectedOptionIcon option={selected} />
      </ComboboxInput>
      <ComboboxContent side="bottom" collisionAvoidance={{ side: "shift", align: "shift", fallbackAxisSide: "none" }}>
        <ComboboxEmpty>{emptyText}</ComboboxEmpty>
        <ComboboxList>
          {(item: SearchSelectOption) => (
            <ComboboxItem key={item.value} value={item}>
              {item.icon}
              <span className="flex min-w-0 flex-col">
                <span className="truncate">{item.label}</span>
                {item.sublabel != null && item.sublabel !== "" && (
                  <span className="truncate text-xs text-muted-foreground">{item.sublabel}</span>
                )}
              </span>
            </ComboboxItem>
          )}
        </ComboboxList>
      </ComboboxContent>
    </Combobox>
  );
}
