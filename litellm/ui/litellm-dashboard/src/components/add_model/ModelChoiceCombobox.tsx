"use client";

import React from "react";
import { useTranslation } from "react-i18next";
import {
  Combobox,
  ComboboxContent,
  ComboboxEmpty,
  ComboboxInput,
  ComboboxItem,
  ComboboxList,
} from "@/components/ui/combobox";

export interface ModelChoice {
  value: string;
  label: string;
}

interface ModelChoiceComboboxProps {
  id: string;
  value: string | null;
  onChange: (value: string | null) => void;
  onBlur?: React.FocusEventHandler<HTMLInputElement>;
  choices: ModelChoice[];
  placeholder: string;
  ariaInvalid: true | undefined;
  ariaDescribedBy: string | undefined;
  ariaRequired?: true | undefined;
}

const ModelChoiceCombobox = React.forwardRef<HTMLInputElement, ModelChoiceComboboxProps>(
  ({ id, value, onChange, onBlur, choices, placeholder, ariaInvalid, ariaDescribedBy, ariaRequired }, ref) => {
    const { t } = useTranslation();
    const selected = value ? choices.find((choice) => choice.value === value) ?? { value, label: value } : null;

    return (
      <Combobox
        items={choices}
        value={selected}
        onValueChange={(choice: ModelChoice | null) => onChange(choice?.value ?? null)}
        itemToStringLabel={(choice: ModelChoice) => choice.label}
        isItemEqualToValue={(choice: ModelChoice, current: ModelChoice) => choice.value === current.value}
      >
        <ComboboxInput
          ref={ref}
          id={id}
          onBlur={onBlur}
          aria-invalid={ariaInvalid}
          aria-describedby={ariaDescribedBy}
          aria-required={ariaRequired}
          placeholder={placeholder}
          className="w-full"
          showClear={value != null && value !== ""}
        />
        <ComboboxContent>
          <ComboboxEmpty>{t("addModel.modelChoiceCombobox.empty")}</ComboboxEmpty>
          <ComboboxList>
            {(choice: ModelChoice) => (
              <ComboboxItem key={choice.value} value={choice}>
                {choice.label}
              </ComboboxItem>
            )}
          </ComboboxList>
        </ComboboxContent>
      </Combobox>
    );
  },
);

ModelChoiceCombobox.displayName = "ModelChoiceCombobox";

export default ModelChoiceCombobox;
