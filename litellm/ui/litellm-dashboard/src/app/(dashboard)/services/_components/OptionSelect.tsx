import type { Ref } from "react";

import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";

interface OptionSelectProps {
  readonly id: string;
  readonly name: string;
  readonly value: string;
  readonly options: readonly { readonly value: string; readonly label: string }[];
  readonly onChange: (value: string) => void;
  readonly onBlur: () => void;
  readonly ref: Ref<HTMLButtonElement>;
  readonly disabled?: boolean;
  readonly "aria-invalid": true | undefined;
  readonly "aria-describedby": string | undefined;
}

export const OptionSelect = ({ name, value, options, onChange, disabled, ...trigger }: OptionSelectProps) => (
  <Select
    name={name}
    items={options}
    value={value}
    onValueChange={(next) => next !== null && onChange(next)}
    disabled={disabled}
  >
    <SelectTrigger {...trigger} className="w-full">
      <SelectValue />
    </SelectTrigger>
    <SelectContent>
      {options.map((option) => (
        <SelectItem key={option.value} value={option.value}>
          {option.label}
        </SelectItem>
      ))}
    </SelectContent>
  </Select>
);
