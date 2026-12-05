import React from "react";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";

export interface ItemSelectOption {
  readonly value: string;
  readonly label: string;
}

interface ItemSelectProps {
  readonly id: string;
  readonly value: string;
  readonly items: readonly ItemSelectOption[];
  readonly onChange: (value: string) => void;
  readonly disabled?: boolean;
  readonly className?: string;
}

export const ItemSelect: React.FC<ItemSelectProps> = ({ id, value, items, onChange, disabled, className }) => (
  <Select value={value} items={items} onValueChange={(next) => next !== null && onChange(next)} disabled={disabled}>
    <SelectTrigger id={id} className={className}>
      <SelectValue />
    </SelectTrigger>
    <SelectContent>
      {items.map((item) => (
        <SelectItem key={item.value} value={item.value}>
          {item.label}
        </SelectItem>
      ))}
    </SelectContent>
  </Select>
);
