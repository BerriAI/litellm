import type { BudgetEditorFields } from "./customerBudgetForm";
import { CustomerBudgetFields } from "./CustomerBudgetFields";
import CustomerBudgetWindows from "./CustomerBudgetWindows";
import type { CustomerModelScope } from "./customerModelOptions";

export default function CustomerBudgetCompactFields({
  fields,
  onChange,
  disabled,
  id,
  modelScope,
  invalid,
  errorId,
}: {
  fields: BudgetEditorFields;
  onChange: (fields: BudgetEditorFields) => void;
  disabled: boolean;
  id: string;
  modelScope?: CustomerModelScope;
  invalid?: boolean;
  errorId?: string;
}) {
  return (
    <CustomerBudgetFields
      fields={fields}
      onChange={(key, value) => onChange({ ...fields, [key]: value })}
      idPrefix={id}
      modelScope={modelScope}
      disabled={disabled}
      invalid={invalid}
      errorId={errorId}
      unavailablePeriods={fields.budgetWindows
        .filter(({ maxBudget }) => maxBudget.trim() !== "")
        .map(({ budget }) => budget.budget_duration)}
    >
      <CustomerBudgetWindows
        id={id}
        windows={fields.budgetWindows}
        onChange={(budgetWindows) => onChange({ ...fields, budgetWindows })}
        disabled={disabled}
        primaryPeriod={fields.maxBudget.trim() ? fields.budgetDuration : undefined}
      />
    </CustomerBudgetFields>
  );
}
