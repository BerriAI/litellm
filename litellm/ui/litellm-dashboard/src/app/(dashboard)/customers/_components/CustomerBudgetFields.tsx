import { useTranslation } from "react-i18next";
import type { ReactNode } from "react";
import { Label } from "@/components/ui/label";
import type { BudgetFields } from "./customerBudgetForm";
import CustomerAllowedModelsSelect from "./CustomerAllowedModelsSelect";
import type { CustomerModelScope } from "./customerModelOptions";
import CustomerBudgetAmountInput from "./CustomerBudgetAmountInput";
import CustomerBudgetPeriodSelect from "./CustomerBudgetPeriodSelect";
import { CustomerRateLimitControls } from "./CustomerRateLimits";

interface Props {
  fields: BudgetFields;
  onChange: {
    (key: Exclude<keyof BudgetFields, "allowedModels">, value: string): void;
    (key: "allowedModels", value: readonly string[]): void;
  };
  idPrefix: string;
  disabled?: boolean;
  modelScope?: CustomerModelScope;
  unavailablePeriods?: readonly string[];
  invalid?: boolean;
  errorId?: string;
}

function AmountField({
  fields,
  onChange,
  idPrefix,
  disabled,
  invalid,
  errorId,
  name,
}: Props & { name: "maxBudget" | "softBudget" }) {
  const { t } = useTranslation();
  const label = t(`customerPortal.hierarchy.${name}`);
  return (
    <div className="space-y-2">
      <Label htmlFor={`${idPrefix}-${name}`} className="font-normal text-muted-foreground">
        {label}
      </Label>
      <CustomerBudgetAmountInput
        id={`${idPrefix}-${name}`}
        label={label}
        disabled={disabled}
        aria-invalid={invalid}
        aria-describedby={invalid ? errorId : undefined}
        value={fields[name]}
        onChange={(value) => onChange(name, value)}
      />
    </div>
  );
}

function ModelsField({ fields, onChange, idPrefix, disabled, modelScope }: Props) {
  const { t } = useTranslation();
  return (
    <div className="space-y-2">
      <Label htmlFor={`${idPrefix}-models`} className="font-normal text-muted-foreground">
        {t("customerPortal.hierarchy.allowedModels")}
      </Label>
      <CustomerAllowedModelsSelect
        id={`${idPrefix}-models`}
        disabled={disabled}
        value={fields.allowedModels}
        onChange={(models) => onChange("allowedModels", models)}
        modelScope={modelScope}
      />
    </div>
  );
}

export function CustomerBudgetAdvancedFields(props: Props) {
  return (
    <div className="grid gap-4 sm:grid-cols-2">
      <AmountField {...props} name="softBudget" />
      <ModelsField {...props} />
    </div>
  );
}

export function CustomerBudgetLimitFields({
  fields,
  onChange,
  idPrefix,
  disabled = false,
  unavailablePeriods,
  invalid,
  errorId,
}: {
  fields: Pick<BudgetFields, "maxBudget" | "budgetDuration" | "tpm" | "rpm">;
  onChange: (key: "maxBudget" | "budgetDuration" | "tpm" | "rpm", value: string) => void;
  idPrefix: string;
  disabled?: boolean;
  unavailablePeriods?: readonly string[];
  invalid?: boolean;
  errorId?: string;
}) {
  const { t } = useTranslation();
  return (
    <div className="grid gap-4 sm:grid-cols-[1.5fr_1fr_1fr]">
      <div className="min-w-0 space-y-2">
        <Label htmlFor={`${idPrefix}-budget`} className="font-normal text-muted-foreground">
          {t("customerPortal.createDialog.budget")}
        </Label>
        <CustomerBudgetAmountInput
          id={`${idPrefix}-budget`}
          label={t("customerPortal.createDialog.spendLimitLabel")}
          disabled={disabled}
          aria-invalid={invalid}
          aria-describedby={invalid ? errorId : undefined}
          value={fields.maxBudget}
          onChange={(value) => onChange("maxBudget", value)}
        >
          <CustomerBudgetPeriodSelect
            value={fields.budgetDuration}
            disabled={disabled}
            unavailablePeriods={unavailablePeriods}
            onChange={(value) => onChange("budgetDuration", value)}
          />
        </CustomerBudgetAmountInput>
      </div>
      <CustomerRateLimitControls
        id={idPrefix}
        tpm={fields.tpm}
        rpm={fields.rpm}
        disabled={disabled}
        onChange={onChange}
      />
    </div>
  );
}

export function CustomerBudgetFields({ children, ...props }: Props & { children?: ReactNode }) {
  return (
    <div className="space-y-5">
      <CustomerBudgetLimitFields {...props} />
      {children}
      <div className="border-t pt-5">
        <CustomerBudgetAdvancedFields {...props} />
      </div>
    </div>
  );
}
