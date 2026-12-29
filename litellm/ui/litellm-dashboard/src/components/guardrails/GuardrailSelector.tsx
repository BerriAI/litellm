import React from "react";
import { useTranslation } from "react-i18next";
import { MultiSelect } from "@/components/shared/MultiSelect";
import { useGuardrailList } from "@/app/(dashboard)/hooks/guardrails/useGuardrailList";

interface GuardrailSelectorProps {
  onChange: (selectedGuardrails: string[]) => void;
  value?: string[];
  className?: string;
  accessToken: string;
  disabled?: boolean;
}

const GuardrailSelector: React.FC<GuardrailSelectorProps> = ({ onChange, value, className, accessToken, disabled }) => {
  const { t } = useTranslation();
  const { guardrails, loading } = useGuardrailList(accessToken);

  const handleGuardrailChange = (selectedValues: string[]) => {
    onChange(selectedValues);
  };

  return (
    <div className="min-w-0">
      <MultiSelect
        disabled={disabled}
        placeholder={disabled ? t("guardrailSelector.premiumOnly") : t("guardrailSelector.placeholder")}
        onValueChange={handleGuardrailChange}
        value={value}
        loading={loading}
        className={className}
        options={guardrails.flatMap((guardrail) => {
          const name = guardrail.guardrail_name;
          if (name == null || name === "") {
            return [];
          }
          return [{ label: name, value: name }];
        })}
      />
    </div>
  );
};

export default GuardrailSelector;
