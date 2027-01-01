import React from "react";
import { useTranslation } from "react-i18next";
import { CONFIG_OWNED_HINT, ConfigOwnedBadge, RouterSettingsSource, isOwnedByConfig } from "./ConfigOwned";
import { FieldError } from "@/components/ui/field";
import { Input } from "@/components/ui/input";

const fieldErrorId = (name: string) => `${name}-error`;

interface ReliabilityRetriesSectionProps {
  routerSettings: { [key: string]: any };
  routerFieldsMetadata: { [key: string]: any };
  routerSettingsSource?: RouterSettingsSource;
  fieldErrors?: Record<string, string | undefined>;
  onFieldBlur?: (name: string, value: string) => void;
  onFieldChange?: (name: string, value: string) => void;
}

const ReliabilityRetriesSection: React.FC<ReliabilityRetriesSectionProps> = ({
  routerSettings,
  routerFieldsMetadata,
  routerSettingsSource = {},
  fieldErrors,
  onFieldBlur,
  onFieldChange,
}) => {
  const { t } = useTranslation();
  return (
    <div className="space-y-6">
      <div className="max-w-3xl">
        <h3 className="text-sm font-medium text-foreground">{t("routerSettingsForm.reliability.title")}</h3>
        <p className="text-xs text-muted-foreground mt-1">{t("routerSettingsForm.reliability.description")}</p>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2 xl:grid-cols-3">
        {Object.entries(routerSettings)
          .filter(
            ([param]) =>
              param != "fallbacks" &&
              param != "context_window_fallbacks" &&
              param != "routing_strategy_args" &&
              param != "routing_strategy" &&
              param != "enable_tag_filtering" &&
              param != "retry_policy" &&
              param != "model_group_retry_policy" &&
              param != "routing_groups",
          )
          .map(([param, value]) => {
            const error = fieldErrors?.[param];
            const errorId = fieldErrorId(param);
            return (
              <div key={param} className="space-y-2">
                <label className="block">
                  <span className="text-xs font-medium text-foreground uppercase tracking-wide">
                    {routerFieldsMetadata[param]?.ui_field_name || param}
                  </span>
                  {isOwnedByConfig(routerSettingsSource, param) && <ConfigOwnedBadge />}
                  <p className="text-xs text-muted-foreground mt-0.5 mb-2">
                    {routerFieldsMetadata[param]?.field_description || ""}
                  </p>
                  <Input
                    name={param}
                    defaultValue={
                      value === null || value === undefined || value === "null"
                        ? ""
                        : typeof value === "object"
                          ? JSON.stringify(value, null, 2)
                          : value?.toString() || ""
                    }
                    placeholder="—"
                    disabled={isOwnedByConfig(routerSettingsSource, param)}
                    title={isOwnedByConfig(routerSettingsSource, param) ? t(CONFIG_OWNED_HINT) : undefined}
                    aria-invalid={error ? true : undefined}
                    aria-describedby={error ? errorId : undefined}
                    onBlur={(e) => onFieldBlur?.(param, e.target.value)}
                    onChange={(e) => onFieldChange?.(param, e.target.value)}
                    className="font-mono text-sm w-full"
                  />
                </label>
                {error ? <FieldError id={errorId} errors={[{ message: error }]} /> : null}
              </div>
            );
          })}
      </div>
    </div>
  );
};

export default ReliabilityRetriesSection;
