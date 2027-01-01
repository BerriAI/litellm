import React from "react";
import { useTranslation } from "react-i18next";
import LatencyBasedConfiguration from "./LatencyBasedConfiguration";
import { RouterSettingsSource, isOwnedByConfig } from "./ConfigOwned";
import ReliabilityRetriesSection from "./ReliabilityRetriesSection";
import RoutingStrategySelector from "./RoutingStrategySelector";
import TagFilteringToggle from "./TagFilteringToggle";

export interface RouterSettingsFormValue {
  routerSettings: { [key: string]: any };
  selectedStrategy: string | null;
  enableTagFiltering: boolean;
}

interface RouterSettingsFormProps {
  value: RouterSettingsFormValue;
  onChange: (value: RouterSettingsFormValue) => void;
  routerFieldsMetadata: { [key: string]: any };
  availableRoutingStrategies: string[];
  routingStrategyDescriptions: { [key: string]: string };
  routerSettingsSource?: RouterSettingsSource;
  fieldErrors?: Record<string, string | undefined>;
  onFieldBlur?: (name: string, value: string) => void;
  onFieldChange?: (name: string, value: string) => void;
}

const RouterSettingsForm: React.FC<RouterSettingsFormProps> = ({
  value,
  onChange,
  routerFieldsMetadata,
  availableRoutingStrategies,
  routingStrategyDescriptions,
  routerSettingsSource = {},
  fieldErrors,
  onFieldBlur,
  onFieldChange,
}) => {
  const { t } = useTranslation();
  const handleStrategyChange = (strategy: string) => {
    onChange({
      ...value,
      selectedStrategy: strategy,
    });
  };

  const handleTagFilteringToggle = (enabled: boolean) => {
    onChange({
      ...value,
      enableTagFiltering: enabled,
    });
  };

  return (
    <div className="w-full space-y-8 py-2">
      {/* Routing Settings Section */}
      <div className="space-y-6">
        <div className="max-w-3xl">
          <h3 className="text-sm font-medium text-foreground">{t("routerSettingsForm.form.title")}</h3>
          <p className="text-xs text-muted-foreground mt-1">{t("routerSettingsForm.form.description")}</p>
        </div>

        {/* Routing Strategy */}
        {availableRoutingStrategies.length > 0 && (
          <RoutingStrategySelector
            selectedStrategy={value.selectedStrategy || value.routerSettings.routing_strategy || null}
            availableStrategies={availableRoutingStrategies}
            routingStrategyDescriptions={routingStrategyDescriptions}
            routerFieldsMetadata={routerFieldsMetadata}
            onStrategyChange={handleStrategyChange}
            ownedByConfig={isOwnedByConfig(routerSettingsSource, "routing_strategy")}
          />
        )}

        {/* Tag Filtering */}
        <TagFilteringToggle
          enabled={value.enableTagFiltering}
          routerFieldsMetadata={routerFieldsMetadata}
          onToggle={handleTagFilteringToggle}
          ownedByConfig={isOwnedByConfig(routerSettingsSource, "enable_tag_filtering")}
        />
      </div>

      {/* Divider */}
      <div className="border-t border-border" />

      {/* Strategy-Specific Args - Show immediately after strategy if latency-based */}
      {value.selectedStrategy === "latency-based-routing" && (
        <LatencyBasedConfiguration
          routingStrategyArgs={value.routerSettings["routing_strategy_args"]}
          ownedByConfig={isOwnedByConfig(routerSettingsSource, "routing_strategy_args")}
          fieldErrors={fieldErrors}
          onFieldBlur={onFieldBlur}
          onFieldChange={onFieldChange}
        />
      )}

      {/* Other Settings */}
      <ReliabilityRetriesSection
        routerSettings={value.routerSettings}
        routerFieldsMetadata={routerFieldsMetadata}
        routerSettingsSource={routerSettingsSource}
        fieldErrors={fieldErrors}
        onFieldBlur={onFieldBlur}
        onFieldChange={onFieldChange}
      />
    </div>
  );
};

export default RouterSettingsForm;
