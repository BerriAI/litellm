import type { ParseKeys } from "i18next";
import React from "react";
import { useTranslation } from "react-i18next";
import { SimpleTooltip } from "@/components/ui/tooltip";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Separator } from "@/components/ui/separator";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Card } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { InputGroup, InputGroupAddon, InputGroupButton, InputGroupInput } from "@/components/ui/input-group";
import { CogIcon, BanIcon } from "@heroicons/react/outline";
import { Eye, EyeOff, Info, Plus, Trash2 } from "lucide-react";
import {
  callbackCatalogs,
  mapDisplayToInternalNames,
  ORGANIZATION_S3_CALLBACK,
  organizationEventTypeNote,
  type LoggingLevel,
} from "../callback_info_helpers";
import { Logo } from "@/components/molecules/logo/Logo";
import NumericalInput from "../shared/numerical_input";
import { codeSamples } from "@/i18n/untranslated/codeSamples";

const CALLBACK_TYPE_ITEMS: readonly { value: string; labelKey: ParseKeys }[] = [
  { value: "success", labelKey: "teams.loggingSettings.callbackTypes.success" },
  { value: "failure", labelKey: "teams.loggingSettings.callbackTypes.failure" },
  { value: "success_and_failure", labelKey: "teams.loggingSettings.callbackTypes.successAndFailure" },
];

const LEVEL_COPY = {
  key_team: {
    title: "teams.loggingSettings.integrations.title",
    tooltip: "teams.loggingSettings.integrations.tooltip",
    add: "teams.loggingSettings.integrations.add",
    emptyTitle: "teams.loggingSettings.empty.title",
    emptyDescription: "teams.loggingSettings.empty.description",
  },
  organization: {
    title: "teams.loggingSettings.organization.title",
    tooltip: "teams.loggingSettings.organization.tooltip",
    add: "teams.loggingSettings.organization.add",
    emptyTitle: "teams.loggingSettings.organization.emptyTitle",
    emptyDescription: "teams.loggingSettings.organization.emptyDescription",
  },
} as const satisfies Record<LoggingLevel, Record<string, ParseKeys>>;

const CallbackVarInput: React.FC<{
  id: string;
  sensitive: boolean;
  placeholder: string;
  value: string;
  onValueChange: (value: string) => void;
}> = ({ id, sensitive, placeholder, value, onValueChange }) => {
  const { t } = useTranslation();
  const [revealed, setRevealed] = React.useState(false);

  if (!sensitive) {
    return <Input id={id} placeholder={placeholder} value={value} onChange={(e) => onValueChange(e.target.value)} />;
  }

  return (
    <InputGroup>
      <InputGroupInput
        id={id}
        type={revealed ? "text" : "password"}
        placeholder={placeholder}
        value={value}
        onChange={(e) => onValueChange(e.target.value)}
      />
      <InputGroupAddon align="inline-end">
        <InputGroupButton
          size="icon-xs"
          onClick={() => setRevealed(!revealed)}
          aria-label={revealed ? t("teams.loggingSettings.password.hide") : t("teams.loggingSettings.password.show")}
        >
          {revealed ? <EyeOff /> : <Eye />}
        </InputGroupButton>
      </InputGroupAddon>
    </InputGroup>
  );
};

interface LoggingConfig {
  callback_name: string;
  callback_type: string;
  callback_vars: Record<string, string>;
}

interface LoggingSettingsProps {
  level?: LoggingLevel;
  value?: LoggingConfig[];
  onChange?: (value: LoggingConfig[]) => void;
  disabledCallbacks?: string[];
  onDisabledCallbacksChange?: (disabledCallbacks: string[]) => void;
}

const LoggingSettings: React.FC<LoggingSettingsProps> = ({
  level = "key_team",
  value = [],
  onChange,
  disabledCallbacks = [],
  onDisabledCallbacksChange,
}) => {
  const { t } = useTranslation();
  const idPrefix = React.useId();
  const { callbackInfo, callback_map } = callbackCatalogs[level];
  const copy = LEVEL_COPY[level];
  const isOrganization = level === "organization";
  const canAdd = !isOrganization || !value.some((config) => config.callback_name === ORGANIZATION_S3_CALLBACK);
  const callbackTypeItems = CALLBACK_TYPE_ITEMS.map((item) => ({ value: item.value, label: t(item.labelKey) }));
  // Get callbacks that support team and key logging
  const supportedCallbacks = Object.entries(callbackInfo)
    .filter(([_, info]) => info.supports_key_team_logging)
    .map(([name, _]) => name);

  // Get all available callbacks for disabled selection
  const allCallbacks = Object.keys(callbackInfo);

  const handleChange = (newValue: LoggingConfig[]) => {
    onChange?.(newValue);
  };

  const handleDisabledCallbacksChange = (newDisabledCallbacks: string[]) => {
    // Map display names to internal callback values
    const mappedDisabledCallbacks = mapDisplayToInternalNames(newDisabledCallbacks);
    onDisabledCallbacksChange?.(mappedDisabledCallbacks);
  };

  const addLoggingConfig = () => {
    const newConfig: LoggingConfig = {
      callback_name: isOrganization ? ORGANIZATION_S3_CALLBACK : "",
      callback_type: isOrganization ? "success_and_failure" : "success",
      callback_vars: {},
    };
    handleChange([...value, newConfig]);
  };

  const removeLoggingConfig = (index: number) => {
    const newValue = value.filter((_, i) => i !== index);
    handleChange(newValue);
  };

  const updateLoggingConfig = (index: number, field: keyof LoggingConfig, newValue: any) => {
    const updatedConfigs = [...value];
    if (field === "callback_name") {
      // Convert display name to callback value and reset callback_vars when callback changes
      const callbackValue = callback_map[newValue] || newValue;
      updatedConfigs[index] = {
        ...updatedConfigs[index],
        [field]: callbackValue,
        callback_vars: {},
      };
    } else if (field === "callback_type" && newValue === "failure") {
      const callbackDisplayName = Object.entries(callback_map).find(
        ([_, value]) => value === updatedConfigs[index].callback_name,
      )?.[0];
      const successOnlyParams = new Set(
        (callbackDisplayName && callbackInfo[callbackDisplayName]?.success_event_params) || [],
      );
      const callbackVars = Object.fromEntries(
        Object.entries(updatedConfigs[index].callback_vars).filter(([key]) => !successOnlyParams.has(key)),
      );
      updatedConfigs[index] = {
        ...updatedConfigs[index],
        [field]: newValue,
        callback_vars: callbackVars,
      };
    } else {
      updatedConfigs[index] = {
        ...updatedConfigs[index],
        [field]: newValue,
      };
    }
    handleChange(updatedConfigs);
  };

  const updateCallbackVar = (configIndex: number, varName: string, varValue: string) => {
    const updatedConfigs = [...value];
    updatedConfigs[configIndex] = {
      ...updatedConfigs[configIndex],
      callback_vars: {
        ...updatedConfigs[configIndex].callback_vars,
        [varName]: varValue,
      },
    };
    handleChange(updatedConfigs);
  };

  const catalogEntry = (config: LoggingConfig) =>
    Object.values(callbackInfo).find((info) => info.id === config.callback_name);

  const paramLabel = (config: LoggingConfig, paramName: string) => {
    const labelKey = catalogEntry(config)?.dynamic_param_labels?.[paramName];
    return labelKey ? t(labelKey) : paramName.replace(/_/g, " ");
  };

  const paramInputId = (configIndex: number, paramName: string) => `${idPrefix}-${configIndex}-${paramName}`;

  const renderParamControl = (
    config: LoggingConfig,
    configIndex: number,
    paramName: string,
    param: { type: string; options: readonly string[] },
  ) => {
    const { type: paramType, options } = param;
    const id = paramInputId(configIndex, paramName);
    const label = paramLabel(config, paramName);
    const placeholder =
      catalogEntry(config)?.dynamic_param_placeholders?.[paramName] ?? codeSamples.teams.callbackEnvVar(paramName);
    if (options.length > 0) {
      return (
        <Select
          items={options.map((option) => ({ label: option, value: option }))}
          value={config.callback_vars[paramName] || null}
          onValueChange={(selected: string | null) => updateCallbackVar(configIndex, paramName, selected ?? "")}
        >
          <SelectTrigger id={id} aria-label={label} className="w-full">
            <SelectValue placeholder={t("teams.loggingSettings.selectParam", { label })} />
          </SelectTrigger>
          <SelectContent>
            {options.map((option) => (
              <SelectItem key={option} value={option}>
                {option}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      );
    }
    if (paramType === "number") {
      return (
        <NumericalInput
          id={id}
          step={0.01}
          width={400}
          placeholder={placeholder}
          value={config.callback_vars[paramName] || ""}
          onChange={(e: React.ChangeEvent<HTMLInputElement>) =>
            updateCallbackVar(configIndex, paramName, e.target.value)
          }
        />
      );
    }
    return (
      <CallbackVarInput
        id={id}
        sensitive={paramType === "password"}
        placeholder={placeholder}
        value={config.callback_vars[paramName] || ""}
        onValueChange={(newValue) => updateCallbackVar(configIndex, paramName, newValue)}
      />
    );
  };

  const renderDynamicParams = (config: LoggingConfig, configIndex: number) => {
    if (!config.callback_name) return null;

    // Find the display name for the callback
    const callbackDisplayName = Object.entries(callback_map).find(([_, value]) => value === config.callback_name)?.[0];

    if (!callbackDisplayName) return null;

    const dynamicParams = callbackInfo[callbackDisplayName]?.dynamic_params || {};
    const paramOptions = callbackInfo[callbackDisplayName]?.dynamic_param_options || {};
    const successOnlyParams =
      config.callback_type === "failure"
        ? new Set(callbackInfo[callbackDisplayName]?.success_event_params ?? [])
        : new Set<string>();

    if (Object.keys(dynamicParams).length === 0) return null;

    return (
      <div className="mt-6 pt-4 border-t border-border">
        <div className="flex items-center space-x-2 mb-4">
          <div className="w-3 h-3 bg-muted rounded-full flex items-center justify-center">
            <div className="w-1.5 h-1.5 bg-primary rounded-full"></div>
          </div>
          <span className="text-sm font-medium text-foreground">
            {t("teams.loggingSettings.integrationParameters")}
          </span>
        </div>
        <div className="grid grid-cols-1 gap-4">
          {Object.entries(dynamicParams)
            .filter(([paramName]) => !successOnlyParams.has(paramName))
            .map(([paramName, paramType]) => (
              <div key={paramName} className="space-y-2">
                <label
                  htmlFor={paramInputId(configIndex, paramName)}
                  className="text-sm font-medium text-foreground capitalize flex items-center space-x-1"
                >
                  <span>{paramLabel(config, paramName)}</span>
                  {paramType === "password" && (
                    <Badge variant="secondary">{t("teams.loggingSettings.badges.sensitive")}</Badge>
                  )}
                  {paramType === "number" && (
                    <Badge variant="secondary">{t("teams.loggingSettings.badges.number")}</Badge>
                  )}
                </label>
                {paramType === "number" && (
                  <span className="text-xs text-muted-foreground">{t("teams.loggingSettings.numberHint")}</span>
                )}
                {paramName === "langfuse_span_scope" && (
                  <p className="text-xs text-muted-foreground">{t("teams.loggingSettings.langfuseSpanScopeHint")}</p>
                )}
                {renderParamControl(config, configIndex, paramName, {
                  type: paramType,
                  options: paramType === "select" ? paramOptions[paramName] || [] : [],
                })}
              </div>
            ))}
        </div>
      </div>
    );
  };

  return (
    <div className="space-y-6">
      {onDisabledCallbacksChange && (
        <>
          <div className="space-y-4">
            <div className="flex items-center space-x-2">
              <BanIcon className="w-5 h-5 text-destructive" />
              <span className="text-base font-semibold text-foreground">
                {t("teams.loggingSettings.disabledCallbacks.title")}
              </span>
              <SimpleTooltip content={t("teams.loggingSettings.disabledCallbacks.tooltip")}>
                <Info className="size-4 text-muted-foreground cursor-help" />
              </SimpleTooltip>
            </div>

            <div className="space-y-2">
              <label className="text-sm font-medium text-foreground">
                {t("teams.loggingSettings.disabledCallbacks.label")}
              </label>
              <Select multiple value={disabledCallbacks} onValueChange={handleDisabledCallbacksChange}>
                <SelectTrigger className="w-full">
                  <SelectValue placeholder={t("teams.loggingSettings.disabledCallbacks.placeholder")}>
                    {(selected: string[]) =>
                      selected.length === 0
                        ? t("teams.loggingSettings.disabledCallbacks.placeholder")
                        : selected.join(", ")
                    }
                  </SelectValue>
                </SelectTrigger>
                <SelectContent>
                  {allCallbacks.map((callbackName) => {
                    const descriptionKey = callbackInfo[callbackName]?.descriptionKey;
                    return (
                      <SelectItem key={callbackName} value={callbackName}>
                        <SimpleTooltip content={descriptionKey ? t(descriptionKey) : undefined} side="right">
                          <div className="flex items-center space-x-2">
                            <Logo
                              src={callbackInfo[callbackName]?.logo}
                              label={callbackName}
                              className="w-4 h-4 object-contain"
                            />
                            <span>{callbackName}</span>
                          </div>
                        </SimpleTooltip>
                      </SelectItem>
                    );
                  })}
                </SelectContent>
              </Select>
              <div className="text-xs text-muted-foreground">{t("teams.loggingSettings.disabledCallbacks.help")}</div>
            </div>
          </div>

          <Separator className="my-6" />
        </>
      )}

      {/* Logging Integrations Section */}
      <div className="flex justify-between items-center">
        <div className="flex items-center space-x-2">
          <CogIcon className="w-5 h-5 text-foreground" />
          <span className="text-base font-semibold text-foreground">{t(copy.title)}</span>
          <SimpleTooltip content={t(copy.tooltip)}>
            <Info className="size-4 text-muted-foreground cursor-help" />
          </SimpleTooltip>
        </div>
        {canAdd && (
          <Button variant="secondary" onClick={addLoggingConfig} size="sm" type="button">
            <Plus />
            {t(copy.add)}
          </Button>
        )}
      </div>

      <div className="space-y-4">
        {value.map((config, index) => {
          const callbackDisplayName = config.callback_name
            ? Object.entries(callback_map).find(([_, value]) => value === config.callback_name)?.[0]
            : undefined;
          const isUnsupported = isOrganization && !callbackDisplayName;
          const eventTypeNote = isOrganization
            ? organizationEventTypeNote(config.callback_name, config.callback_type)
            : undefined;

          return (
            <Card
              key={index}
              className="block p-6 border border-border shadow-xs hover:shadow-md transition-shadow duration-200"
            >
              <div className="flex justify-between items-start mb-4">
                <div className="flex items-center space-x-2">
                  {callbackDisplayName && (
                    <Logo
                      src={callbackInfo[callbackDisplayName]?.logo}
                      label={callbackDisplayName}
                      className="w-5 h-5 object-contain"
                    />
                  )}
                  <span className="text-sm font-medium">
                    {t("teams.loggingSettings.card.title", {
                      name:
                        callbackDisplayName ||
                        (isUnsupported ? config.callback_name : t("teams.loggingSettings.card.newIntegration")),
                    })}
                  </span>
                </div>
                <Button
                  variant="ghost"
                  onClick={() => removeLoggingConfig(index)}
                  size="sm"
                  className="text-destructive hover:bg-destructive/10 hover:text-destructive/80"
                  type="button"
                >
                  <Trash2 />
                  {t("teams.loggingSettings.card.remove")}
                </Button>
              </div>
              <div className="space-y-4">
                {isUnsupported && (
                  <p className="text-sm text-muted-foreground">{t("teams.loggingSettings.organization.unsupported")}</p>
                )}
                {eventTypeNote && <p className="text-sm text-muted-foreground">{t(eventTypeNote)}</p>}
                {!isOrganization && (
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                    <div className="space-y-2">
                      <label className="text-sm font-medium text-foreground">
                        {t("teams.loggingSettings.card.integrationType")}
                      </label>
                      <Select
                        value={callbackDisplayName ?? null}
                        onValueChange={(value: string | null) =>
                          value && updateLoggingConfig(index, "callback_name", value)
                        }
                      >
                        <SelectTrigger className="w-full">
                          <SelectValue placeholder={t("teams.loggingSettings.card.integrationTypePlaceholder")} />
                        </SelectTrigger>
                        <SelectContent>
                          {supportedCallbacks.map((callbackName) => {
                            const descriptionKey = callbackInfo[callbackName]?.descriptionKey;
                            return (
                              <SelectItem key={callbackName} value={callbackName}>
                                <SimpleTooltip content={descriptionKey ? t(descriptionKey) : undefined} side="right">
                                  <div className="flex items-center space-x-2">
                                    <Logo
                                      src={callbackInfo[callbackName]?.logo}
                                      label={callbackName}
                                      className="w-4 h-4 object-contain"
                                    />
                                    <span>{callbackName}</span>
                                  </div>
                                </SimpleTooltip>
                              </SelectItem>
                            );
                          })}
                        </SelectContent>
                      </Select>
                    </div>

                    <div className="space-y-2">
                      <label className="text-sm font-medium text-foreground">
                        {t("teams.loggingSettings.card.eventType")}
                      </label>
                      <Select
                        items={callbackTypeItems}
                        value={config.callback_type}
                        onValueChange={(value: string | null) =>
                          value && updateLoggingConfig(index, "callback_type", value)
                        }
                      >
                        <SelectTrigger aria-label={t("teams.loggingSettings.card.eventType")} className="w-full">
                          <SelectValue />
                        </SelectTrigger>
                        <SelectContent>
                          {callbackTypeItems.map((item) => (
                            <SelectItem key={item.value} value={item.value}>
                              {item.label}
                            </SelectItem>
                          ))}
                        </SelectContent>
                      </Select>
                    </div>
                  </div>
                )}

                {renderDynamicParams(config, index)}
              </div>
            </Card>
          );
        })}
      </div>

      {value.length === 0 && (
        <div className="text-center py-12 text-muted-foreground border-2 border-dashed border-border rounded-lg bg-muted/30">
          <CogIcon className="w-12 h-12 text-muted-foreground mb-3 mx-auto" />
          <div className="text-base font-medium mb-1">{t(copy.emptyTitle)}</div>
          <div className="text-sm text-muted-foreground">{t(copy.emptyDescription)}</div>
        </div>
      )}
    </div>
  );
};

export default LoggingSettings;
