import { Bell } from "lucide-react";
import { PageContent } from "@/components/shared/Page";
import { PageHeader, PageHeaderTitle, PageHeaderDescription } from "@/components/shared/PageHeader";
import type { ParseKeys, TFunction } from "i18next";
import React, { useEffect, useState } from "react";
import { Controller, FormProvider, useFormContext } from "react-hook-form";
import { Trans, useTranslation } from "react-i18next";

import { Field, FieldError, FieldLabel } from "@/components/ui/field";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import {
  Combobox,
  ComboboxContent,
  ComboboxEmpty,
  ComboboxInput,
  ComboboxItem,
  ComboboxList,
} from "@/components/ui/combobox";
import { Dialog, DialogContent, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import EmailSettings from "./email_settings";
import MSTeamsSettings from "./MSTeamsSettings";
import { Logo } from "@/components/molecules/logo/Logo";
import { toast } from "@/lib/toast";
import { useUrlTab } from "@/hooks/useUrlTab";
import { useZodForm } from "@/lib/forms/useZodForm";

import AlertingSettings from "./alerting/alerting_settings";
import CloudZeroCostTracking from "./CloudZeroCostTracking/CloudZeroCostTracking";
import DeleteResourceModal from "./common_components/DeleteResourceModal";
import {
  deleteCallback,
  getCallbackConfigsCall,
  getCallbacksCall,
  serviceHealthCheck,
  setCallbacksCall,
} from "./networking";
import { LoggingCallbacksTable } from "./Settings/LoggingAndAlerts/LoggingCallbacks/LoggingCallbacksTable";
import { callbackToForm, callbackToPayload, slackToPayload } from "./Settings/LoggingAndAlerts/LoggingCallbacks/mapper";
import { callbackSchema, slackSchema } from "./Settings/LoggingAndAlerts/LoggingCallbacks/schema";
import type { AlertType, CallbackFormValues } from "./Settings/LoggingAndAlerts/LoggingCallbacks/schema";
import { AlertingObject } from "./Settings/LoggingAndAlerts/LoggingCallbacks/types";
import { parseErrorMessage } from "./shared/errorUtils";

const DEFAULT_DYNAMIC_PARAM_TYPE = "text";
const SLACK_SERVICE = "slack";
interface SettingsPageProps {
  accessToken: string | null;
  userRole: string | null;
  userID: string | null;
  premiumUser: boolean;
}

const SETTINGS_TABS = [
  "logging-callbacks",
  "cloudzero-cost-tracking",
  "alerting-types",
  "alerting-settings",
  "email-alerts",
  "ms-teams-alerts",
] as const;
type SettingsTab = (typeof SETTINGS_TABS)[number];

const assetsLogoFolder = "/ui/assets/logos/";

export const backendCallbackLogoSrc = (logo: string | null | undefined): string | undefined => {
  if (!logo) return undefined;
  if (logo.includes("/") || logo.startsWith("data:") || logo.startsWith("http")) return logo;
  return `${assetsLogoFolder}${logo}`;
};

interface DynamicParamsFieldsProps {
  params: string[];
  callbackConfigs: any[];
  selectedCallback: string | null;
}

const callbackFieldLabel = (param: string, uiName?: string) =>
  uiName || param.replace(/_/g, " ").replace(/\b\w/g, (l) => l.toUpperCase());

const DynamicParamsFields: React.FC<DynamicParamsFieldsProps> = ({ params, callbackConfigs, selectedCallback }) => {
  const { t } = useTranslation();
  const { register, control, formState } = useFormContext<CallbackFormValues>();
  const fieldIdPrefix = React.useId();

  if (!params || params.length === 0) {
    return null;
  }

  const callbackConfig = findCallbackConfig(callbackConfigs, selectedCallback);
  return (
    <div className="space-y-4 mt-6 p-4 bg-muted rounded-lg border">
      {params.map((param) => {
        const paramConfig = callbackConfig?.dynamic_params?.[param] || {};
        const paramType = paramConfig.type || DEFAULT_DYNAMIC_PARAM_TYPE;
        const fieldLabel = callbackFieldLabel(param, paramConfig.ui_name);
        const selectOptions: string[] = Array.isArray(paramConfig.options) ? paramConfig.options : [];
        const isSelect = paramType === "select" && selectOptions.length > 0;
        const isBoolean = paramType === "boolean";
        const fieldId = `${fieldIdPrefix}-${param}`;
        const registration = isSelect || isBoolean ? undefined : register(param);

        return (
          <Field key={param} className="mb-4">
            <FieldLabel htmlFor={fieldId}>
              <span className="text-sm font-medium text-foreground">{fieldLabel} </span>
            </FieldLabel>
            {isSelect && (
              <Controller
                control={control}
                name={param}
                render={({ field }) => (
                  <Select
                    items={selectOptions.map((option) => ({ label: option, value: option }))}
                    value={(field.value as string | undefined) || null}
                    onValueChange={(selected: string | null) => field.onChange(selected ?? "")}
                  >
                    <SelectTrigger id={fieldId} className="w-full" onBlur={field.onBlur}>
                      <SelectValue
                        placeholder={t("loggingAndAlerts.loggingCallbacks.params.selectPlaceholder", {
                          field: fieldLabel.toLowerCase(),
                        })}
                      />
                    </SelectTrigger>
                    <SelectContent>
                      {selectOptions.map((option) => (
                        <SelectItem key={option} value={option}>
                          {option}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                )}
              />
            )}
            {isBoolean && (
              <Controller
                control={control}
                name={param}
                render={({ field }) => (
                  <Switch
                    id={fieldId}
                    checked={/^(true|1)$/i.test(String(field.value ?? paramConfig.default ?? ""))}
                    onCheckedChange={(checked: boolean) => field.onChange(String(checked))}
                    onBlur={field.onBlur}
                  />
                )}
              />
            )}
            {!isSelect &&
              !isBoolean &&
              (paramType === "password" ? (
                <Input
                  id={fieldId}
                  type="password"
                  placeholder={t("loggingAndAlerts.loggingCallbacks.params.inputPlaceholder", {
                    field: fieldLabel.toLowerCase(),
                  })}
                  {...registration}
                />
              ) : paramType === "number" ? (
                <Input
                  id={fieldId}
                  type="number"
                  placeholder={t("loggingAndAlerts.loggingCallbacks.params.numberPlaceholder", {
                    field: fieldLabel.toLowerCase(),
                  })}
                  min={0}
                  max={1}
                  step={0.1}
                  {...registration}
                />
              ) : (
                <Input
                  id={fieldId}
                  placeholder={t("loggingAndAlerts.loggingCallbacks.params.inputPlaceholder", {
                    field: fieldLabel.toLowerCase(),
                  })}
                  {...registration}
                />
              ))}
            <FieldError errors={[formState.errors[param]]} />
          </Field>
        );
      })}
    </div>
  );
};

interface CallbackConfigOption {
  id: string;
  displayName: string;
  logo?: string | null;
  dynamic_params?: Record<string, { type?: string; ui_name?: string; required?: boolean; default?: unknown }>;
}

// Shared component for rendering callback selector
interface CallbackSelectorProps {
  callbackConfigs: any[];
  selectedCallback: string | null;
  onCallbackChange: (value: string) => void;
  disabled?: boolean;
}

export const CallbackSelector: React.FC<CallbackSelectorProps> = ({
  callbackConfigs,
  selectedCallback,
  onCallbackChange,
  disabled = false,
}) => {
  const { t } = useTranslation();
  const { control } = useFormContext<CallbackFormValues>();
  const inputId = React.useId();
  const selectedConfig = findCallbackConfig(callbackConfigs, selectedCallback) ?? null;

  return (
    <Controller
      control={control}
      name="callback"
      render={({ field, fieldState }) => (
        <Field>
          <FieldLabel htmlFor={inputId}>{t("loggingAndAlerts.loggingCallbacks.selector.label")}</FieldLabel>
          <Combobox
            items={callbackConfigs}
            value={selectedConfig}
            onValueChange={(config: CallbackConfigOption | null) => {
              field.onChange(config?.id ?? "");
              onCallbackChange(config?.id ?? "");
            }}
            isItemEqualToValue={(a: CallbackConfigOption, b: CallbackConfigOption) => a.id === b.id}
            itemToStringLabel={(config: CallbackConfigOption) => config.displayName}
            filter={(config: CallbackConfigOption, query: string) =>
              config.id.toLowerCase().includes(query.trim().toLowerCase())
            }
            disabled={disabled}
          >
            <ComboboxInput
              id={inputId}
              placeholder={t("loggingAndAlerts.loggingCallbacks.selector.placeholder")}
              className="w-full"
              disabled={disabled}
              onBlur={field.onBlur}
              aria-invalid={fieldState.error !== undefined || undefined}
            />
            <ComboboxContent>
              <ComboboxEmpty>{t("loggingAndAlerts.loggingCallbacks.selector.noResults")}</ComboboxEmpty>
              <ComboboxList>
                {(callbackConfig: CallbackConfigOption) => (
                  <ComboboxItem key={callbackConfig.id} value={callbackConfig}>
                    <div className="flex items-center space-x-3 py-1">
                      <div className="w-6 h-6 flex items-center justify-center">
                        <Logo
                          src={backendCallbackLogoSrc(callbackConfig.logo)}
                          label={callbackConfig.displayName}
                          className="w-6 h-6 rounded-sm object-contain"
                        />
                      </div>
                      <span className="font-medium text-foreground">{callbackConfig.displayName}</span>
                    </div>
                  </ComboboxItem>
                )}
              </ComboboxList>
            </ComboboxContent>
          </Combobox>
          <FieldError errors={[fieldState.error]} />
        </Field>
      )}
    />
  );
};

const CALLBACK_CONFIG_ALIASES: Record<string, string> = { s3_v2: "s3" };
const CALLBACK_UNSUPPORTED_PARAMS: Record<string, readonly string[]> = { s3: ["s3_partition_granularity"] };

const findCallbackConfig = <T extends { id: string }>(
  callbackConfigs: readonly T[],
  callbackName: string | null,
): T | undefined => {
  if (!callbackName) {
    return undefined;
  }
  const configId = CALLBACK_CONFIG_ALIASES[callbackName] ?? callbackName;
  return callbackConfigs.find((config) => config.id === configId);
};

// Shared helper function to get dynamic params for a callback
const getDynamicParamsForCallback = (
  callbackName: string | null,
  callbackConfigs: any[],
  fallbackVariables?: Record<string, any>,
): string[] => {
  if (!callbackName) {
    return fallbackVariables ? Object.keys(fallbackVariables) : [];
  }

  const callbackConfig = findCallbackConfig(callbackConfigs, callbackName);
  if (callbackConfig?.dynamic_params) {
    const unsupportedParams = CALLBACK_UNSUPPORTED_PARAMS[callbackName] ?? [];
    return Object.keys(callbackConfig.dynamic_params).filter((param) => !unsupportedParams.includes(param));
  }

  return fallbackVariables ? Object.keys(fallbackVariables) : [];
};

const requiredCallbackFields = (params: string[], config: CallbackConfigOption | undefined, t: TFunction) =>
  Object.fromEntries(
    params.flatMap((param) => {
      const field = config?.dynamic_params?.[param];
      return field?.required && field.type !== "boolean"
        ? [
            [
              param,
              t("loggingAndAlerts.loggingCallbacks.params.required", {
                field: callbackFieldLabel(param, field.ui_name).toLowerCase(),
              }),
            ],
          ]
        : [];
    }),
  );

const Settings: React.FC<SettingsPageProps> = ({ accessToken, userRole, userID, premiumUser }) => {
  const [activeTab, setActiveTab] = useUrlTab(SETTINGS_TABS, "logging-callbacks");
  const { t } = useTranslation();
  const [callbacks, setCallbacks] = useState<AlertingObject[]>([]);
  const [isLoadingCallbacks, setIsLoadingCallbacks] = useState(true);
  const [callbacksLoadFailed, setCallbacksLoadFailed] = useState(false);
  const [loadAttempt, setLoadAttempt] = useState(0);
  const [alerts, setAlerts] = useState<any[]>([]);
  const [selectedCallback, setSelectedCallback] = useState<string | null>(null);
  const [catchAllWebhookURL, setCatchAllWebhookURL] = useState<string>("");
  const [alertToWebhooks, setAlertToWebhooks] = useState<Record<string, string | string[]>>();
  const slackForm = useZodForm(slackSchema, { defaultValues: { activeAlerts: [] } });
  const { setValue: setSlackValue } = slackForm;
  const activeAlerts = slackForm.watch("activeAlerts");

  const [showAddCallbacksModal, setShowAddCallbacksModal] = useState(false);
  const [callbackConfigs, setCallbackConfigs] = useState<any[]>([]);
  const [allCallbacks, setAllCallbacks] = useState<
    Record<
      string,
      {
        litellm_callback_name: string;
        litellm_callback_params: string[];
        ui_callback_name: string;
      }
    >
  >({});

  const [selectedCallbackParams, setSelectedCallbackParams] = useState<string[]>([]);

  const [showEditCallback, setShowEditCallback] = useState(false);
  const [selectedEditCallback, setSelectedEditCallback] = useState<any | null>(null);
  const [showDeleteConfirmModal, setShowDeleteConfirmModal] = useState(false);
  const [callbackToDelete, setCallbackToDelete] = useState<any | null>(null);
  const [isUpdatingCallback, setIsUpdatingCallback] = useState(false);
  const [isAddingCallback, setIsAddingCallback] = useState(false);
  const [isDeletingCallback, setIsDeletingCallback] = useState(false);

  const addConfig = findCallbackConfig(callbackConfigs, selectedCallback);
  const editConfig = findCallbackConfig(callbackConfigs, selectedEditCallback?.name ?? null);
  const editParams = getDynamicParamsForCallback(
    selectedEditCallback?.name ?? null,
    callbackConfigs,
    selectedEditCallback?.variables,
  );
  const addForm = useZodForm(
    callbackSchema({
      callback: t("loggingAndAlerts.loggingCallbacks.selector.required"),
      ...requiredCallbackFields(selectedCallbackParams, addConfig, t),
    }),
    { shouldUnregister: true },
  );
  const editForm = useZodForm(callbackSchema(requiredCallbackFields(editParams, editConfig, t)), {
    shouldUnregister: true,
  });

  useEffect(() => {
    if (!accessToken) {
      return;
    }
    getCallbackConfigsCall(accessToken)
      .then((data) => {
        setCallbackConfigs(data || []);
      })
      .catch((error) => {
        toast.fromError(
          t("loggingAndAlerts.loggingCallbacks.toasts.configsLoadFailed", { error: parseErrorMessage(error) }),
        );
      });
  }, [accessToken, t]);

  useEffect(() => {
    if (showEditCallback && selectedEditCallback) {
      const params = getDynamicParamsForCallback(
        selectedEditCallback.name,
        callbackConfigs,
        selectedEditCallback.variables,
      );
      const callbackConfig = findCallbackConfig(callbackConfigs, selectedEditCallback.name);
      editForm.reset(
        callbackToForm(selectedEditCallback.name, selectedEditCallback.variables || {}, params, callbackConfig),
      );
    }
  }, [showEditCallback, selectedEditCallback, editForm, callbackConfigs]);

  const handleSwitchChange = (alertName: AlertType) => {
    setSlackValue(
      "activeAlerts",
      activeAlerts.includes(alertName)
        ? activeAlerts.filter((alert) => alert !== alertName)
        : [...activeAlerts, alertName],
    );
  };
  const alerts_to_UI_NAME = {
    llm_exceptions: "loggingAndAlerts.alertTypes.labels.llmExceptions",
    llm_too_slow: "loggingAndAlerts.alertTypes.labels.llmTooSlow",
    llm_requests_hanging: "loggingAndAlerts.alertTypes.labels.llmRequestsHanging",
    budget_alerts: "loggingAndAlerts.alertTypes.labels.budgetAlerts",
    user_spend_thresholds: "loggingAndAlerts.alertTypes.labels.userSpendThresholds",
    user_spend_anomalies: "loggingAndAlerts.alertTypes.labels.userSpendAnomalies",
    db_exceptions: "loggingAndAlerts.alertTypes.labels.dbExceptions",
    daily_reports: "loggingAndAlerts.alertTypes.labels.dailyReports",
    outage_alerts: "loggingAndAlerts.alertTypes.labels.outageAlerts",
    region_outage_alerts: "loggingAndAlerts.alertTypes.labels.regionOutageAlerts",
    model_deprecation_warnings: "loggingAndAlerts.alertTypes.labels.modelDeprecationWarnings",
    performance_alerts: "loggingAndAlerts.alertTypes.labels.performanceAlerts",
  } satisfies Partial<Record<AlertType, ParseKeys>>;
  const slackAlertTypes = Object.keys(alerts_to_UI_NAME) as (keyof typeof alerts_to_UI_NAME)[];

  const webhooksReadOnly = Object.entries(alertToWebhooks ?? {}).some(
    ([key, url]) => !Object.hasOwn(alerts_to_UI_NAME, key) || Array.isArray(url),
  );
  const callbacksLoaded = !isLoadingCallbacks && !callbacksLoadFailed;

  useEffect(() => {
    let cancelled = false;
    const fetchCallbacks = async () => {
      if (!accessToken || !userRole || !userID) {
        setIsLoadingCallbacks(false);
        return;
      }
      setIsLoadingCallbacks(true);
      setCallbacksLoadFailed(false);
      setAlertToWebhooks(undefined);
      try {
        const data = await getCallbacksCall(accessToken, userID, userRole);
        if (cancelled) return;
        const slack = data.alerts?.find((alert: { name: string }) => alert.name === SLACK_SERVICE);
        setCallbacks(data.callbacks);
        setAllCallbacks(data.available_callbacks);
        setSlackValue("activeAlerts", slack?.active_alerts ?? []);
        setCatchAllWebhookURL(slack?.variables?.SLACK_WEBHOOK_URL ?? "");
        setAlertToWebhooks(slack ? slack.alerts_to_webhook ?? {} : undefined);
        setAlerts(data.alerts ?? []);
      } catch (error) {
        if (!cancelled) setCallbacksLoadFailed(true);
        if (!cancelled) toast.fromError(error);
      } finally {
        if (!cancelled) setIsLoadingCallbacks(false);
      }
    };
    void fetchCallbacks();
    return () => {
      cancelled = true;
    };
  }, [accessToken, userRole, userID, setSlackValue, loadAttempt]);

  // Shared handler for callback form submission
  const handleCallbackSubmit = async (formValues: CallbackFormValues, callbackName: string, isEdit: boolean) => {
    if (!accessToken) {
      return;
    }

    if (isEdit) {
      setIsUpdatingCallback(true);
    } else {
      setIsAddingCallback(true);
    }

    const payload = callbackToPayload(formValues, callbackName);

    try {
      await setCallbacksCall(accessToken, payload);
      toast.success(
        isEdit
          ? t("loggingAndAlerts.loggingCallbacks.toasts.updated")
          : t("loggingAndAlerts.loggingCallbacks.toasts.added", { name: callbackName }),
      );

      if (isEdit) {
        setShowEditCallback(false);
        editForm.reset();
        setSelectedEditCallback(null);
      } else {
        setShowAddCallbacksModal(false);
        addForm.reset();
        setSelectedCallback(null);
        setSelectedCallbackParams([]);
      }

      // Refresh the callbacks list
      if (userID && userRole) {
        const updatedData = await getCallbacksCall(accessToken, userID, userRole);
        setCallbacks(updatedData.callbacks);
      }
    } catch (error) {
      toast.fromError(error);
    } finally {
      if (isEdit) {
        setIsUpdatingCallback(false);
      } else {
        setIsAddingCallback(false);
      }
    }
  };

  const updateCallbackCall = async (formValues: CallbackFormValues) => {
    if (!selectedEditCallback) {
      return;
    }
    await handleCallbackSubmit(formValues, selectedEditCallback.name, true);
  };

  const addNewCallbackCall = async (formValues: CallbackFormValues) => {
    const new_callback = formValues.callback;
    if (typeof new_callback !== "string" || !new_callback) {
      return;
    }
    await handleCallbackSubmit(formValues, new_callback, false);
  };

  const handleSelectedCallbackChange = (callbackName: string) => {
    setSelectedCallback(callbackName);
    const params = getDynamicParamsForCallback(callbackName, callbackConfigs);
    setSelectedCallbackParams(params);
  };

  const closeAddCallbackModal = () => {
    setShowAddCallbacksModal(false);
    setSelectedCallback(null);
    setSelectedCallbackParams([]);
  };

  const cancelAddCallback = () => {
    closeAddCallbackModal();
    addForm.reset();
  };

  const closeEditCallbackModal = () => {
    setShowEditCallback(false);
    setSelectedEditCallback(null);
    editForm.reset();
  };

  const bindSlackWebhook = (key: AlertType) => {
    const syncValue = (input: HTMLInputElement) => {
      if (slackForm.getValues(key) !== input.value) {
        setSlackValue(key, input.value);
      }
    };
    const handleInput = (event: React.FormEvent<HTMLInputElement>) => syncValue(event.currentTarget);
    return {
      name: key,
      onInput: handleInput,
      onChange: handleInput,
      ref(input: HTMLInputElement | null) {
        if (input) syncValue(input);
      },
    };
  };

  const saveAlerts = slackForm.handleSubmit(async (values) => {
    if (!accessToken || !alertToWebhooks) return;

    const payload = slackToPayload(values, webhooksReadOnly ? null : slackAlertTypes);

    try {
      await setCallbacksCall(accessToken, payload);
      toast.success(t("loggingAndAlerts.alertTypes.toasts.saved"));
    } catch (error) {
      toast.fromError(error);
    }
  });

  const handleDeleteCallback = (callback: any) => {
    setCallbackToDelete(callback);
    setShowDeleteConfirmModal(true);
  };

  const confirmDeleteCallback = async () => {
    if (!callbackToDelete || !accessToken) {
      return;
    }

    try {
      setIsDeletingCallback(true);
      await deleteCallback(accessToken, callbackToDelete.name);
      toast.success(t("loggingAndAlerts.loggingCallbacks.toasts.deleted", { name: callbackToDelete.name }));

      // Refresh the callbacks list
      if (userID && userRole) {
        const data = await getCallbacksCall(accessToken, userID, userRole);
        setCallbacks(data.callbacks);
      }

      setShowDeleteConfirmModal(false);
      setCallbackToDelete(null);
    } catch (error) {
      console.error("Failed to delete callback:", error);
      toast.fromError(error);
    } finally {
      setIsDeletingCallback(false);
    }
  };

  if (!accessToken) {
    return null;
  }

  return (
    <>
      <PageContent>
        <PageHeader>
          <PageHeaderTitle>
            <Bell />
            {t("shell.nav.items.loggingAndAlerts")}
          </PageHeaderTitle>
          <PageHeaderDescription>{t("shell.pageDescriptions.loggingAndAlerts")}</PageHeaderDescription>
        </PageHeader>
        {callbacksLoadFailed && (
          <Button variant="outline" onClick={() => setLoadAttempt((attempt) => attempt + 1)}>
            {t("loggingAndAlerts.alertTypes.retry")}
          </Button>
        )}
        <Tabs value={activeTab} onValueChange={(value) => setActiveTab(value as SettingsTab)} className="gap-6">
          <TabsList variant="line" className="max-w-full justify-start overflow-x-auto">
            <TabsTrigger value="logging-callbacks">{t("loggingAndAlerts.page.tabs.loggingCallbacks")}</TabsTrigger>
            <TabsTrigger value="cloudzero-cost-tracking">{t("loggingAndAlerts.page.tabs.cloudZero")}</TabsTrigger>
            <TabsTrigger value="alerting-types">{t("loggingAndAlerts.page.tabs.alertingTypes")}</TabsTrigger>
            <TabsTrigger value="alerting-settings">{t("loggingAndAlerts.page.tabs.alertingSettings")}</TabsTrigger>
            <TabsTrigger value="email-alerts">{t("loggingAndAlerts.page.tabs.emailAlerts")}</TabsTrigger>
            <TabsTrigger value="ms-teams-alerts">{t("loggingAndAlerts.page.tabs.msTeamsAlerts")}</TabsTrigger>
          </TabsList>
          <TabsContent value="logging-callbacks" keepMounted>
            <LoggingCallbacksTable
              callbacks={callbacks}
              availableCallbacks={allCallbacks}
              isLoading={isLoadingCallbacks}
              onAdd={() => setShowAddCallbacksModal(true)}
              onEdit={(cb) => {
                setSelectedEditCallback(cb);
                setShowEditCallback(true);
              }}
              onDelete={(cb) => handleDeleteCallback(cb)}
              onTest={async (cb) => {
                try {
                  await serviceHealthCheck(accessToken, cb.name);
                  toast.success(t("loggingAndAlerts.loggingCallbacks.toasts.healthCheckTriggered"));
                } catch (error) {
                  toast.fromError(parseErrorMessage(error));
                }
              }}
            />
          </TabsContent>
          <TabsContent value="cloudzero-cost-tracking" keepMounted>
            <div className="p-8">
              <CloudZeroCostTracking />
            </div>
          </TabsContent>
          <TabsContent value="alerting-types" keepMounted>
            <Card className="p-6">
              <p className="my-2">
                <Trans
                  i18nKey="loggingAndAlerts.alertTypes.intro"
                  components={{
                    docs: (
                      <a href="https://api.slack.com/messaging/webhooks" target="_blank" style={{ color: "blue" }} />
                    ),
                  }}
                />
              </p>
              {webhooksReadOnly && <p>{t("loggingAndAlerts.alertTypes.webhooksReadOnly")}</p>}
              {callbacksLoaded && !alertToWebhooks && (
                <p>
                  {[
                    SLACK_SERVICE.toUpperCase(),
                    t("loggingSettingsView.disabled"),
                    t("loggingAndAlerts.page.tabs.alertingSettings"),
                  ].join(". ")}
                </p>
              )}
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead></TableHead>
                    <TableHead></TableHead>
                    <TableHead>{t("loggingAndAlerts.alertTypes.columns.webhookUrl")}</TableHead>
                  </TableRow>
                </TableHeader>

                <TableBody>
                  {slackAlertTypes.map((key, index) => (
                    <TableRow key={index}>
                      <TableCell>
                        {key === "region_outage_alerts" && !premiumUser ? (
                          <Button className="flex items-center justify-center">
                            <a href="https://forms.gle/W3U4PZpJGFHWtHyA9" target="_blank">
                              {t("loggingAndAlerts.alertTypes.enterpriseFeature")}
                            </a>
                          </Button>
                        ) : (
                          <Switch
                            id="switch"
                            name="switch"
                            disabled={!alertToWebhooks}
                            checked={activeAlerts?.includes(key)}
                            onCheckedChange={() => handleSwitchChange(key)}
                          />
                        )}
                      </TableCell>
                      <TableCell className="whitespace-normal break-words">
                        <p>{t(alerts_to_UI_NAME[key])}</p>
                      </TableCell>
                      <TableCell>
                        <Input
                          {...bindSlackWebhook(key)}
                          disabled={!alertToWebhooks || webhooksReadOnly}
                          type="password"
                          defaultValue={alertToWebhooks?.[key] || catchAllWebhookURL}
                        />
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
              <Button size="xs" className="mt-2" disabled={!alertToWebhooks} onClick={saveAlerts}>
                {t("loggingAndAlerts.alertTypes.saveChanges")}
              </Button>

              <Button
                onClick={async () => {
                  try {
                    await serviceHealthCheck(accessToken, SLACK_SERVICE);
                    toast.success(t("loggingAndAlerts.alertTypes.toasts.testTriggered"));
                  } catch (error) {
                    toast.fromError(parseErrorMessage(error));
                  }
                }}
                className="mx-2"
              >
                {t("loggingAndAlerts.alertTypes.testAlerts")}
              </Button>
            </Card>
          </TabsContent>
          <TabsContent value="alerting-settings" keepMounted>
            <AlertingSettings accessToken={accessToken} premiumUser={premiumUser} />
          </TabsContent>
          <TabsContent value="email-alerts" keepMounted>
            <EmailSettings accessToken={accessToken} premiumUser={premiumUser} alerts={alerts} />
          </TabsContent>
          <TabsContent value="ms-teams-alerts" keepMounted>
            <MSTeamsSettings accessToken={accessToken} userID={userID} userRole={userRole} alerts={alerts} />
          </TabsContent>
        </Tabs>
      </PageContent>

      <Dialog open={showAddCallbacksModal} onOpenChange={(open) => !open && closeAddCallbackModal()}>
        <DialogContent className="max-h-[calc(100dvh-2rem)] overflow-y-auto sm:max-w-[800px]">
          <DialogHeader>
            <DialogTitle>{t("loggingAndAlerts.loggingCallbacks.addDialog.title")}</DialogTitle>
          </DialogHeader>
          <a
            href="https://docs.litellm.ai/docs/proxy/logging"
            className="mb-8 mt-4"
            target="_blank"
            style={{ color: "blue" }}
          >
            {" "}
            {t("loggingAndAlerts.loggingCallbacks.addDialog.docsLink")}
          </a>

          <FormProvider {...addForm}>
            <form onSubmit={addForm.handleSubmit(addNewCallbackCall)}>
              <CallbackSelector
                callbackConfigs={callbackConfigs}
                selectedCallback={selectedCallback}
                onCallbackChange={handleSelectedCallbackChange}
              />

              <DynamicParamsFields
                params={selectedCallbackParams}
                callbackConfigs={callbackConfigs}
                selectedCallback={selectedCallback}
              />

              <div className="flex justify-end space-x-3 pt-6 mt-6 border-t border-border">
                <Button type="button" variant="outline" onClick={cancelAddCallback} disabled={isAddingCallback}>
                  {t("loggingAndAlerts.loggingCallbacks.addDialog.cancel")}
                </Button>
                <Button type="submit" disabled={isAddingCallback}>
                  {isAddingCallback
                    ? t("loggingAndAlerts.loggingCallbacks.addDialog.submitting")
                    : t("loggingAndAlerts.loggingCallbacks.addDialog.submit")}
                </Button>
              </div>
            </form>
          </FormProvider>
        </DialogContent>
      </Dialog>

      <Dialog open={showEditCallback} onOpenChange={(open) => !open && closeEditCallbackModal()}>
        <DialogContent className="max-h-[calc(100dvh-2rem)] overflow-y-auto sm:max-w-[800px]">
          <DialogHeader>
            <DialogTitle>{t("loggingAndAlerts.loggingCallbacks.editDialog.title")}</DialogTitle>
          </DialogHeader>
          <FormProvider {...editForm}>
            <form onSubmit={editForm.handleSubmit(updateCallbackCall)}>
              {selectedEditCallback && (
                <>
                  <CallbackSelector
                    callbackConfigs={callbackConfigs}
                    selectedCallback={selectedEditCallback.name}
                    onCallbackChange={() => {}}
                    disabled={true}
                  />

                  <DynamicParamsFields
                    params={editParams}
                    callbackConfigs={callbackConfigs}
                    selectedCallback={selectedEditCallback.name}
                  />
                </>
              )}

              <div className="flex justify-end space-x-3 pt-6 mt-6 border-t border-border">
                <Button type="button" variant="outline" onClick={closeEditCallbackModal} disabled={isUpdatingCallback}>
                  {t("loggingAndAlerts.loggingCallbacks.editDialog.cancel")}
                </Button>
                <Button type="submit" disabled={isUpdatingCallback}>
                  {isUpdatingCallback
                    ? t("loggingAndAlerts.loggingCallbacks.editDialog.submitting")
                    : t("loggingAndAlerts.loggingCallbacks.editDialog.submit")}
                </Button>
              </div>
            </form>
          </FormProvider>
        </DialogContent>
      </Dialog>

      <DeleteResourceModal
        isOpen={showDeleteConfirmModal}
        title={t("loggingAndAlerts.loggingCallbacks.deleteDialog.title")}
        message={t("loggingAndAlerts.loggingCallbacks.deleteDialog.message")}
        resourceInformationTitle={t("loggingAndAlerts.loggingCallbacks.deleteDialog.infoTitle")}
        resourceInformation={[
          { label: t("loggingAndAlerts.loggingCallbacks.deleteDialog.callbackName"), value: callbackToDelete?.name },
          {
            label: t("loggingAndAlerts.loggingCallbacks.deleteDialog.mode"),
            value: callbackToDelete?.mode || "success",
          },
        ]}
        onCancel={() => {
          setShowDeleteConfirmModal(false);
          setCallbackToDelete(null);
        }}
        onOk={confirmDeleteCallback}
        confirmLoading={isDeletingCallback}
      />
    </>
  );
};

export default Settings;
