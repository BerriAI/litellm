import { PageContent } from "@/components/shared/Page";
import { PageHeader, PageHeaderTitle, PageHeaderDescription } from "@/components/shared/PageHeader";
import React, { useEffect, useRef, useState } from "react";
import { useController } from "react-hook-form";
import { useTranslation } from "react-i18next";
import {
  useDeleteGeneralSetting,
  useGeneralSettings,
  useUpdateGeneralSetting,
  type GeneralSettingsItem,
} from "@/app/(dashboard)/hooks/routerSettings/useGeneralSettings";
import { FormErrorAlert } from "@/components/shared/form/FormErrorAlert";
import { FormSubmitButton } from "@/components/shared/form/FormSubmitButton";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { InputGroup, InputGroupAddon, InputGroupInput } from "@/components/ui/input-group";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Route, Trash2 } from "lucide-react";
import { StatusBadge } from "@/components/shared/table_cells";
import { applyServerErrors } from "@/lib/forms/applyServerErrors";
import { useZodForm } from "@/lib/forms/useZodForm";
import { extractProxyErrorMessage } from "@/lib/http/client";

import RouterSettings from "@/components/router_settings";
import Fallbacks from "@/components/Settings/RouterSettings/Fallbacks/Fallbacks";
import RoutingGroups from "@/components/routing_groups";
import { RequestTagMappingsEditor, requestTagMappingsAreValid } from "./RequestTagMappings";
import { mapGeneralSetting, resetGeneralSetting, toGeneralSettingUpdate } from "./mapper";
import { GeneralSettingsRows, generalSettingsSchema } from "./schema";

const PROMPT_CACHING_TAB = "prompt_caching";
const ENABLE_ANTHROPIC_PROMPT_CACHING = "enable_anthropic_prompt_caching";
const ANTHROPIC_PROMPT_CACHING_TTL = "anthropic_prompt_caching_ttl";
const OPENAI_SYSTEM_MESSAGES_FIRST = "openai_system_messages_first";

const isOn = (value: GeneralSettingsItem["field_value"]) => value === true || value === "true";

interface GeneralSettingsPageProps {
  accessToken: string | null;
  userRole: string | null;
  userID: string | null;
}

export type generalSettingsItem = Omit<
  GeneralSettingsItem,
  "editable" | "source" | "premium_field" | "field_default_value"
> &
  Partial<Pick<GeneralSettingsItem, "editable" | "source" | "premium_field" | "field_default_value">>;

const NUMERIC_INPUT_WIDTH = "w-36";

const toNumericValue = (raw: string): number | null => (raw === "" ? null : Number(raw));

const toListValue = (raw: string): string[] | null => {
  const items = raw
    .split(",")
    .map((item) => item.trim())
    .filter((item) => item !== "");
  return items.length === 0 ? null : items;
};

const fromListValue = (value: GeneralSettingsItem["field_value"]): string =>
  Array.isArray(value) ? value.join(", ") : "";

const toStringValue = (value: GeneralSettingsItem["field_value"]): string => {
  if (typeof value === "string") return value;
  if (value == null) return "";
  return String(value);
};

const SettingStatusBadge: React.FC<{ storedInDb: boolean | null }> = ({ storedInDb }) => {
  const { t } = useTranslation();
  if (storedInDb === true) {
    return <StatusBadge tone="success" label={t("routerSettings.generalSettings.status.inDb")} />;
  }
  if (storedInDb === false) {
    return <StatusBadge tone="neutral" label={t("routerSettings.generalSettings.status.inConfig")} />;
  }
  return <StatusBadge tone="neutral" label={t("routerSettings.generalSettings.status.notSet")} />;
};

const ListSettingInput: React.FC<{
  fieldName: string;
  fieldValue: GeneralSettingsItem["field_value"];
  storedInDb: boolean | null;
  disabled: boolean;
  onChange: (fieldName: string, newValue: GeneralSettingsItem["field_value"]) => void;
}> = ({ fieldName, fieldValue, storedInDb, disabled, onChange }) => {
  const { t } = useTranslation();
  const formatted = fromListValue(fieldValue);
  const [text, setText] = useState(formatted);
  const prevStoredInDbRef = useRef(storedInDb);

  useEffect(() => {
    const storageChanged = prevStoredInDbRef.current !== storedInDb;
    prevStoredInDbRef.current = storedInDb;
    setText((prev) =>
      storageChanged || fromListValue(toListValue(prev)) !== formatted ? formatted : prev,
    );
  }, [formatted, storedInDb]);

  return (
    <Input
      aria-label={fieldName}
      disabled={disabled}
      placeholder={t("routerSettings.generalSettings.listPlaceholder")}
      value={text}
      onChange={(event) => {
        setText(event.target.value);
        onChange(fieldName, toListValue(event.target.value));
      }}
    />
  );
};

const SettingValueEditor: React.FC<{
  setting: generalSettingsItem;
  disabled?: boolean;
  onChange: (fieldName: string, newValue: GeneralSettingsItem["field_value"]) => void;
}> = ({ setting, disabled = false, onChange }) => {
  const { t } = useTranslation();
  if (setting.field_name === "request_tag_mappings") {
    return (
      <RequestTagMappingsEditor
        value={setting.field_value}
        disabled={disabled || setting.editable === false}
        onChange={(rules) => onChange(setting.field_name, rules)}
      />
    );
  }
  if (setting.field_type === "String") {
    return (
      <Input
        aria-label={setting.field_name}
        disabled={disabled}
        value={toStringValue(setting.field_value)}
        onChange={(event) => onChange(setting.field_name, event.target.value)}
      />
    );
  }
  if (setting.field_type === "Integer") {
    return (
      <Input
        type="number"
        step={1}
        disabled={disabled}
        className={NUMERIC_INPUT_WIDTH}
        value={setting.field_value == null ? "" : String(setting.field_value)}
        onChange={(event) => onChange(setting.field_name, toNumericValue(event.target.value))}
      />
    );
  }
  if (setting.field_type === "Boolean") {
    return (
      <Switch
        disabled={disabled}
        checked={setting.field_value === true || setting.field_value === "true"}
        onCheckedChange={(checked) => onChange(setting.field_name, checked)}
      />
    );
  }
  if (setting.field_type === "Float") {
    return (
      <Input
        type="number"
        min={0}
        max={1}
        step={0.05}
        disabled={disabled}
        className={NUMERIC_INPUT_WIDTH}
        value={setting.field_value == null ? "" : String(setting.field_value)}
        onChange={(event) => onChange(setting.field_name, toNumericValue(event.target.value))}
      />
    );
  }
  if (setting.field_type === "Dollar") {
    return (
      <InputGroup className={NUMERIC_INPUT_WIDTH}>
        <InputGroupAddon>$</InputGroupAddon>
        <InputGroupInput
          type="number"
          min={0.01}
          step={0.25}
          disabled={disabled}
          value={setting.field_value == null ? "" : String(setting.field_value)}
          onChange={(event) => onChange(setting.field_name, toNumericValue(event.target.value))}
        />
      </InputGroup>
    );
  }
  if (setting.field_type === "List") {
    return (
      <ListSettingInput
        fieldName={setting.field_name}
        fieldValue={setting.field_value}
        storedInDb={setting.stored_in_db}
        disabled={disabled}
        onChange={onChange}
      />
    );
  }
  if (setting.field_type === "Select") {
    return (
      <Select
        disabled={disabled}
        value={typeof setting.field_value === "string" ? setting.field_value : null}
        onValueChange={(newValue) => onChange(setting.field_name, newValue)}
      >
        <SelectTrigger className="min-w-32">
          <SelectValue placeholder={t("routerSettings.generalSettings.selectDefault")} />
        </SelectTrigger>
        <SelectContent>
          <SelectItem value={null}>{t("routerSettings.generalSettings.selectDefault")}</SelectItem>
          {(setting.field_options ?? []).map((option) => (
            <SelectItem key={option} value={option}>
              {option}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
    );
  }
  return null;
};

export const PromptCachingPanel: React.FC<{
  accessToken: string;
  settings: generalSettingsItem[];
  onChange: (fieldName: string, newValue: GeneralSettingsItem["field_value"]) => void;
  onSaved?: (fieldName: string) => void;
}> = ({ accessToken, settings, onChange, onSaved }) => {
  const { t } = useTranslation();
  const updateSetting = useUpdateGeneralSetting(accessToken);
  const deleteSetting = useDeleteGeneralSetting(accessToken);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [saved, setSaved] = useState(false);

  const enableSetting = settings.find((s) => s.field_name === ENABLE_ANTHROPIC_PROMPT_CACHING);
  const ttlSetting = settings.find((s) => s.field_name === ANTHROPIC_PROMPT_CACHING_TTL);
  const systemFirstSetting = settings.find((s) => s.field_name === OPENAI_SYSTEM_MESSAGES_FIRST);

  if (!enableSetting) {
    return null;
  }

  const enabled = isOn(enableSetting.field_value);
  const isSaving = updateSetting.isPending || deleteSetting.isPending;

  const persist = async (fieldName: string, value: GeneralSettingsItem["field_value"]) => {
    setErrorMessage(null);
    setSaved(false);
    onChange(fieldName, value);
    try {
      if (value === "" || value === null || value === undefined) {
        await deleteSetting.mutateAsync({ field_name: fieldName });
      } else {
        await updateSetting.mutateAsync({ field_name: fieldName, field_value: value });
      }
      onSaved?.(fieldName);
      setSaved(true);
    } catch (error) {
      setErrorMessage(extractProxyErrorMessage(error) ?? t("routerSettings.generalSettings.updateFailed"));
    }
  };

  return (
    <Card>
      <CardContent>
        <div className="flex items-center justify-between gap-4">
          <CardTitle>{t("routerSettings.promptCaching.title")}</CardTitle>
          {saved && !isSaving ? (
            <span role="status" className="text-sm text-muted-foreground">
              {t("routerSettings.generalSettings.saved")}
            </span>
          ) : null}
        </div>

        <FormErrorAlert message={errorMessage ?? undefined} className="mt-4" />

        <div className="mt-6 flex items-start justify-between gap-8">
          <div className="min-w-0 max-w-2xl">
            <p className="font-medium">{t("routerSettings.promptCaching.anthropicCaching")}</p>
            <p className="mt-1 break-words text-xs text-muted-foreground">{enableSetting.field_description}</p>
          </div>
          <Switch
            disabled={isSaving}
            checked={enabled}
            onCheckedChange={(checked) => void persist(ENABLE_ANTHROPIC_PROMPT_CACHING, checked)}
          />
        </div>

        {ttlSetting && (
          <div className="mt-6 flex items-start justify-between gap-8">
            <div className="min-w-0 max-w-2xl">
              <p className={`font-medium ${enabled ? "" : "text-muted-foreground"}`}>
                {t("routerSettings.promptCaching.cacheLifetime")}
              </p>
              <p className="mt-1 break-words text-xs text-muted-foreground">{ttlSetting.field_description}</p>
            </div>
            <Select
              disabled={!enabled || isSaving}
              value={typeof ttlSetting.field_value === "string" ? ttlSetting.field_value : null}
              onValueChange={(newValue) => void persist(ANTHROPIC_PROMPT_CACHING_TTL, newValue)}
            >
              <SelectTrigger className="min-w-40">
                <SelectValue placeholder={t("routerSettings.promptCaching.ttlDefault")} />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value={null}>{t("routerSettings.promptCaching.ttlDefault")}</SelectItem>
                {(ttlSetting.field_options ?? []).map((option) => (
                  <SelectItem key={option} value={option}>
                    {option}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
        )}

        {systemFirstSetting && (
          <div className="mt-6 flex items-start justify-between gap-8">
            <div className="min-w-0 max-w-2xl">
              <p className="font-medium">{t("routerSettings.promptCaching.systemMessagesFirst")}</p>
              <p className="mt-1 break-words text-xs text-muted-foreground">{systemFirstSetting.field_description}</p>
            </div>
            <Switch
              aria-label={t("routerSettings.promptCaching.systemMessagesFirst")}
              disabled={isSaving}
              checked={isOn(systemFirstSetting.field_value)}
              onCheckedChange={(checked) => void persist(OPENAI_SYSTEM_MESSAGES_FIRST, checked)}
            />
          </div>
        )}
      </CardContent>
    </Card>
  );
};

const GeneralSettings: React.FC<GeneralSettingsPageProps> = ({ accessToken, userRole, userID }) => {
  const { t } = useTranslation();
  const form = useZodForm(generalSettingsSchema, {
    defaultValues: { rows: new GeneralSettingsRows([]) },
    mode: "onTouched",
  });
  const { control, getValues, setValue, clearErrors } = form;
  const {
    field: {
      value: { items: generalSettings },
    },
  } = useController({ control, name: "rows" });

  const generalSettingsQuery = useGeneralSettings(accessToken);
  const updateSetting = useUpdateGeneralSetting(accessToken);
  const deleteSetting = useDeleteGeneralSetting(accessToken);

  const lastTokenRef = useRef<string | null>(null);
  const dirtyFieldsRef = useRef<Set<string>>(new Set());
  const pendingFieldsRef = useRef<Set<string>>(new Set());
  const [pendingFields, setPendingFields] = useState<Record<string, "update" | "reset" | undefined>>({});
  const [savedFields, setSavedFields] = useState<Record<string, boolean | undefined>>({});

  useEffect(() => {
    if (!accessToken || !generalSettingsQuery.data) {
      return;
    }
    const tokenChanged = lastTokenRef.current !== accessToken;
    lastTokenRef.current = accessToken;

    if (tokenChanged) {
      dirtyFieldsRef.current.clear();
      setValue("rows", new GeneralSettingsRows(generalSettingsQuery.data));
      return;
    }

    const currentRows = getValues().rows.items;
    const currentByName = new Map(currentRows.map((item) => [item.field_name, item]));
    const merged = generalSettingsQuery.data.map((freshItem) => {
      const keepLocal =
        dirtyFieldsRef.current.has(freshItem.field_name) || pendingFieldsRef.current.has(freshItem.field_name);
      const localItem = currentByName.get(freshItem.field_name);
      return keepLocal && localItem ? localItem : freshItem;
    });
    setValue("rows", new GeneralSettingsRows(merged));
  }, [accessToken, generalSettingsQuery.data, getValues, setValue]);

  const handleInputChange = (fieldName: string, newValue: GeneralSettingsItem["field_value"]) => {
    dirtyFieldsRef.current.add(fieldName);
    clearErrors("root.serverError");
    setSavedFields((prev) => (prev[fieldName] ? { ...prev, [fieldName]: undefined } : prev));
    setValue(
      "rows",
      mapGeneralSetting(generalSettings, fieldName, (setting) => ({ ...setting, field_value: newValue })),
    );
  };

  const handleResetField = async (fieldName: string) => {
    if (!accessToken || pendingFieldsRef.current.has(fieldName)) {
      return;
    }

    pendingFieldsRef.current.add(fieldName);
    setPendingFields((prev) => ({ ...prev, [fieldName]: "reset" }));
    setSavedFields((prev) => ({ ...prev, [fieldName]: undefined }));
    clearErrors("root.serverError");

    try {
      await deleteSetting.mutateAsync({ field_name: fieldName });
      dirtyFieldsRef.current.delete(fieldName);
      const latest = generalSettingsSchema.parse(getValues()).rows.items;
      setValue("rows", resetGeneralSetting(latest, fieldName));
      setSavedFields((prev) => ({ ...prev, [fieldName]: true }));
    } catch (error) {
      applyServerErrors(error, form, {
        fallbackMessage: t("routerSettings.generalSettings.resetFailed"),
      });
    } finally {
      pendingFieldsRef.current.delete(fieldName);
      setPendingFields((prev) => ({ ...prev, [fieldName]: undefined }));
    }
  };

  const handleUpdateField = async (fieldName: string) => {
    if (!accessToken || pendingFieldsRef.current.has(fieldName)) {
      return;
    }

    const snapshot = generalSettingsSchema.parse(getValues()).rows.items;
    const action = toGeneralSettingUpdate(snapshot, fieldName);

    if (action.kind !== "update") {
      if (action.kind === "reset") {
        await handleResetField(fieldName);
      }
      return;
    }

    pendingFieldsRef.current.add(fieldName);
    setPendingFields((prev) => ({ ...prev, [fieldName]: "update" }));
    setSavedFields((prev) => ({ ...prev, [fieldName]: undefined }));
    clearErrors("root.serverError");

    try {
      await updateSetting.mutateAsync({ field_name: fieldName, field_value: action.value });
      dirtyFieldsRef.current.delete(fieldName);
      const latest = generalSettingsSchema.parse(getValues()).rows.items;
      setValue(
        "rows",
        mapGeneralSetting(latest, fieldName, (setting) => ({ ...setting, stored_in_db: true })),
      );
      setSavedFields((prev) => ({ ...prev, [fieldName]: true }));
    } catch (error) {
      applyServerErrors(error, form, {
        fallbackMessage: t("routerSettings.generalSettings.updateFailed"),
      });
    } finally {
      pendingFieldsRef.current.delete(fieldName);
      setPendingFields((prev) => ({ ...prev, [fieldName]: undefined }));
    }
  };

  if (!accessToken) {
    return null;
  }

  return (
    <PageContent>
      <PageHeader>
        <PageHeaderTitle>
          <Route />
          {t("shell.nav.items.routerSettings")}
        </PageHeaderTitle>
        <PageHeaderDescription>{t("shell.pageDescriptions.routerSettings")}</PageHeaderDescription>
      </PageHeader>
      <Tabs defaultValue="loadbalancing" className="w-full gap-6">
        <TabsList variant="line" className="max-w-full justify-start overflow-x-auto">
          <TabsTrigger value="loadbalancing">{t("routerSettings.generalSettings.tabs.loadbalancing")}</TabsTrigger>
          <TabsTrigger value="routing-groups">{t("routerSettings.generalSettings.tabs.routingGroups")}</TabsTrigger>
          <TabsTrigger value="fallbacks">{t("routerSettings.generalSettings.tabs.fallbacks")}</TabsTrigger>
          <TabsTrigger value="prompt-caching">{t("routerSettings.generalSettings.tabs.promptCaching")}</TabsTrigger>
          <TabsTrigger value="general">{t("routerSettings.generalSettings.tabs.general")}</TabsTrigger>
        </TabsList>
        <TabsContent value="loadbalancing" keepMounted>
          <RouterSettings accessToken={accessToken} userRole={userRole} userID={userID} />
        </TabsContent>
        <TabsContent value="routing-groups" keepMounted>
          <RoutingGroups />
        </TabsContent>
        <TabsContent value="fallbacks" keepMounted>
          <Fallbacks accessToken={accessToken} userRole={userRole} userID={userID} />
        </TabsContent>
        <TabsContent value="prompt-caching" keepMounted>
          <PromptCachingPanel
            accessToken={accessToken}
            settings={generalSettings}
            onChange={handleInputChange}
            onSaved={(fieldName) => dirtyFieldsRef.current.delete(fieldName)}
          />
        </TabsContent>
        <TabsContent value="general" keepMounted>
          <Card>
            <CardContent>
              <FormErrorAlert message={form.formState.errors.root?.serverError?.message} className="mb-4" />
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>{t("routerSettings.generalSettings.columns.setting")}</TableHead>
                    <TableHead>{t("routerSettings.generalSettings.columns.value")}</TableHead>
                    <TableHead>{t("routerSettings.generalSettings.columns.status")}</TableHead>
                    <TableHead>{t("routerSettings.generalSettings.columns.action")}</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {generalSettings
                    .filter((value) => value.field_type !== "TypedDictionary" && value.field_tab !== PROMPT_CACHING_TAB)
                    .map((value) => {
                      const pendingAction = pendingFields[value.field_name];
                      const isRowPending = Boolean(pendingAction);
                      const isSaved = Boolean(savedFields[value.field_name]) && !isRowPending;
                      const isInvalidBaggageMapping =
                        value.field_name === "request_tag_mappings" &&
                        (value.editable === false || !requestTagMappingsAreValid(value.field_value));
                      const isUpdateDisabled = isRowPending || isInvalidBaggageMapping;

                      return (
                        <TableRow key={value.field_name}>
                          <TableCell className="whitespace-normal">
                            <p className="break-words">{value.field_name}</p>
                            <p className="mt-1 break-words text-xs italic text-muted-foreground">
                              {value.field_description}
                            </p>
                          </TableCell>
                          <TableCell>
                            <SettingValueEditor setting={value} disabled={isRowPending} onChange={handleInputChange} />
                          </TableCell>
                          <TableCell>
                            <SettingStatusBadge storedInDb={value.stored_in_db} />
                          </TableCell>
                          <TableCell>
                            <div className="flex items-center gap-2">
                              <FormSubmitButton
                                type="button"
                                isSubmitting={pendingAction === "update"}
                                disabled={isUpdateDisabled}
                                onClick={() => void handleUpdateField(value.field_name)}
                              >
                                {t("routerSettings.generalSettings.update")}
                              </FormSubmitButton>
                              {value.field_name === "request_tag_mappings" && value.editable === false ? null : (
                                <Button
                                  type="button"
                                  variant="ghost"
                                  size="icon-sm"
                                  aria-label={t("routerSettings.generalSettings.resetField", {
                                    field: value.field_name,
                                  })}
                                  disabled={isRowPending}
                                  onClick={() => void handleResetField(value.field_name)}
                                  className="text-destructive"
                                >
                                  <Trash2 className="h-4 w-4 shrink-0" />
                                </Button>
                              )}
                              {isSaved ? (
                                <span role="status" className="text-xs text-muted-foreground">
                                  {t("routerSettings.generalSettings.saved")}
                                </span>
                              ) : null}
                            </div>
                          </TableCell>
                        </TableRow>
                      );
                    })}
                </TableBody>
              </Table>
            </CardContent>
          </Card>
        </TabsContent>
      </Tabs>
    </PageContent>
  );
};

export default GeneralSettings;
