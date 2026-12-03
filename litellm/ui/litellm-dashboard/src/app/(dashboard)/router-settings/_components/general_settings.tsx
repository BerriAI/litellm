import { PageContent } from "@/components/shared/Page";
import { PageHeader, PageHeaderTitle, PageHeaderDescription } from "@/components/shared/PageHeader";
import React, { useEffect } from "react";
import { useController } from "react-hook-form";
import { useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { InputGroup, InputGroupAddon, InputGroupInput } from "@/components/ui/input-group";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { getGeneralSettingsCall, updateConfigFieldSetting, deleteConfigFieldSetting } from "@/components/networking";
import { Route, Trash2 } from "lucide-react";
import { StatusBadge } from "@/components/shared/table_cells";
import { useZodForm } from "@/lib/forms/useZodForm";

import RouterSettings from "@/components/router_settings";
import Fallbacks from "@/components/Settings/RouterSettings/Fallbacks/Fallbacks";
import RoutingGroups from "@/components/routing_groups";
import { RequestTagMappingsEditor, requestTagMappingsAreValid } from "./RequestTagMappings";
import { mapGeneralSetting, resetGeneralSetting, toGeneralSettingUpdate } from "./mapper";
import { GeneralSettingsRows, generalSettingsSchema } from "./schema";
import { MTLSClientAuthEditor, mtlsClientAuthIsValid } from "./MTLSClientAuth";

const PROMPT_CACHING_TAB = "prompt_caching";
const ENABLE_ANTHROPIC_PROMPT_CACHING = "enable_anthropic_prompt_caching";
const ANTHROPIC_PROMPT_CACHING_TTL = "anthropic_prompt_caching_ttl";
const OPENAI_SYSTEM_MESSAGES_FIRST = "openai_system_messages_first";

const isOn = (value: unknown) => value === true || value === "true";

interface GeneralSettingsPageProps {
  accessToken: string | null;
  userRole: string | null;
  userID: string | null;
}

export interface generalSettingsItem {
  field_name: string;
  field_type: string;
  field_value: any;
  field_description: string;
  stored_in_db: boolean | null;
  editable?: boolean;
  field_options?: string[] | null;
  field_tab?: string | null;
  field_default_value?: any;
}

const NUMERIC_INPUT_WIDTH = "w-36";

const settingIsReadOnly = (setting: generalSettingsItem) =>
  ["request_tag_mappings", "mtls_client_auth"].includes(setting.field_name) && setting.editable === false;

const settingCannotUpdate = (setting: generalSettingsItem) => {
  if (settingIsReadOnly(setting)) return true;
  if (setting.field_name === "mtls_client_auth") return !mtlsClientAuthIsValid(setting.field_value);
  if (setting.field_name === "request_tag_mappings") return !requestTagMappingsAreValid(setting.field_value);
  return false;
};

const toNumericValue = (raw: string): number | null => (raw === "" ? null : Number(raw));

const toListValue = (raw: string): string[] | null => {
  const items = raw
    .split(",")
    .map((item) => item.trim())
    .filter((item) => item !== "");
  return items.length === 0 ? null : items;
};

const fromListValue = (value: unknown): string => (Array.isArray(value) ? value.join(", ") : "");

const SettingValueEditor: React.FC<{
  setting: generalSettingsItem;
  onChange: (fieldName: string, newValue: any) => void;
}> = ({ setting, onChange }) => {
  const { t } = useTranslation();
  if (setting.field_name === "mtls_client_auth") {
    return (
      <MTLSClientAuthEditor
        value={setting.field_value}
        disabled={setting.editable === false}
        onChange={(config) => onChange(setting.field_name, config)}
      />
    );
  }
  if (setting.field_name === "request_tag_mappings") {
    return (
      <RequestTagMappingsEditor
        value={setting.field_value}
        disabled={setting.editable === false}
        onChange={(rules) => onChange(setting.field_name, rules)}
      />
    );
  }
  if (setting.field_type === "String") {
    return (
      <Input
        aria-label={setting.field_name}
        value={setting.field_value ?? ""}
        onChange={(event) => onChange(setting.field_name, event.target.value)}
      />
    );
  }
  if (setting.field_type === "Integer") {
    return (
      <Input
        type="number"
        step={1}
        className={NUMERIC_INPUT_WIDTH}
        value={setting.field_value ?? ""}
        onChange={(event) => onChange(setting.field_name, toNumericValue(event.target.value))}
      />
    );
  }
  if (setting.field_type === "Boolean") {
    return (
      <Switch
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
        className={NUMERIC_INPUT_WIDTH}
        value={setting.field_value ?? ""}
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
          value={setting.field_value ?? ""}
          onChange={(event) => onChange(setting.field_name, toNumericValue(event.target.value))}
        />
      </InputGroup>
    );
  }
  if (setting.field_type === "List") {
    return (
      <Input
        key={String(setting.stored_in_db)}
        aria-label={setting.field_name}
        placeholder={t("routerSettings.generalSettings.listPlaceholder")}
        defaultValue={fromListValue(setting.field_value)}
        onChange={(event) => onChange(setting.field_name, toListValue(event.target.value))}
      />
    );
  }
  if (setting.field_type === "Select") {
    return (
      <Select value={setting.field_value ?? null} onValueChange={(newValue) => onChange(setting.field_name, newValue)}>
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
  onChange: (fieldName: string, newValue: any) => void;
}> = ({ accessToken, settings, onChange }) => {
  const { t } = useTranslation();
  const enableSetting = settings.find((s) => s.field_name === ENABLE_ANTHROPIC_PROMPT_CACHING);
  const ttlSetting = settings.find((s) => s.field_name === ANTHROPIC_PROMPT_CACHING_TTL);
  const systemFirstSetting = settings.find((s) => s.field_name === OPENAI_SYSTEM_MESSAGES_FIRST);

  // The rows come from the same registry the General tab reads; if they
  // are not loaded yet there is nothing to render.
  if (!enableSetting) {
    return null;
  }

  const enabled = isOn(enableSetting.field_value);

  // Apply immediately: a toggle and a dropdown are direct controls, so there is
  // no separate Update button. Clearing the ttl resets it to the provider default.
  const persist = (fieldName: string, value: any) => {
    onChange(fieldName, value);
    if (value === "" || value === null || value === undefined) {
      deleteConfigFieldSetting(accessToken, fieldName);
    } else {
      updateConfigFieldSetting(accessToken, fieldName, value);
    }
  };

  return (
    <Card>
      <CardContent>
        <CardTitle>{t("routerSettings.promptCaching.title")}</CardTitle>

        <div className="mt-6 flex items-start justify-between gap-8">
          <div className="min-w-0 max-w-2xl">
            <p className="font-medium">{t("routerSettings.promptCaching.anthropicCaching")}</p>
            <p className="mt-1 break-words text-xs text-muted-foreground">{enableSetting.field_description}</p>
          </div>
          <Switch checked={enabled} onCheckedChange={(checked) => persist(ENABLE_ANTHROPIC_PROMPT_CACHING, checked)} />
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
              disabled={!enabled}
              value={ttlSetting.field_value ?? null}
              onValueChange={(newValue) => persist(ANTHROPIC_PROMPT_CACHING_TTL, newValue)}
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
              checked={isOn(systemFirstSetting.field_value)}
              onCheckedChange={(checked) => persist(OPENAI_SYSTEM_MESSAGES_FIRST, checked)}
            />
          </div>
        )}
      </CardContent>
    </Card>
  );
};

const GeneralSettings: React.FC<GeneralSettingsPageProps> = ({ accessToken, userRole, userID }) => {
  const { t } = useTranslation();
  const { control, getValues, setValue } = useZodForm(generalSettingsSchema, {
    defaultValues: { rows: new GeneralSettingsRows([]) },
  });
  const {
    field: {
      value: { items: generalSettings },
    },
  } = useController({ control, name: "rows" });

  useEffect(() => {
    if (!accessToken) {
      return;
    }
    getGeneralSettingsCall(accessToken).then((data) => {
      setValue("rows", new GeneralSettingsRows(data));
    });
  }, [accessToken, setValue]);

  const handleInputChange = (fieldName: string, newValue: unknown) => {
    setValue(
      "rows",
      mapGeneralSetting(generalSettings, fieldName, (setting) => ({ ...setting, field_value: newValue })),
    );
  };

  const handleUpdateField = async (fieldName: string) => {
    if (!accessToken) {
      return;
    }

    const snapshot = generalSettingsSchema.parse(getValues()).rows.items;
    const action = toGeneralSettingUpdate(snapshot, fieldName);

    if (action.kind !== "update") {
      if (action.kind === "reset" || fieldName === "mtls_client_auth") handleResetField(fieldName);
      return;
    }
    try {
      await updateConfigFieldSetting(accessToken, fieldName, action.value);
      setValue(
        "rows",
        mapGeneralSetting(snapshot, fieldName, (setting) => ({ ...setting, stored_in_db: true })),
      );
    } catch (error) {
      // do something
    }
  };

  const handleResetField = (fieldName: string) => {
    if (!accessToken) {
      return;
    }

    try {
      const snapshot = generalSettingsSchema.parse(getValues()).rows.items;
      deleteConfigFieldSetting(accessToken, fieldName);
      setValue("rows", resetGeneralSetting(snapshot, fieldName));
    } catch (error) {
      // do something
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
          <PromptCachingPanel accessToken={accessToken} settings={generalSettings} onChange={handleInputChange} />
        </TabsContent>
        <TabsContent value="general" keepMounted>
          <Card>
            <CardContent>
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
                    .map((value, index) => (
                      <TableRow key={index}>
                        <TableCell className="whitespace-normal">
                          <p className="break-words">{value.field_name}</p>
                          <p
                            style={{
                              fontSize: "0.65rem",
                              color: "#808080",
                              fontStyle: "italic",
                            }}
                            className="mt-1 break-words"
                          >
                            {value.field_description}
                          </p>
                        </TableCell>
                        <TableCell>
                          <SettingValueEditor setting={value} onChange={handleInputChange} />
                        </TableCell>
                        <TableCell>
                          {value.stored_in_db == true ? (
                            <StatusBadge tone="success" label={t("routerSettings.generalSettings.status.inDb")} />
                          ) : value.stored_in_db == false ? (
                            <StatusBadge tone="neutral" label={t("routerSettings.generalSettings.status.inConfig")} />
                          ) : (
                            <StatusBadge tone="neutral" label={t("routerSettings.generalSettings.status.notSet")} />
                          )}
                        </TableCell>
                        <TableCell>
                          <Button
                            disabled={settingCannotUpdate(value)}
                            onClick={() => handleUpdateField(value.field_name)}
                          >
                            {t("routerSettings.generalSettings.update")}
                          </Button>
                          {settingIsReadOnly(value) ? null : (
                            <span
                              onClick={() => handleResetField(value.field_name)}
                              className="inline-flex shrink-0 cursor-pointer items-center justify-center px-1.5 py-1.5 text-destructive"
                            >
                              <Trash2 className="h-5 w-5 shrink-0" />
                            </span>
                          )}
                        </TableCell>
                      </TableRow>
                    ))}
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
