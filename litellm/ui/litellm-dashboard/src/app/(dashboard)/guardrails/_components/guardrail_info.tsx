import { displayTimestamp } from "@/i18n/displayDate";
import {
  getGuardrailInfo,
  getGuardrailProviderSpecificParams,
  getGuardrailUISettings,
  updateGuardrailCall,
} from "@/components/networking";
import { copyToClipboard as utilCopyToClipboard } from "@/utils/dataUtils";

import { ArrowLeft, Ban, CheckIcon, Code, CopyIcon, EyeOff, Info } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Card } from "@/components/ui/card";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import type { ParseKeys } from "i18next";
import React, { useCallback, useEffect, useLayoutEffect, useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { useZodForm } from "@/lib/forms/useZodForm";
import { ApiError } from "@/lib/http/client";
import { toast } from "@/lib/toast";
import { MultiSelect } from "@/components/shared/MultiSelect";
import { Logo } from "@/components/molecules/logo/Logo";
import { FieldGroup } from "@/components/ui/field";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Separator } from "@/components/ui/separator";
import { Textarea } from "@/components/ui/textarea";
import { SimpleTooltip, TooltipProvider } from "@/components/ui/tooltip";
import {
  asText,
  GuardrailField,
  labelWithHint,
  type GuardrailFormValues,
  LoggingOnlyScopeField,
  SkipMessageSelect,
} from "./GuardrailFormField";
import ContentFilterManager from "./content_filter/ContentFilterManager";
import CustomCodeModal, { EditGuardrailData } from "./custom_code/CustomCodeModal";
import { GuardrailSettingsActions } from "./GuardrailSettingsActions";
import { GuardrailModeCard } from "./GuardrailModeDisplay";
import { GuardrailReadOnlyDetails } from "./GuardrailReadOnlyDetails";
import {
  formatGuardrailMode,
  getGuardrailLogoAndName,
  getGuardrailModeOptions,
  getSupportedModesForProvider,
  guardrail_provider_map,
  ordinaryGuardrailModes,
  streamScopeByModeFromConfig,
  supportsDirectionalLoggingOnlyScope,
  toModeArray,
  type GuardrailStreamScope,
} from "./guardrail_info_helpers";
import { buildGuardrailUpdatePayload, guardrailInfoToFormValues } from "./guardrailInfoMapper";
import { createGuardrailInfoSchema } from "./guardrailInfoSchema";
import { GuardrailStreamScopeCaption, StreamScopeFormField } from "./StreamScopeFields";
import GuardrailOptionalParams from "./guardrail_optional_params";
import GuardrailProviderFields from "./guardrail_provider_fields";
import PiiConfiguration from "./pii_configuration";
import ToolPermissionRulesEditor, { ToolPermissionConfig } from "./tool_permission/ToolPermissionRulesEditor";

const DEFAULT_ON_ITEMS: readonly { labelKey: ParseKeys; value: boolean }[] = [
  { labelKey: "guardrails.info.settings.defaultOnOptions.yes", value: true },
  { labelKey: "guardrails.info.settings.defaultOnOptions.no", value: false },
];

const SectionHeading: React.FC<{ children: React.ReactNode }> = ({ children }) => (
  <div className="my-6 flex items-center gap-3">
    <span className="shrink-0 text-sm font-medium text-foreground">{children}</span>
    <Separator className="flex-1" />
  </div>
);

export interface GuardrailInfoProps {
  guardrailId: string;
  onClose: () => void;
  onDeleted: () => void;
  accessToken: string | null;
  isAdmin: boolean;
  canEditMode?: boolean;
}

const GuardrailInfoView: React.FC<GuardrailInfoProps> = (props) => {
  const { guardrailId, onClose, onDeleted, accessToken, isAdmin, canEditMode } = props;
  const { t, i18n: locale } = useTranslation();
  const [guardrailData, setGuardrailData] = useState<any>(null);
  const [guardrailProviderSpecificParams, setGuardrailProviderSpecificParams] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [isEditing, setIsEditing] = useState(false);
  const guardrailProvider = guardrailData?.litellm_params?.guardrail ?? null;
  const schema = useMemo(
    () =>
      createGuardrailInfoSchema({
        guardrailProvider,
        providerParams: guardrailProviderSpecificParams,
        t,
      }),
    [guardrailProvider, guardrailProviderSpecificParams, t],
  );
  const form = useZodForm(schema, { defaultValues: {} });
  const [selectedPiiEntities, setSelectedPiiEntities] = useState<string[]>([]);
  const [selectedPiiActions, setSelectedPiiActions] = useState<{ [key: string]: string }>({});
  const [guardrailSettings, setGuardrailSettings] = useState<{
    supported_entities: string[];
    supported_actions: string[];
    pii_entity_categories: Array<{
      category: string;
      entities: string[];
    }>;
    supported_modes: string[];
    supported_modes_by_provider?: Record<string, string[]>;
    providers_without_directional_logging_only_scope?: string[];
    content_filter_settings?: {
      prebuilt_patterns: Array<{
        name: string;
        display_name: string;
        category: string;
        description: string;
      }>;
      pattern_categories: string[];
      supported_actions: string[];
      content_categories?: Array<{
        name: string;
        display_name: string;
        description: string;
        default_action: string;
      }>;
    };
  } | null>(null);
  const [copiedStates, setCopiedStates] = useState<Record<string, boolean>>({});
  const [hasUnsavedContentFilterChanges, setHasUnsavedContentFilterChanges] = useState(false);
  const emptyToolPermissionConfig: ToolPermissionConfig = {
    rules: [],
    default_action: "deny",
    on_disallowed_action: "block",
    violation_message_template: "",
  };
  const [toolPermissionConfig, setToolPermissionConfig] = useState<ToolPermissionConfig>(emptyToolPermissionConfig);
  const [toolPermissionDirty, setToolPermissionDirty] = useState(false);
  const [customCodeModalVisible, setCustomCodeModalVisible] = useState(false);
  const directionalScopeSupported = supportsDirectionalLoggingOnlyScope(guardrailSettings, guardrailProvider);
  const storedMode: unknown = guardrailData?.litellm_params?.mode;
  const storedModes = ordinaryGuardrailModes(storedMode);
  const supportedModes = getSupportedModesForProvider(guardrailSettings, guardrailProvider);
  const fixedMode = supportedModes?.length === 1 && storedModes?.length === 1 && supportedModes[0] === storedModes[0];
  const editableModes = canEditMode && storedModes && !fixedMode ? supportedModes : undefined;
  const draftMode = form.watch("mode") ?? storedMode;
  const { dirtyFields } = form.formState;

  // Content Filter data ref (managed by ContentFilterManager)
  const contentFilterDataRef = React.useRef<{
    patterns: any[];
    blockedWords: any[];
    categories: any[];
    competitorIntentEnabled?: boolean;
    competitorIntentConfig?: any;
  }>({
    patterns: [],
    blockedWords: [],
    categories: [],
  });

  // Memoize onDataChange callback to prevent unnecessary re-renders
  const handleContentFilterDataChange = useCallback(
    (
      patterns: any[],
      blockedWords: any[],
      categories: any[],
      competitorIntentEnabled?: boolean,
      competitorIntentConfig?: any,
    ) => {
      contentFilterDataRef.current = {
        patterns,
        blockedWords,
        categories: categories || [],
        competitorIntentEnabled,
        competitorIntentConfig,
      };
    },
    [],
  );

  const fetchGuardrailInfo = async () => {
    try {
      setLoading(true);
      if (!accessToken) return;
      const response = await getGuardrailInfo(accessToken, guardrailId);
      setGuardrailData(response);

      // Initialize PII configuration from guardrail data
      if (response.litellm_params?.pii_entities_config) {
        const piiConfig = response.litellm_params.pii_entities_config;

        // Clear previous selections
        setSelectedPiiEntities([]);
        setSelectedPiiActions({});

        // Only if there are entities configured
        if (Object.keys(piiConfig).length > 0) {
          const entities: string[] = [],
            actions: { [key: string]: string } = {};

          Object.entries(piiConfig).forEach(([entity, action]: [string, any]) => {
            entities.push(entity);
            actions[entity] = typeof action === "string" ? action : "MASK";
          });

          setSelectedPiiEntities(entities);
          setSelectedPiiActions(actions);
        }
      } else {
        // Clear selections if no PII config exists
        setSelectedPiiEntities([]);
        setSelectedPiiActions({});
      }
    } catch (error) {
      toast.fromError(t("guardrails.info.toasts.loadFailed"));
      console.error("Error fetching guardrail info:", error);
    } finally {
      setLoading(false);
    }
  };

  const fetchGuardrailProviderSpecificParams = async () => {
    try {
      if (!accessToken) return;
      const response = await getGuardrailProviderSpecificParams(accessToken);
      setGuardrailProviderSpecificParams(response);
    } catch (error) {
      console.error("Error fetching guardrail provider specific params:", error);
    }
  };

  const fetchGuardrailUISettings = async () => {
    try {
      if (!accessToken) return;
      const uiSettings = await getGuardrailUISettings(accessToken);
      setGuardrailSettings(uiSettings);
    } catch (error) {
      console.error("Error fetching guardrail UI settings:", error);
    }
  };

  useEffect(() => {
    fetchGuardrailProviderSpecificParams();
  }, [accessToken]);

  useEffect(() => {
    fetchGuardrailInfo();
    fetchGuardrailUISettings();
  }, [guardrailId, accessToken]);

  const { setValue } = form;

  useEffect(() => {
    if (!guardrailData) return;
    const mapped = guardrailInfoToFormValues(guardrailData);
    Object.entries(mapped).forEach(([key, value]) => {
      setValue(key, value);
    });
  }, [guardrailData, setValue]);

  const resetToolPermissionEditor = useCallback(() => {
    if (guardrailData?.litellm_params?.guardrail === "tool_permission") {
      setToolPermissionConfig({
        rules: (guardrailData.litellm_params?.rules as ToolPermissionConfig["rules"]) || [],
        default_action: (
          (guardrailData.litellm_params?.default_action || "deny") as ToolPermissionConfig["default_action"]
        ).toLowerCase() as ToolPermissionConfig["default_action"],
        on_disallowed_action: (
          (guardrailData.litellm_params?.on_disallowed_action ||
            "block") as ToolPermissionConfig["on_disallowed_action"]
        ).toLowerCase() as ToolPermissionConfig["on_disallowed_action"],
        violation_message_template: guardrailData.litellm_params?.violation_message_template || "",
      });
    } else {
      setToolPermissionConfig(emptyToolPermissionConfig);
    }
    setToolPermissionDirty(false);
  }, [guardrailData]);

  useEffect(() => {
    resetToolPermissionEditor();
  }, [resetToolPermissionEditor]);

  const handlePiiEntitySelect = (entity: string) => {
    setSelectedPiiEntities((prev) => {
      if (prev.includes(entity)) {
        return prev.filter((e) => e !== entity);
      } else {
        return [...prev, entity];
      }
    });
  };

  const handlePiiActionSelect = (entity: string, action: string) => {
    setSelectedPiiActions((prev) => ({
      ...prev,
      [entity]: action,
    }));
  };

  const handleGuardrailUpdate = async (values: GuardrailFormValues) => {
    try {
      if (!accessToken) return;

      const selected = toModeArray(values.mode);
      const changedModes =
        editableModes?.length &&
        storedModes &&
        (selected.some((mode) => !storedModes.includes(mode)) || storedModes.some((mode) => !selected.includes(mode)))
          ? selected
          : undefined;
      const unsupported = changedModes?.filter((mode) => !editableModes?.includes(mode));
      if (changedModes?.length === 0 || unsupported?.length) {
        form.setError("mode", {
          message: unsupported?.length
            ? t("guardrails.addForm.fields.mode.unsupported", { modes: unsupported.join(", ") })
            : t("guardrails.addForm.fields.mode.required"),
        });
        return;
      }
      const updateParams = {
        values,
        changedModes,
        dirtyFields,
        guardrailData,
        selectedPiiEntities,
        selectedPiiActions,
        hasUnsavedContentFilterChanges,
        contentFilterData: contentFilterDataRef.current,
        toolPermissionConfig,
        toolPermissionDirty,
        guardrailProviderSpecificParams,
      };
      const updateData = buildGuardrailUpdatePayload(updateParams);

      if (!updateData) {
        toast.info(t("guardrails.info.toasts.noChanges"));
        setIsEditing(false);
        return;
      }

      await updateGuardrailCall(accessToken, guardrailId, updateData);
      toast.success(t("guardrails.info.toasts.updated"));
      setHasUnsavedContentFilterChanges(false);
      fetchGuardrailInfo();
      setIsEditing(false);
    } catch (error) {
      console.error("Error updating guardrail:", error);
      toast.fromError(
        error instanceof ApiError && error.status === 422 ? error : t("guardrails.info.toasts.updateFailed"),
      );
    }
  };

  // antd re-read onFinish at validation-resolution time, so a submit fired by the same click that
  // updated state saw that state; a captured handler would not.
  const submitRef = React.useRef(handleGuardrailUpdate);
  useLayoutEffect(() => {
    submitRef.current = handleGuardrailUpdate;
  });
  const submitLatest = useCallback((values: GuardrailFormValues) => submitRef.current(values), []);

  if (loading) {
    return <div className="p-4">{t("guardrails.info.loading")}</div>;
  }

  const backButton = (
    <Button variant="ghost" onClick={onClose} className="mb-4">
      <ArrowLeft className="w-4 h-4" />
      {t("guardrails.info.back")}
    </Button>
  );

  if (!guardrailData) {
    return (
      <div className="p-4">
        {backButton}
        {t("guardrails.info.notFound")}
      </div>
    );
  }

  const formatDate = (dateString?: string) =>
    dateString ? displayTimestamp(new Date(dateString), locale.language) : "-";

  // Format the provider display name and logo
  const { logo, displayName } = getGuardrailLogoAndName(guardrailData.litellm_params?.guardrail || "");

  const copyToClipboard = async (text: string | null | undefined, key: string) => {
    const success = await utilCopyToClipboard(text);
    if (success) {
      setCopiedStates((prev) => ({ ...prev, [key]: true }));
      setTimeout(() => {
        setCopiedStates((prev) => ({ ...prev, [key]: false }));
      }, 2000);
    }
  };

  const isConfigGuardrail = guardrailData.guardrail_definition_location === "config";

  return (
    <div className="p-4">
      <div>
        {backButton}
        <h1 className="text-2xl font-semibold">{guardrailData.guardrail_name || t("guardrails.info.unnamed")}</h1>
        <div className="flex items-center cursor-pointer">
          <p className="text-muted-foreground font-mono">{guardrailData.guardrail_id}</p>

          <Button
            variant="ghost"
            size="icon-xs"
            onClick={() => copyToClipboard(guardrailData.guardrail_id, "guardrail-id")}
            className={`left-2 z-raised transition-all duration-200 ${
              copiedStates["guardrail-id"]
                ? "text-success bg-success/10 border-success/20"
                : "text-muted-foreground hover:text-foreground hover:bg-muted"
            }`}
          >
            {copiedStates["guardrail-id"] ? <CheckIcon size={12} /> : <CopyIcon size={12} />}
          </Button>
        </div>
      </div>

      <Tabs defaultValue="overview">
        <TabsList variant="line" className="mb-4 h-auto w-full justify-start rounded-none border-b p-0">
          <TabsTrigger value="overview" className="flex-none rounded-none px-4 py-2">
            {t("guardrails.info.tabs.overview")}
          </TabsTrigger>
          {isAdmin && (
            <TabsTrigger value="settings" className="flex-none rounded-none px-4 py-2">
              {t("guardrails.info.tabs.settings")}
            </TabsTrigger>
          )}
        </TabsList>

        <div>
          {/* Overview Panel */}
          <TabsContent value="overview" keepMounted>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-6">
              <Card className="block p-6">
                <p>{t("guardrails.info.overview.provider")}</p>
                <div className="mt-2 flex items-center space-x-2">
                  <Logo src={logo} label={displayName} className="w-6 h-6" />
                  <h3 className="text-lg font-medium">{displayName}</h3>
                </div>
              </Card>

              <GuardrailModeCard litellmParams={guardrailData.litellm_params} />
              <GuardrailStreamScopeCaption raw={guardrailData.litellm_params?.stream_scope} />

              <Card className="block p-6">
                <p>{t("guardrails.info.overview.createdAt")}</p>
                <div className="mt-2">
                  <h3 className="text-lg font-medium">{formatDate(guardrailData.created_at)}</h3>
                  <p>
                    {t("guardrails.info.overview.lastUpdated")} {formatDate(guardrailData.updated_at)}
                  </p>
                </div>
              </Card>
            </div>

            {guardrailData.litellm_params?.pii_entities_config &&
              Object.keys(guardrailData.litellm_params.pii_entities_config).length > 0 && (
                <Card className="block mt-6 p-6">
                  <div className="flex justify-between items-center">
                    <p className="font-medium">{t("guardrails.info.overview.piiProtection")}</p>
                    <Badge variant="secondary">
                      {Object.keys(guardrailData.litellm_params.pii_entities_config).length}{" "}
                      {t("guardrails.info.overview.piiEntitiesConfigured", {
                        count: Object.keys(guardrailData.litellm_params.pii_entities_config).length,
                      })}
                    </Badge>
                  </div>
                </Card>
              )}

            {guardrailData.litellm_params?.pii_entities_config &&
              Object.keys(guardrailData.litellm_params.pii_entities_config).length > 0 && (
                <Card className="block mt-6 p-6">
                  <p className="mb-4 text-lg font-semibold">{t("guardrails.info.overview.piiEntityConfiguration")}</p>
                  <div className="border rounded-lg overflow-hidden shadow-xs">
                    <div className="bg-muted px-5 py-3 border-b flex">
                      <p className="flex-1 font-semibold text-foreground">{t("guardrails.info.overview.entityType")}</p>
                      <p className="flex-1 font-semibold text-foreground">
                        {t("guardrails.info.overview.configuration")}
                      </p>
                    </div>
                    <div className="max-h-[400px] overflow-y-auto">
                      {Object.entries(guardrailData.litellm_params?.pii_entities_config).map(([key, value]) => (
                        <div key={key} className="px-5 py-3 flex border-b hover:bg-muted/50 transition-colors">
                          <p className="flex-1 font-medium text-foreground">{key}</p>
                          <p className="flex-1">
                            <span
                              className={`inline-flex items-center gap-1.5 ${
                                value === "MASK" ? "text-info" : "text-destructive"
                              }`}
                            >
                              {value === "MASK" ? <EyeOff className="size-3.5" /> : <Ban className="size-3.5" />}
                              {String(value)}
                            </span>
                          </p>
                        </div>
                      ))}
                    </div>
                  </div>
                </Card>
              )}

            {guardrailData.litellm_params?.guardrail === "tool_permission" && (
              <Card className="block mt-6 p-6">
                <ToolPermissionRulesEditor value={toolPermissionConfig} disabled />
              </Card>
            )}

            {/* Custom Code Display */}
            {guardrailData.litellm_params?.guardrail === "custom_code" && guardrailData.litellm_params?.custom_code && (
              <Card className="block mt-6 p-6">
                <div className="flex justify-between items-center mb-4">
                  <div className="flex items-center gap-2">
                    <Code className="text-info" />
                    <p className="font-medium text-lg">{t("guardrails.info.overview.customCode")}</p>
                  </div>
                  {isAdmin && !isConfigGuardrail && (
                    <Button variant="outline" size="sm" onClick={() => setCustomCodeModalVisible(true)}>
                      <Code />
                      {t("guardrails.info.overview.editCode")}
                    </Button>
                  )}
                </div>
                <div className="relative rounded-lg overflow-hidden border border-gray-700 bg-[#1e1e1e]">
                  <pre
                    className="p-4 text-sm text-gray-200 overflow-x-auto"
                    style={{ fontFamily: "'Fira Code', 'Monaco', 'Consolas', monospace" }}
                  >
                    <code>{guardrailData.litellm_params.custom_code}</code>
                  </pre>
                </div>
              </Card>
            )}

            {/* Content Filter Configuration Display */}
            <ContentFilterManager
              guardrailData={guardrailData}
              guardrailSettings={guardrailSettings}
              isEditing={false}
              accessToken={accessToken}
            />
          </TabsContent>

          {/* Settings Panel (only for admins) */}
          {isAdmin && (
            <TabsContent value="settings" keepMounted>
              <Card className="block p-6">
                <div className="flex items-center gap-2 mb-4">
                  <h3 className="mr-auto text-lg font-medium">{t("guardrails.info.settings.heading")}</h3>
                  {isConfigGuardrail && (
                    <SimpleTooltip content={t("guardrails.info.settings.configTooltip")}>
                      <Info
                        role="img"
                        aria-label={t("guardrails.info.settings.configDetailsLabel")}
                        className="size-4 text-muted-foreground"
                      />
                    </SimpleTooltip>
                  )}
                  <GuardrailSettingsActions
                    guardrail={guardrailData}
                    isEditing={isEditing}
                    onEdit={() => setIsEditing(true)}
                    onEditCode={() => setCustomCodeModalVisible(true)}
                    accessToken={accessToken}
                    onDeleted={onDeleted}
                  />
                </div>

                {isEditing ? (
                  <TooltipProvider>
                    {/* eslint-disable-next-line react-hooks/refs -- latest-handler ref, read only after validation resolves */}
                    <form onSubmit={form.handleSubmit(submitLatest)}>
                      <FieldGroup>
                        <GuardrailField
                          control={form.control}
                          name="guardrail_name"
                          label={t("guardrails.info.settings.nameLabel")}
                        >
                          {({ ref, value, ...field }) => (
                            <Input
                              {...field}
                              ref={ref}
                              value={asText(value)}
                              placeholder={t("guardrails.info.settings.namePlaceholder")}
                            />
                          )}
                        </GuardrailField>

                        <GuardrailField
                          control={form.control}
                          name="default_on"
                          label={t("guardrails.info.settings.defaultOnLabel")}
                        >
                          {({ id, value, onChange, "aria-invalid": ariaInvalid, "aria-describedby": describedBy }) => (
                            <Select
                              items={DEFAULT_ON_ITEMS.map(({ labelKey, value }) => ({ label: t(labelKey), value }))}
                              value={typeof value === "boolean" ? value : null}
                              onValueChange={(next: boolean | null) => onChange(next)}
                            >
                              <SelectTrigger
                                id={id}
                                aria-invalid={ariaInvalid}
                                aria-describedby={describedBy}
                                className="w-full"
                              >
                                <SelectValue placeholder={t("guardrails.info.settings.defaultOnPlaceholder")} />
                              </SelectTrigger>
                              <SelectContent>
                                <SelectItem value={true}>
                                  {t("guardrails.info.settings.defaultOnOptions.yes")}
                                </SelectItem>
                                <SelectItem value={false}>
                                  {t("guardrails.info.settings.defaultOnOptions.no")}
                                </SelectItem>
                              </SelectContent>
                            </Select>
                          )}
                        </GuardrailField>

                        {editableModes?.length ? (
                          <GuardrailField
                            control={form.control}
                            name="mode"
                            label={labelWithHint(
                              t("guardrails.addForm.fields.mode.label"),
                              t("guardrails.addForm.fields.mode.hint"),
                            )}
                          >
                            {({ id, value, onChange, "aria-describedby": describedBy }) => (
                              <MultiSelect
                                id={id}
                                aria-describedby={describedBy}
                                options={getGuardrailModeOptions(editableModes, t)}
                                value={toModeArray(value)}
                                onValueChange={(modes) => {
                                  setValue("stream_scope_by_mode", {
                                    ...streamScopeByModeFromConfig(guardrailData.litellm_params?.stream_scope, modes),
                                    ...(form.getValues("stream_scope_by_mode") as Record<string, GuardrailStreamScope>),
                                  });
                                  onChange(modes);
                                }}
                                placeholder=""
                              />
                            )}
                          </GuardrailField>
                        ) : (
                          <div>
                            <p className="font-medium">{t("guardrails.modeDisplay.mode")}</p>
                            <p>{formatGuardrailMode(storedMode) || "-"}</p>
                          </div>
                        )}
                        <StreamScopeFormField control={form.control} modes={toModeArray(draftMode)} />

                        <GuardrailField
                          control={form.control}
                          name="skip_system_message_choice"
                          label={labelWithHint(
                            t("guardrails.info.settings.skipSystemMessagesLabel"),
                            t("guardrails.info.settings.skipSystemMessagesHint"),
                          )}
                        >
                          {(fieldControl) => <SkipMessageSelect control={fieldControl} />}
                        </GuardrailField>

                        <GuardrailField
                          control={form.control}
                          name="skip_tool_message_choice"
                          label={labelWithHint(
                            t("guardrails.info.settings.skipToolMessagesLabel"),
                            t("guardrails.info.settings.skipToolMessagesHint"),
                          )}
                        >
                          {(fieldControl) => <SkipMessageSelect control={fieldControl} />}
                        </GuardrailField>
                        <LoggingOnlyScopeField
                          control={form.control}
                          mode={draftMode}
                          directionalScopeSupported={directionalScopeSupported}
                        />
                        {guardrailData.litellm_params?.guardrail === "presidio" && (
                          <>
                            <SectionHeading>{t("guardrails.info.settings.sections.piiProtection")}</SectionHeading>
                            <div className="mb-6">
                              {guardrailSettings && (
                                <PiiConfiguration
                                  entities={guardrailSettings.supported_entities}
                                  actions={guardrailSettings.supported_actions}
                                  selectedEntities={selectedPiiEntities}
                                  selectedActions={selectedPiiActions}
                                  onEntitySelect={handlePiiEntitySelect}
                                  onActionSelect={handlePiiActionSelect}
                                  entityCategories={guardrailSettings.pii_entity_categories}
                                />
                              )}
                            </div>
                          </>
                        )}

                        <ContentFilterManager
                          guardrailData={guardrailData}
                          guardrailSettings={guardrailSettings}
                          isEditing={true}
                          accessToken={accessToken}
                          onDataChange={handleContentFilterDataChange}
                          onUnsavedChanges={setHasUnsavedContentFilterChanges}
                        />

                        {(guardrailData.litellm_params?.guardrail === "tool_permission" ||
                          guardrailProviderSpecificParams) && (
                          <SectionHeading>{t("guardrails.info.settings.sections.providerSettings")}</SectionHeading>
                        )}

                        {guardrailData.litellm_params?.guardrail === "tool_permission" ? (
                          <ToolPermissionRulesEditor value={toolPermissionConfig} onChange={setToolPermissionConfig} />
                        ) : (
                          <>
                            {/* Provider-specific fields */}
                            <GuardrailProviderFields
                              selectedProvider={
                                Object.keys(guardrail_provider_map).find(
                                  (key) => guardrail_provider_map[key] === guardrailData.litellm_params?.guardrail,
                                ) || null
                              }
                              control={form.control}
                              accessToken={accessToken}
                              providerParams={guardrailProviderSpecificParams}
                              value={guardrailData.litellm_params}
                            />

                            {/* Optional parameters */}
                            {guardrailProviderSpecificParams &&
                              (() => {
                                const currentProvider = Object.keys(guardrail_provider_map).find(
                                  (key) => guardrail_provider_map[key] === guardrailData.litellm_params?.guardrail,
                                );
                                if (!currentProvider) return null;

                                const providerKey = guardrail_provider_map[currentProvider]?.toLowerCase();
                                const providerFields = guardrailProviderSpecificParams[providerKey];

                                if (!providerFields || !providerFields.optional_params) return null;

                                return (
                                  <GuardrailOptionalParams
                                    optionalParams={providerFields.optional_params}
                                    parentFieldKey="optional_params"
                                    control={form.control}
                                    values={guardrailData.litellm_params}
                                  />
                                );
                              })()}
                          </>
                        )}

                        <SectionHeading>{t("guardrails.info.settings.sections.advancedSettings")}</SectionHeading>
                        <GuardrailField
                          control={form.control}
                          name="guardrail_info"
                          label={t("guardrails.info.settings.guardrailInfoLabel")}
                        >
                          {({ ref, value, ...field }) => (
                            <Textarea {...field} ref={ref} value={asText(value)} rows={5} />
                          )}
                        </GuardrailField>

                        <div className="mt-6 flex justify-end gap-2">
                          <Button
                            type="button"
                            variant="outline"
                            onClick={() => {
                              setIsEditing(false);
                              setHasUnsavedContentFilterChanges(false);
                              const saved = guardrailInfoToFormValues(guardrailData);
                              for (const key of [
                                "mode",
                                "stream_scope_by_mode",
                                "logging_only_scope_choice",
                                "logging_only_continue_on_input_failure",
                              ]) {
                                setValue(key, saved[key]);
                              }
                              form.clearErrors("mode");
                              resetToolPermissionEditor();
                            }}
                          >
                            {t("guardrails.info.settings.cancel")}
                          </Button>
                          <Button type="submit">{t("guardrails.info.settings.save")}</Button>
                        </div>
                      </FieldGroup>
                    </form>
                  </TooltipProvider>
                ) : (
                  <GuardrailReadOnlyDetails
                    guardrailId={guardrailData.guardrail_id}
                    guardrailName={guardrailData.guardrail_name}
                    displayName={displayName}
                    litellmParams={guardrailData.litellm_params}
                    streamScope={guardrailData.litellm_params?.stream_scope}
                    defaultOn={guardrailData.litellm_params?.default_on}
                    piiEntityCount={Object.keys(guardrailData.litellm_params?.pii_entities_config || {}).length}
                    createdAt={formatDate(guardrailData.created_at)}
                    updatedAt={formatDate(guardrailData.updated_at)}
                    showToolPermission={guardrailData.litellm_params?.guardrail === "tool_permission"}
                    toolPermissionConfig={toolPermissionConfig}
                  />
                )}
              </Card>
            </TabsContent>
          )}
        </div>
      </Tabs>

      {/* Custom Code Editor Modal */}
      <CustomCodeModal
        visible={customCodeModalVisible}
        onClose={() => setCustomCodeModalVisible(false)}
        onSuccess={() => {
          setCustomCodeModalVisible(false);
          fetchGuardrailInfo();
        }}
        accessToken={accessToken}
        editData={
          guardrailData
            ? ({
                guardrail_id: guardrailData.guardrail_id,
                guardrail_name: guardrailData.guardrail_name,
                litellm_params: guardrailData.litellm_params,
              } as EditGuardrailData)
            : null
        }
      />
    </div>
  );
};

export default GuardrailInfoView;
