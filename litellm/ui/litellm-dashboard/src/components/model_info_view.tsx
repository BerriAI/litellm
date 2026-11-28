import ResourceActivity from "@/components/UsagePage/ResourceActivity";
import { useActivityDateRange } from "@/app/(dashboard)/cost-optimization/_components/useDailyActivityRange";
import { useModelCostMap } from "@/app/(dashboard)/hooks/models/useModelCostMap";
import { useModelHub, useModelsInfo } from "@/app/(dashboard)/hooks/models/useModels";
import { useQueryClient } from "@tanstack/react-query";
import { transformModelData } from "@/app/(dashboard)/models-and-endpoints/utils/modelDataTransformer";
import { KeyIcon, RefreshIcon, TrashIcon } from "@heroicons/react/outline";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { SimpleTooltip } from "@/components/ui/tooltip";
import { UserReference } from "@/components/shared/UserReference";
import { applyPtuModelInfo } from "../utils/ptuModelInfo";
import { usePtuCostAttributionEnabled } from "@/app/(dashboard)/hooks/uiSettings/usePtuCostAttributionEnabled";
import { ArrowLeft, CheckIcon, CopyIcon, Info } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { copyToClipboard as utilCopyToClipboard } from "../utils/dataUtils";
import { stripMaskedSecrets } from "../utils/maskedSecretUtils";
import { editableModelExtraParams, parseModelExtraParams } from "../utils/modelEditParams";
import { readPricingSource } from "../utils/pricingCurrency";
import { truncateString } from "../utils/textUtils";
import AutoRouterConnectionTest from "./add_model/auto_router_connection_test";
import { buildSavedJevConnectionTestRequest } from "./add_model/build_auto_router_routing_test_request";
import { AutoRouterTestTarget, buildComplexityRouterTestTargets } from "./add_model/build_auto_router_test_targets";
import {
  hasAutoRouterEditor,
  isAutoRouterDeployment,
  isComplexityRouter as isComplexityRouterParams,
} from "./add_model/auto_router_strategies";
import { canEditAutoRouter, canModifyModel } from "@/utils/modelPermissions";
import { isProxyAdminTierRole, teamsUserCanAssign } from "@/utils/roles";
import { useTeams } from "@/app/(dashboard)/hooks/teams/useTeams";
import DeleteResourceModal from "./common_components/DeleteResourceModal";
import EditAutoRouterModal from "./edit_auto_router/edit_auto_router_modal";
import ReuseCredentialsModal from "./model_add/reuse_credentials";
import { ExistingCredentialDialog } from "./model_info/ExistingCredentialDialog";
import { toast } from "@/lib/toast";
import {
  CredentialItem,
  credentialCreateCall,
  credentialGetCall,
  credentialListCall,
  getGuardrailsList,
  modelDeleteCall,
  modelPatchUpdateCall,
  tagListCall,
  testConnectionRequest,
} from "./networking";
import { ProviderLogo } from "@/components/molecules/models/ProviderLogo";
import { ModelPricingSummary } from "@/components/molecules/models/ModelPricingSummary";
import UpdateModelCredentialsModal from "./update_model_credentials_modal";
import ModelInfoEditForm from "./ModelInfoEditForm";
import type { ModelEditSubmitValues, TouchedField } from "./model-edit/schema";
import { currencyEdit } from "./model-edit/currencyEdit";
import { Tag } from "./tag_management/types";
import { getDisplayModelName } from "./view_model/model_name_display";
import { Dialog, DialogContent, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import KubernetesPodsCard from "./model_info/KubernetesPodsCard";
import { modelKeys } from "@/app/(dashboard)/hooks/models/useModels";

interface ModelInfoViewProps {
  modelId: string;
  onClose: () => void;
  accessToken: string | null;
  userID: string | null;
  userRole: string | null;
  isViewOnly: boolean;
  onModelUpdate?: (updatedModel: any) => void;
  modelAccessGroups: string[] | null;
}

export default function ModelInfoView({
  modelId,
  onClose,
  accessToken,
  userID,
  userRole,
  isViewOnly,
  onModelUpdate,
  modelAccessGroups,
}: ModelInfoViewProps) {
  const { t, i18n } = useTranslation();
  const queryClient = useQueryClient();
  const activityDateRange = useActivityDateRange();
  const [localModelData, setLocalModelData] = useState<any>(null);
  const [isDeleteModalOpen, setIsDeleteModalOpen] = useState(false);
  const [deleteLoading, setDeleteLoading] = useState(false);
  const [isCredentialModalOpen, setIsCredentialModalOpen] = useState(false);
  const [isUpdateCredentialsModalOpen, setIsUpdateCredentialsModalOpen] = useState(false);
  const [isSaving, setIsSaving] = useState(false);
  const [isEditing, setIsEditing] = useState(false);
  const [existingCredential, setExistingCredential] = useState<CredentialItem | null>(null);
  const [showCacheControl, setShowCacheControl] = useState(false);
  const [copiedStates, setCopiedStates] = useState<Record<string, boolean>>({});
  const [isAutoRouterModalOpen, setIsAutoRouterModalOpen] = useState(false);
  const [isAutoRouterTestModalOpen, setIsAutoRouterTestModalOpen] = useState(false);
  const [autoRouterTestId, setAutoRouterTestId] = useState(0);
  const [autoRouterTestTargets, setAutoRouterTestTargets] = useState<AutoRouterTestTarget[]>([]);
  const [guardrailsList, setGuardrailsList] = useState<string[]>([]);
  const [tagsList, setTagsList] = useState<Record<string, Tag>>({});
  const [credentialsList, setCredentialsList] = useState<CredentialItem[]>([]);

  // Fetch model data using hook
  const { data: rawModelDataResponse, isLoading: isLoadingModel } = useModelsInfo(
    1,
    50,
    undefined,
    modelId,
    undefined,
    undefined,
    undefined,
    false,
    undefined,
    undefined,
    false,
    undefined,
    { useStoredParams: true },
  );
  const { data: modelCostMapData } = useModelCostMap();
  const { data: modelHubData } = useModelHub();
  const { data: teams } = useTeams();
  const ptuCostAttributionEnabled = usePtuCostAttributionEnabled();

  // Transform the model data
  const getProviderFromModel = (model: string) => {
    if (modelCostMapData !== null && modelCostMapData !== undefined) {
      if (typeof modelCostMapData == "object" && model in modelCostMapData) {
        return modelCostMapData[model]["litellm_provider"];
      }
    }
    return "openai";
  };

  const transformedModelData = useMemo(() => {
    if (!rawModelDataResponse?.data || rawModelDataResponse.data.length === 0) {
      return null;
    }
    const transformed = transformModelData(rawModelDataResponse, getProviderFromModel);
    return transformed.data[0] || null;
  }, [rawModelDataResponse, modelCostMapData]);

  // Keep modelData variable name for backwards compatibility
  const modelData = transformedModelData;

  const aliasForTeam = (teamId: string | null | undefined): string | null =>
    teams?.find((team) => team.team_id === teamId)?.team_alias || null;
  const teamAlias = aliasForTeam(modelData?.model_info?.team_id);
  const rawModelInfoEntries = Object.entries(modelData?.model_info ?? {}).flatMap((entry) =>
    entry[0] === "team_id" && teamAlias ? [entry, ["team_alias", teamAlias]] : [entry],
  );
  const rawModelData = modelData && { ...modelData, model_info: Object.fromEntries(rawModelInfoEntries) };

  const isAdmin = userRole === "Admin";
  const actor = { userRole, userID, isViewOnly };
  const origin = {
    teamId: modelData?.model_info?.team_id,
    isDbModel: modelData?.model_info?.db_model === true,
    createdBy: modelData?.model_info?.created_by,
    model: modelData?.litellm_params?.model,
  };
  const canEditModel = canModifyModel(actor, teams ?? null, origin);
  const canEditRouter = canEditAutoRouter(actor, teams ?? null, origin);
  const assignableTeams = useMemo(() => teamsUserCanAssign(teams ?? null, userRole, userID), [teams, userRole, userID]);
  // Editor-aware on purpose: an adaptive or quality router must not offer Edit Auto Router.
  const isAutoRouterModel = hasAutoRouterEditor(modelData?.litellm_params);
  // Broader than the editor check: adaptive and quality routers equally have no upstream
  // credential, so the credential actions are meaningless for every auto-router strategy.
  const isAnyAutoRouter = isAutoRouterDeployment(modelData?.litellm_params);
  const deleteLabel = isAnyAutoRouter
    ? t("modelInfoView.deleteLabel.autoRouter")
    : t("modelInfoView.deleteLabel.model");
  const isComplexityRouterModel = isComplexityRouterParams(modelData?.litellm_params);

  const usingExistingCredential =
    modelData?.litellm_params?.litellm_credential_name != null &&
    modelData?.litellm_params?.litellm_credential_name != undefined;
  const hasChangedModelId = localModelData?.model_info?.id !== modelData?.model_info?.id;

  // Initialize localModelData from modelData when available
  useEffect(() => {
    if (modelData && (!localModelData || hasChangedModelId)) {
      let processedModelData = modelData;
      if (!processedModelData.litellm_model_name) {
        processedModelData = {
          ...processedModelData,
          litellm_model_name:
            processedModelData?.litellm_params?.litellm_model_name ??
            processedModelData?.litellm_params?.model ??
            processedModelData?.model_info?.key ??
            null,
        };
      }
      setLocalModelData(processedModelData);

      // Check if cache control is enabled
      setShowCacheControl(Boolean(processedModelData?.litellm_params?.cache_control_injection_points));
    }
  }, [modelData, localModelData, hasChangedModelId]);

  useEffect(() => {
    const getExistingCredential = async () => {
      if (!accessToken) return;
      if (usingExistingCredential) return;
      let existingCredentialResponse = await credentialGetCall(accessToken, null, modelId);
      setExistingCredential({
        credential_name: existingCredentialResponse["credential_name"],
        credential_values: existingCredentialResponse["credential_values"],
        credential_info: existingCredentialResponse["credential_info"],
      });
    };

    const fetchGuardrails = async () => {
      if (!accessToken) return;
      try {
        const response = await getGuardrailsList(accessToken);
        const guardrailNames = response.guardrails.map((g: { guardrail_name: string }) => g.guardrail_name);
        setGuardrailsList(guardrailNames);
      } catch (error) {
        console.error("Failed to fetch guardrails:", error);
      }
    };

    const fetchTags = async () => {
      if (!accessToken) return;
      try {
        const response = await tagListCall(accessToken);
        setTagsList(response);
      } catch (error) {
        console.error("Failed to fetch tags:", error);
      }
    };

    const fetchCredentials = async () => {
      if (!accessToken) return;
      try {
        const response = await credentialListCall(accessToken);
        setCredentialsList(response.credentials || []);
      } catch (error) {
        console.error("Failed to fetch credentials:", error);
      }
    };

    getExistingCredential();
    fetchGuardrails();
    fetchTags();
    fetchCredentials();
  }, [accessToken, modelId]);

  const handleReuseCredential = async (values: any) => {
    if (!accessToken) return;
    let credentialItem = {
      credential_name: values.credential_name,
      model_id: modelId,
      credential_info: {
        custom_llm_provider: localModelData.litellm_params?.custom_llm_provider,
      },
    };
    toast.info(t("modelInfoView.toasts.storingCredential"));
    await credentialCreateCall(accessToken, credentialItem);
    toast.success(t("modelInfoView.toasts.credentialStored"));
  };

  const handleModelUpdate = async (
    values: ModelEditSubmitValues,
    isFieldTouched: (field: TouchedField) => boolean,
  ) => {
    try {
      if (!accessToken) return;
      setIsSaving(true);

      const parsedExtraParams = parseModelExtraParams(values.litellm_extra_params);
      if (parsedExtraParams === null) {
        toast.fromError(t("modelInfoView.toasts.invalidLitellmParams"));
        return;
      }

      const updatedLitellmParams: Record<string, unknown> = {
        ...editableModelExtraParams(parsedExtraParams),
        model: values.litellm_model_name,
        api_base: values.api_base,
        custom_llm_provider: values.custom_llm_provider,
        organization: values.organization,
        tpm: values.tpm,
        rpm: values.rpm,
        max_retries: values.max_retries,
        timeout: values.timeout,
        stream_timeout: values.stream_timeout,
        tags: values.tags,
      };

      if (isFieldTouched("input_cost")) {
        updatedLitellmParams.input_cost_per_token = values.input_cost;
      }
      if (isFieldTouched("output_cost")) {
        updatedLitellmParams.output_cost_per_token = values.output_cost;
      }
      if (isFieldTouched("cache_read_cost")) {
        updatedLitellmParams.cache_read_input_token_cost = values.cache_read_cost;
      } else if (isFieldTouched("input_cost")) {
        const cacheReadCost = values.cache_read_cost ?? values.input_cost;
        if (cacheReadCost !== null) {
          updatedLitellmParams.cache_read_input_token_cost = cacheReadCost;
        }
      }
      if (isFieldTouched("cache_write_cost")) {
        updatedLitellmParams.cache_creation_input_token_cost = values.cache_write_cost;
      }
      if (isFieldTouched("cache_write_cost_1h")) {
        updatedLitellmParams.cache_creation_input_token_cost_above_1hr = values.cache_write_cost_1h;
      }

      const storedCredentialName: string | null = localModelData?.litellm_params?.litellm_credential_name ?? null;
      const selectedCredentialName: string | null = values.litellm_credential_name ?? null;
      if (selectedCredentialName !== storedCredentialName) {
        updatedLitellmParams.litellm_credential_name = selectedCredentialName;
      } else {
        delete updatedLitellmParams.litellm_credential_name;
      }
      if (values.guardrails) {
        updatedLitellmParams.guardrails = values.guardrails;
      }
      if ((values.vector_store_ids?.length ?? 0) > 0) {
        updatedLitellmParams.vector_store_ids = values.vector_store_ids;
      } else if (values.vector_store_ids !== undefined) {
        // User explicitly cleared previously-set vector stores — send [] to clear on backend
        updatedLitellmParams.vector_store_ids = [];
      } else {
        delete updatedLitellmParams.vector_store_ids;
      }

      // Handle cache control settings
      const hadInjectionPoints = Boolean(localModelData?.litellm_params?.cache_control_injection_points);
      if (values.cache_control && (values.cache_control_injection_points?.length ?? 0) > 0) {
        updatedLitellmParams.cache_control_injection_points = values.cache_control_injection_points;
      } else if (hadInjectionPoints) {
        updatedLitellmParams.cache_control_injection_points = null;
      } else {
        delete updatedLitellmParams.cache_control_injection_points;
      }

      // Parse the model_info from the form values
      let updatedModelInfo;
      try {
        updatedModelInfo = values.model_info ? JSON.parse(values.model_info) : modelData?.model_info;
        // Update access_groups from the form
        if (values.model_access_group) {
          updatedModelInfo = {
            ...updatedModelInfo,
            access_groups: values.model_access_group,
          };
        }
        // Override health_check_model from the form
        if (values.health_check_model !== undefined) {
          updatedModelInfo = {
            ...updatedModelInfo,
            health_check_model: values.health_check_model,
          };
        }
        if (values.team_id) updatedModelInfo = { ...updatedModelInfo, team_id: values.team_id };
        updatedModelInfo = applyPtuModelInfo(updatedModelInfo, values, ptuCostAttributionEnabled);
      } catch (e) {
        toast.fromError(t("modelInfoView.toasts.invalidModelInfo"));
        return;
      }

      const paramsToRemove = Object.keys(editableModelExtraParams(localModelData?.litellm_params ?? {})).filter(
        (key) => !Object.prototype.hasOwnProperty.call(parsedExtraParams, key),
      );
      const pricing = currencyEdit({
        values,
        isFieldTouched,
        source: readPricingSource(localModelData?.model_info),
        storedLitellmParams: localModelData?.litellm_params ?? {},
        storedModelInfo: modelData?.model_info ?? {},
        litellmParams: updatedLitellmParams,
        modelInfo: updatedModelInfo ?? {},
        modelInfoEdited: values.model_info !== undefined,
      });
      if (pricing.kind === "refused") {
        toast.fromError(
          t(`modelInfoView.toasts.pricing.${pricing.reason}`, { fields: pricing.keys.join(", ") }),
        );
        return;
      }
      const sentModelInfo = pricing.kind === "declared" ? pricing.modelInfo : updatedModelInfo;
      // Final guard: never PATCH a redacted secret. The /model/info snapshot that
      // seeds this form masks secrets;
      // without this strip a masked value would be re-encrypted over the real secret.
      // Credential rotation has its own dedicated path (UpdateModelCredentialsModal).
      const safeLitellmParams = stripMaskedSecrets(
        pricing.kind === "unchanged" ? updatedLitellmParams : pricing.litellmParams,
      );
      const localLitellmParams = Object.fromEntries(
        Object.entries({ ...localModelData?.litellm_params, ...safeLitellmParams }).filter(
          ([key]) => key !== "litellm_credential_name" && !paramsToRemove.includes(key),
        ),
      );

      const updateData = {
        model_name: values.model_name,
        litellm_params: safeLitellmParams,
        ...(paramsToRemove.length > 0 && { litellm_params_to_remove: paramsToRemove }),
        model_info: sentModelInfo,
      };

      await modelPatchUpdateCall(accessToken, updateData, modelId);

      if (pricing.kind === "declared") {
        await queryClient.invalidateQueries({ queryKey: modelKeys.lists() });
        setLocalModelData(null);
        onModelUpdate?.(null);
        toast.success(t("modelInfoView.toasts.updateSuccess"));
        setIsEditing(false);
        return;
      }

      const updatedModelData = {
        ...localModelData,
        model_name: values.model_name,
        litellm_model_name: values.litellm_model_name,
        litellm_params:
          selectedCredentialName === null
            ? localLitellmParams
            : { ...localLitellmParams, litellm_credential_name: selectedCredentialName },
        model_info: updatedModelInfo,
      };

      setLocalModelData(updatedModelData);

      if (onModelUpdate) {
        onModelUpdate(updatedModelData);
      }

      toast.success(t("modelInfoView.toasts.updateSuccess"));
      setIsEditing(false);
    } catch (error) {
      console.error("Error updating model:", error);
      toast.fromError(error);
    } finally {
      setIsSaving(false);
    }
  };

  // Show loading state
  if (isLoadingModel) {
    return (
      <div className="p-4">
        <Button variant="ghost" onClick={onClose} className="mb-4">
          <ArrowLeft className="size-4" />
          {t("modelInfoView.backToModels")}
        </Button>
        <p className="text-sm">{t("modelInfoView.loading")}</p>
      </div>
    );
  }

  // Show not found if model is not found
  if (!modelData) {
    return (
      <div className="p-4">
        <Button variant="ghost" onClick={onClose} className="mb-4">
          <ArrowLeft className="size-4" />
          {t("modelInfoView.backToModels")}
        </Button>
        <p className="text-sm">{t("modelInfoView.notFound")}</p>
      </div>
    );
  }

  const handleTestConnection = async () => {
    if (!accessToken) return;
    if (isComplexityRouterModel) {
      const targets = buildComplexityRouterTestTargets(localModelData ?? modelData);
      if (targets.length === 0) {
        toast.warning(t("modelInfoView.toasts.noComplexityTiers"));
        return;
      }
      setAutoRouterTestTargets(targets);
      setAutoRouterTestId((id) => id + 1);
      setIsAutoRouterTestModalOpen(true);
      return;
    }
    try {
      toast.info(t("modelInfoView.toasts.testingConnection"));
      const response = await testConnectionRequest(
        accessToken,
        {
          custom_llm_provider: localModelData.litellm_params.custom_llm_provider,
          litellm_credential_name: localModelData.litellm_params.litellm_credential_name,
          model: localModelData.litellm_model_name,
        },
        {
          // `id` is required to disambiguate when multiple deployments
          // share the same model_name (e.g. wildcard `openai/*` with two
          // different `api_base` values for failover). Without it the
          // backend silently falls back to deployments[0] and probes
          // the wrong endpoint.
          id: localModelData.model_info?.id,
        },
      );

      if (response.status === "success") {
        toast.success(t("modelInfoView.toasts.connectionSuccess"));
      } else {
        throw new Error(response?.result?.error || response?.message || "Unknown error");
      }
    } catch (error) {
      if (error instanceof Error) {
        toast.error(t("modelInfoView.toasts.connectionError", { error: truncateString(error.message, 100) }));
      } else {
        toast.error(t("modelInfoView.toasts.connectionError", { error: String(error) }));
      }
    }
  };

  const handleDelete = async () => {
    try {
      setDeleteLoading(true);
      if (!accessToken) return;
      await modelDeleteCall(accessToken, modelId);
      toast.success(t("modelInfoView.toasts.deleteSuccess"));

      if (onModelUpdate) {
        onModelUpdate({
          deleted: true,
          model_info: { id: modelId },
        });
      }

      onClose();
    } catch (error) {
      console.error("Error deleting the model:", error);
      toast.fromError(t("modelInfoView.toasts.deleteFailed"));
    } finally {
      setDeleteLoading(false);
      setIsDeleteModalOpen(false);
    }
  };

  const copyToClipboard = async (text: string, key: string) => {
    const success = await utilCopyToClipboard(text);
    if (success) {
      setCopiedStates((prev) => ({ ...prev, [key]: true }));
      setTimeout(() => {
        setCopiedStates((prev) => ({ ...prev, [key]: false }));
      }, 2000);
    }
  };

  const handleAutoRouterUpdate = (updatedModel: any) => {
    setLocalModelData(updatedModel);
    if (onModelUpdate) {
      onModelUpdate(updatedModel);
    }
  };
  const isWildcardModel = modelData.litellm_model_name.includes("*");
  const wildcardProvider = modelData.litellm_model_name.split("/")[0];
  const healthCheckModelOptions =
    modelHubData?.data
      ?.filter(
        (model: any) =>
          model.providers?.includes(wildcardProvider) && model.model_group !== modelData.litellm_model_name,
      )
      .map((model: any) => ({ value: model.model_group, label: model.model_group })) || [];

  return (
    <div className="p-4">
      <div className="flex justify-between items-center mb-6">
        <div>
          <Button variant="ghost" onClick={onClose} className="mb-4">
            <ArrowLeft className="size-4" />
            {t("modelInfoView.backToModels")}
          </Button>
          <h2 className="text-xl font-semibold">
            {t("modelInfoView.header.publicModelName", { name: getDisplayModelName(modelData) })}
          </h2>
          <div className="flex items-center cursor-pointer">
            <span className="text-sm text-muted-foreground font-mono">{modelData.model_info.id}</span>
            <Button
              variant="ghost"
              size="icon-xs"
              aria-label={t("modelInfoView.header.copyModelId")}
              onClick={() => copyToClipboard(modelData.model_info.id, "model-id")}
              className={`left-2 z-raised transition-all duration-200 ${
                copiedStates["model-id"]
                  ? "text-success bg-success/10 border-success/20"
                  : "text-muted-foreground hover:text-foreground hover:bg-muted"
              }`}
            >
              {copiedStates["model-id"] ? <CheckIcon size={12} /> : <CopyIcon size={12} />}
            </Button>
          </div>
        </div>
        <div className="flex gap-2">
          {(!isAnyAutoRouter || isComplexityRouterModel) && (
            <Button
              variant="outline"
              onClick={handleTestConnection}
              className="flex items-center gap-2"
              data-testid="test-connection-button"
            >
              <RefreshIcon className="h-4 w-4" />
              {t("modelInfoView.header.testConnection")}
            </Button>
          )}

          {!isAnyAutoRouter && (
            <>
              <Button
                variant="outline"
                onClick={() => setIsUpdateCredentialsModalOpen(true)}
                className="flex items-center"
                disabled={!canEditModel}
                data-testid="update-api-key-button"
              >
                <KeyIcon className="h-4 w-4" />
                {t("modelInfoView.header.updateApiKey")}
              </Button>

              <Button
                variant="outline"
                onClick={() => setIsCredentialModalOpen(true)}
                className="flex items-center"
                disabled={!isAdmin}
                data-testid="reuse-credentials-button"
              >
                <KeyIcon className="h-4 w-4" />
                {t("modelInfoView.header.reuseCredentials")}
              </Button>
            </>
          )}
          <Button
            variant="destructive"
            onClick={() => setIsDeleteModalOpen(true)}
            className="flex items-center"
            disabled={!canEditModel}
            data-testid="delete-model-button"
          >
            <TrashIcon className="h-4 w-4" />
            {deleteLabel}
          </Button>
        </div>
      </div>

      <Tabs defaultValue="overview">
        <TabsList variant="line" className="mb-6 h-auto w-full justify-start rounded-none border-b p-0">
          <TabsTrigger value="overview" className="flex-none rounded-none px-4 py-2">
            {t("modelInfoView.tabs.overview")}
          </TabsTrigger>
          <TabsTrigger value="activity" className="flex-none rounded-none px-4 py-2">
            {t("shared.resourceActivity.title")}
          </TabsTrigger>
          <TabsTrigger value="raw" className="flex-none rounded-none px-4 py-2">
            {t("modelInfoView.tabs.rawJson")}
          </TabsTrigger>
        </TabsList>

        <div>
          <TabsContent value="overview" keepMounted>
            {/* Overview Grid */}
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-6 mb-6">
              <Card className="block p-6">
                <p className="text-sm">{t("modelInfoView.overview.provider")}</p>
                <div className="mt-2 flex items-center space-x-2">
                  {modelData.provider && (
                    <ProviderLogo
                      provider={modelData.provider}
                      logoUrl={modelData.model_info.logo_url}
                      className="w-4 h-4"
                    />
                  )}
                  <h3 className="text-lg font-medium">{modelData.provider || t("modelInfoView.notSet")}</h3>
                </div>
              </Card>
              <Card className="block p-6">
                <p className="text-sm">{t("modelInfoView.overview.litellmModel")}</p>
                <div className="mt-2 overflow-hidden">
                  <SimpleTooltip
                    content={modelData.litellm_model_name || t("modelInfoView.notSet")}
                    className="w-full min-w-0"
                  >
                    <div className="break-all text-sm font-medium leading-relaxed cursor-pointer">
                      {modelData.litellm_model_name || t("modelInfoView.notSet")}
                    </div>
                  </SimpleTooltip>
                </div>
              </Card>
              <Card className="block p-6">
                <p className="text-sm">{t("modelInfoView.overview.pricing")}</p>
                <ModelPricingSummary model={modelData} />
              </Card>
            </div>

            {/* Audit info shown as a subtle banner below the overview */}
            <div className="mb-6 text-sm text-muted-foreground flex items-center gap-x-6">
              <div className="flex items-center gap-x-2">
                <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    strokeWidth="2"
                    d="M12 8v4l3 3m6-3a9 9 0 11-18 0 9 9 0 0118 0z"
                  />
                </svg>
                {t("modelInfoView.audit.createdAt")}{" "}
                {modelData.model_info.created_at
                  ? new Date(modelData.model_info.created_at).toLocaleDateString(i18n.language, {
                      month: "short",
                      day: "numeric",
                      year: "numeric",
                    })
                  : t("modelInfoView.notSet")}
              </div>
              <div className="flex items-center gap-x-2">
                <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    strokeWidth="2"
                    d="M16 7a4 4 0 11-8 0 4 4 0 018 0zM12 14a7 7 0 00-7 7h14a7 7 0 00-7-7z"
                  />
                </svg>
                {t("modelInfoView.audit.createdBy")}{" "}
                {modelData.model_info.created_by ? (
                  <UserReference userId={modelData.model_info.created_by} />
                ) : (
                  t("modelInfoView.notSet")
                )}
              </div>
            </div>

            {modelData?.litellm_params?.kubernetes_pod_discovery === true && isProxyAdminTierRole(userRole ?? "") && (
              <div className="mb-6">
                <KubernetesPodsCard modelId={modelId} />
              </div>
            )}

            {/* Settings Card */}
            <Card className="block p-6">
              <div className="flex justify-between items-center mb-4">
                <h3 className="text-lg font-medium">{t("modelInfoView.settings.title")}</h3>
                <div className="flex gap-2">
                  {isAutoRouterModel && canEditRouter && !isEditing && (
                    <Button onClick={() => setIsAutoRouterModalOpen(true)} className="flex items-center">
                      {t("modelInfoView.settings.editAutoRouter")}
                    </Button>
                  )}
                  {canEditModel ? (
                    !isEditing && (
                      <Button onClick={() => setIsEditing(true)} className="flex items-center">
                        {t("modelInfoView.settings.editSettings")}
                      </Button>
                    )
                  ) : (
                    <SimpleTooltip content={t("modelInfoView.settings.readOnlyHint")}>
                      <Info className="size-4 text-muted-foreground" />
                    </SimpleTooltip>
                  )}
                </div>
              </div>
              {localModelData ? (
                <ModelInfoEditForm
                  key={localModelData.model_info?.id}
                  localModelData={localModelData}
                  modelData={modelData}
                  teamAlias={aliasForTeam(localModelData.model_info?.team_id)}
                  accessToken={accessToken}
                  isEditing={isEditing}
                  isSaving={isSaving}
                  isWildcardModel={isWildcardModel}
                  ptuCostAttributionEnabled={ptuCostAttributionEnabled}
                  showCacheControl={showCacheControl}
                  setShowCacheControl={setShowCacheControl}
                  onCancel={() => setIsEditing(false)}
                  onSubmit={handleModelUpdate}
                  modelAccessGroups={modelAccessGroups}
                  guardrailsList={guardrailsList}
                  tagsList={tagsList}
                  credentialsList={credentialsList}
                  healthCheckModelOptions={healthCheckModelOptions}
                  teams={assignableTeams}
                />
              ) : (
                <p className="text-sm">{t("modelInfoView.loading")}</p>
              )}
            </Card>
          </TabsContent>

          <TabsContent value="activity">
            <ResourceActivity scope="model" id={modelData.litellm_model_name} activity={activityDateRange} />
          </TabsContent>

          <TabsContent value="raw" keepMounted>
            <Card className="block p-6">
              <pre className="bg-muted p-4 rounded-sm text-xs overflow-auto">
                {JSON.stringify(rawModelData, null, 2)}
              </pre>
            </Card>
          </TabsContent>
        </div>
      </Tabs>

      <DeleteResourceModal
        isOpen={isDeleteModalOpen}
        title={deleteLabel}
        alertMessage={t("modelInfoView.deleteModal.alert")}
        message={t("modelInfoView.deleteModal.message", {
          resource: isAnyAutoRouter
            ? t("modelInfoView.deleteModal.resourceAutoRouter")
            : t("modelInfoView.deleteModal.resourceModel"),
        })}
        resourceInformationTitle={t("modelInfoView.deleteModal.infoTitle")}
        resourceInformation={[
          {
            label: t("modelInfoView.deleteModal.modelName"),
            value: modelData?.model_name || t("modelInfoView.notSet"),
          },
          {
            label: t("modelInfoView.deleteModal.litellmModelName"),
            value: modelData?.litellm_model_name || t("modelInfoView.notSet"),
          },
          {
            label: t("modelInfoView.deleteModal.provider"),
            value: modelData?.provider || t("modelInfoView.notSet"),
          },
          {
            label: t("modelInfoView.deleteModal.createdBy"),
            value: modelData?.model_info?.created_by || t("modelInfoView.notSet"),
          },
        ]}
        onCancel={() => setIsDeleteModalOpen(false)}
        onOk={handleDelete}
        confirmLoading={deleteLoading}
      />

      {isCredentialModalOpen && !usingExistingCredential ? (
        <ReuseCredentialsModal
          isVisible={isCredentialModalOpen}
          onCancel={() => setIsCredentialModalOpen(false)}
          onAddCredential={handleReuseCredential}
          existingCredential={existingCredential}
          setIsCredentialModalOpen={setIsCredentialModalOpen}
        />
      ) : (
        <ExistingCredentialDialog
          open={isCredentialModalOpen}
          onClose={() => setIsCredentialModalOpen(false)}
          credentialName={modelData.litellm_params.litellm_credential_name ?? ""}
          credentials={credentialsList}
        />
      )}

      {isUpdateCredentialsModalOpen && accessToken && (
        <UpdateModelCredentialsModal
          open={isUpdateCredentialsModalOpen}
          onCancel={() => setIsUpdateCredentialsModalOpen(false)}
          accessToken={accessToken}
          modelId={modelId}
          onUpdated={() => {
            queryClient.invalidateQueries({ queryKey: modelKeys.lists() });
          }}
        />
      )}

      {/* Edit Auto Router Modal */}
      <EditAutoRouterModal
        isVisible={isAutoRouterModalOpen}
        onCancel={() => setIsAutoRouterModalOpen(false)}
        onSuccess={handleAutoRouterUpdate}
        modelData={localModelData || modelData}
        accessToken={accessToken || ""}
        userRole={userRole || ""}
        isMemberManaged={!canEditModel}
      />

      <Dialog open={isAutoRouterTestModalOpen} onOpenChange={(open) => !open && setIsAutoRouterTestModalOpen(false)}>
        <DialogContent className="max-h-[calc(100dvh-2rem)] overflow-y-auto sm:max-w-[700px]">
          <DialogHeader>
            <DialogTitle>{t("modelInfoView.connectionTestDialog.title")}</DialogTitle>
          </DialogHeader>
          {isAutoRouterTestModalOpen && accessToken && (
            <AutoRouterConnectionTest
              key={autoRouterTestId}
              accessToken={accessToken}
              targets={autoRouterTestTargets}
              jevRequest={buildSavedJevConnectionTestRequest(
                (localModelData ?? modelData)?.litellm_params?.complexity_router_config,
                (localModelData ?? modelData)?.model_info?.id,
                (localModelData ?? modelData)?.model_info?.team_id,
              )}
            />
          )}
          <DialogFooter>
            <Button variant="outline" onClick={() => setIsAutoRouterTestModalOpen(false)}>
              {t("modelInfoView.connectionTestDialog.close")}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </div>
  );
}
