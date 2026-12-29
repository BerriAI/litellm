"use client";

import { useCallback, useState } from "react";
import { type Control, type FieldErrors, type FieldPath, useWatch } from "react-hook-form";
import { useQuery } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import { useZodForm } from "@/lib/forms/useZodForm";
import { useFormSubmitLock } from "@/lib/forms/useFormSubmitLock";
import { applyServerErrors } from "@/lib/forms/applyServerErrors";
import { usePatchModel } from "@/app/(dashboard)/hooks/models/usePatchModel";
import { Input } from "@/components/ui/input";
import { FormField } from "@/components/shared/form/FormField";
import { FormErrorAlert } from "@/components/shared/form/FormErrorAlert";
import { FormSubmitButton } from "@/components/shared/form/FormSubmitButton";
import { fetchAvailableModels } from "@/components/llm_calls/fetch_models";
import { toast } from "@/lib/toast";
import { emptySwitchyardConfig, switchyardModelChoices, type SwitchyardConfig } from "./switchyard_config";
import SwitchyardConfigFields from "./SwitchyardConfigFields";
import {
  type AutoRouterCreated,
  handleAddSwitchyardSubmit,
  type SwitchyardModelInfo,
} from "./handle_add_auto_router_submit";
import { switchyardEditDefaults, toSwitchyardEditPayload } from "./switchyard-edit/mapper";
import {
  switchyardEditSchema,
  type SwitchyardEditInput,
  type SwitchyardEditValues,
} from "./switchyard-edit/schema";

const SWITCHYARD_SERVER_FIELD_MAP: Readonly<Record<string, FieldPath<SwitchyardEditInput>>> = {
  model_name: "name",
  "litellm_params.switchyard_router_config.models.capable": "config.models.capable",
  "litellm_params.switchyard_router_config.models.efficient": "config.models.efficient",
  "litellm_params.switchyard_router_config.models.judge": "config.models.judge",
  "litellm_params.switchyard_router_config.options.recent_window": "config.options.recent_window",
  "litellm_params.switchyard_router_config.options.tool_semantics": "toolSemanticsText",
  "litellm_params.switchyard_router_config.classifier.cutoff": "config.classifier.cutoff",
  "litellm_params.switchyard_router_config.classifier.base_threshold": "config.classifier.base_threshold",
  "litellm_params.switchyard_router_config.classifier.threshold_step": "config.classifier.threshold_step",
  "litellm_params.switchyard_router_config.classifier.max_output_tokens": "config.classifier.max_output_tokens",
  "litellm_params.switchyard_router_config.classifier.recent_turn_window": "config.classifier.recent_turn_window",
};

const ADVANCED_FIELD_NAMES = new Set<FieldPath<SwitchyardEditInput>>([
  "config.options.recent_window",
  "toolSemanticsText",
  "config.classifier.cutoff",
  "config.classifier.base_threshold",
  "config.classifier.threshold_step",
  "config.classifier.max_output_tokens",
  "config.classifier.recent_turn_window",
]);
const firstAdvancedErrorField = (
  errors: FieldErrors<SwitchyardEditInput>,
): FieldPath<SwitchyardEditInput> | null => {
  if (errors.config?.options?.recent_window) return "config.options.recent_window";
  if (errors.toolSemanticsText) return "toolSemanticsText";
  const classifierErrors = errors.config?.classifier as Record<string, unknown> | undefined;
  if (classifierErrors) {
    if (classifierErrors.cutoff) return "config.classifier.cutoff";
    if (classifierErrors.base_threshold) return "config.classifier.base_threshold";
    if (classifierErrors.threshold_step) return "config.classifier.threshold_step";
    if (classifierErrors.max_output_tokens) return "config.classifier.max_output_tokens";
    if (classifierErrors.recent_turn_window) return "config.classifier.recent_turn_window";
  }
  return null;
};

interface FieldsProps {
  accessToken: string;
  routerName: string;
  value: SwitchyardConfig;
  onChange: (value: SwitchyardConfig) => void;
  onToolSemanticsError?: (error: string | null) => void;
  control?: Control<SwitchyardEditInput>;
  advancedOpen?: boolean;
  onAdvancedOpenChange?: (open: boolean) => void;
}

export function SwitchyardModelFields({
  accessToken,
  routerName,
  value,
  onChange,
  onToolSemanticsError,
  control,
  advancedOpen,
  onAdvancedOpenChange,
}: FieldsProps) {
  const { t } = useTranslation();
  const { data: models = [], isError } = useQuery({
    queryKey: ["availableModels", "switchyard", accessToken],
    queryFn: () => fetchAvailableModels(accessToken),
    enabled: Boolean(accessToken),
  });
  const choices = switchyardModelChoices(models, routerName);
  const toChoice = (model: string) => ({ value: model, label: model });
  return (
    <div className="space-y-6">
      <p className="text-sm text-muted-foreground">{t("addModel.switchyardRouterForm.modelFields.description")}</p>
      {isError && (
        <p role="alert" className="text-sm text-destructive">
          {t("addModel.switchyardRouterForm.modelFields.modelsLoadFailed")}
        </p>
      )}
      <SwitchyardConfigFields
        value={value}
        onChange={onChange}
        models={choices.models.map(toChoice)}
        decisionModels={choices.decisionModels.map(toChoice)}
        onToolSemanticsError={onToolSemanticsError}
        control={control}
        advancedOpen={advancedOpen}
        onAdvancedOpenChange={onAdvancedOpenChange}
      />
    </div>
  );
}

interface StageSeed {
  capable?: string;
  efficient?: string;
}

export function useSwitchyardOption(accessToken: string, routerName: string, enabled: boolean) {
  const [selected, setSelected] = useState(false);
  const [config, setConfig] = useState(emptySwitchyardConfig);
  const [toolSemanticsError, setToolSemanticsError] = useState<string | null>(null);
  const select = (seed: StageSeed) => {
    setSelected(true);
    setToolSemanticsError(null);
    setConfig((current) => ({
      ...current,
      models: {
        ...current.models,
        capable: current.models.capable || seed.capable || "",
        efficient: current.models.efficient || seed.efficient || "",
      },
    }));
  };
  return {
    selected,
    deselect: () => setSelected(false),
    option: (seed: StageSeed) =>
      enabled
        ? {
            selected,
            onSelect: () => select(seed),
            fields: (
              <SwitchyardModelFields
                accessToken={accessToken}
                routerName={routerName}
                value={config}
                onChange={setConfig}
                onToolSemanticsError={setToolSemanticsError}
              />
            ),
          }
        : undefined,
    submit: (name: string, modelInfo: SwitchyardModelInfo, resetForm: () => void, onSuccess: AutoRouterCreated) => {
      const draft = { name, config, toolSemanticsError, modelInfo };
      return handleAddSwitchyardSubmit(draft, accessToken, resetForm, onSuccess);
    },
  };
}

interface Props {
  accessToken: string;
  onSuccess: (saved: { model_name: string; switchyard_router_config: SwitchyardConfig }) => void;
  initial: { name: string; modelId: string; config: unknown };
}

export default function SwitchyardRouterForm({ accessToken, onSuccess, initial }: Props) {
  const { t } = useTranslation();
  const [initialDraft] = useState(() => switchyardEditDefaults(initial));
  const [storedConfigInvalid, setStoredConfigInvalid] = useState(!initialDraft.valid);
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const form = useZodForm(switchyardEditSchema, {
    defaultValues: initialDraft.values,
    mode: "onTouched",
  });
  const [name, config] = useWatch({ control: form.control, name: ["name", "config"] });
  const patchModel = usePatchModel(accessToken);

  const handleInvalidSubmit = useCallback(
    (errors: FieldErrors<SwitchyardEditInput>) => {
      const modelErrors = errors.config?.models;
      const hasModelError = Boolean(modelErrors?.capable || modelErrors?.efficient || modelErrors?.judge);
      if (!errors.name && !hasModelError) {
        const advancedField = firstAdvancedErrorField(errors);
        if (advancedField) {
          setAdvancedOpen(true);
          requestAnimationFrame(() => form.setFocus(advancedField));
        }
      }
    },
    [form],
  );

  const handleValidSubmit = useCallback(
    async (values: SwitchyardEditValues) => {
      form.clearErrors("root.serverError");
      setStoredConfigInvalid(false);
      try {
        const payload = toSwitchyardEditPayload(values);
        await patchModel.mutateAsync({ modelId: initial.modelId, body: payload });
        toast.success(t("addModel.switchyardRouterForm.toasts.saved"));
        onSuccess({
          model_name: payload.model_name,
          switchyard_router_config: payload.litellm_params.switchyard_router_config,
        });
      } catch (failure) {
        const result = applyServerErrors(failure, form, {
          fieldMap: SWITCHYARD_SERVER_FIELD_MAP,
          fallbackMessage: t("addModel.switchyardRouterForm.saveFailed"),
        });
        const firstAdvanced = result.mappedFields.find((field) => ADVANCED_FIELD_NAMES.has(field));
        if (firstAdvanced) {
          setAdvancedOpen(true);
          if (result.mappedFields[0] === firstAdvanced) {
            requestAnimationFrame(() => form.setFocus(firstAdvanced));
          }
        }
      }
    },
    [form, initial.modelId, onSuccess, patchModel, t],
  );

  const { isSubmitting, onSubmit } = useFormSubmitLock(form, handleValidSubmit, handleInvalidSubmit);
  const rootError =
    form.formState.errors.root?.serverError?.message ??
    (storedConfigInvalid ? t("addModel.switchyardRouterForm.invalidStoredConfig") : null);

  return (
    <form className="space-y-6" onSubmit={onSubmit} noValidate>
      <FormField
        control={form.control}
        name="name"
        label={t("addModel.switchyardRouterForm.routerName")}
        required
      >
        {(field) => <Input {...field} />}
      </FormField>
      <SwitchyardModelFields
        accessToken={accessToken}
        routerName={name}
        value={config as SwitchyardConfig}
        onChange={(next) => {
          form.setValue("config", next, { shouldDirty: true });
          if (!next.classifier) {
            form.clearErrors(["config.models.judge", "config.classifier"]);
          }
        }}
        control={form.control}
        advancedOpen={advancedOpen}
        onAdvancedOpenChange={setAdvancedOpen}
      />
      <FormErrorAlert message={rootError} />
      <div className="flex justify-end">
        <FormSubmitButton
          isSubmitting={isSubmitting}
          submittingLabel={t("addModel.switchyardRouterForm.saving")}
        >
          {t("addModel.switchyardRouterForm.saveChanges")}
        </FormSubmitButton>
      </div>
    </form>
  );
}
