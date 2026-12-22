"use client";

import { useId, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Dialog, DialogContent, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { fetchAvailableModels } from "@/components/llm_calls/fetch_models";
import {
  emissaryRouterModelsCall,
  modelPatchUpdateCall,
  type EmissaryRouterModelsResponse,
} from "@/components/networking";
import { productNames } from "@/i18n/untranslated/productNames";
import type { VendorCard } from "./AutoRouterClassifierTabs";
import EmissaryConfigFields from "./EmissaryConfigFields";
import { type AutoRouterCreated, handleAddEmissarySubmit } from "./handle_add_auto_router_submit";
import {
  chooseEmissaryRouterModel,
  emissaryConfigSchema,
  emissaryConnectionError,
  emissaryRouterModelsRequest,
  emissaryRouterPayload,
  emissarySaveError,
  emptyEmissaryConfig,
  parseEmissaryRouterModels,
  type EmissaryConfig,
  type EmissaryRouterModel,
} from "./emissary_config";

const EMISSARY_DEFAULT_API_BASE = "https://api.withemissary.com";

interface EmissaryCatalog {
  defaultRouterModel: string | null;
  routerModels: EmissaryRouterModel[];
  suggestedMapping: EmissaryRouterModelsResponse["suggested_mapping"];
}

export interface EmissaryDraft {
  config: EmissaryConfig;
  apiKey: string;
  apiBase: string;
  catalog: EmissaryCatalog | null;
}

const emptyDraft = (): EmissaryDraft => ({ config: emptyEmissaryConfig(), apiKey: "", apiBase: "", catalog: null });

const toCatalog = (response: EmissaryRouterModelsResponse): EmissaryCatalog => ({
  defaultRouterModel: response.default,
  routerModels: parseEmissaryRouterModels(response.router_models),
  suggestedMapping: response.suggested_mapping,
});

// A router with no router model yet starts on the one Emissary recommends.
const withCatalog = (draft: EmissaryDraft, catalog: EmissaryCatalog): EmissaryDraft => {
  const start =
    catalog.routerModels.find((model) => model.id === catalog.defaultRouterModel) ?? catalog.routerModels[0];
  const config =
    draft.config.router_model || !start
      ? draft.config
      : chooseEmissaryRouterModel(draft.config, start, catalog.suggestedMapping[start.id]);
  return { ...draft, catalog, config };
};

interface Props {
  mode: "add" | "edit";
  accessToken: string;
  routerName: string;
  /** Edit mode: the saved router whose stored key lists the router models while the key field is blank. */
  modelId?: string;
  storedApiBase?: string;
  value: EmissaryDraft;
  onChange: (value: EmissaryDraft) => void;
}

interface ConnectionFieldsProps {
  mode: Props["mode"];
  value: EmissaryDraft;
  onChange: (value: EmissaryDraft) => void;
}

function ConnectionFields({ mode, value, onChange }: ConnectionFieldsProps) {
  const { t } = useTranslation();
  const id = useId();
  return (
    <div className="grid gap-5 md:grid-cols-2">
      <div className="min-w-0 space-y-2">
        <label htmlFor={`${id}-key`} className="text-sm font-medium">
          {t("addModel.emissaryRouterForm.apiKey")}
        </label>
        <Input
          id={`${id}-key`}
          type="password"
          autoComplete="new-password"
          value={value.apiKey}
          placeholder={mode === "edit" ? t("addModel.emissaryRouterForm.keepApiKey") : undefined}
          onChange={(event) => onChange({ ...value, apiKey: event.target.value })}
        />
        <p className="text-xs text-muted-foreground">
          {t(mode === "edit" ? "addModel.emissaryRouterForm.apiKeyEditHint" : "addModel.emissaryRouterForm.apiKeyHint")}
        </p>
      </div>
      <div className="min-w-0 space-y-2">
        <label htmlFor={`${id}-base`} className="text-sm font-medium">
          {t("addModel.emissaryRouterForm.apiBase")}
        </label>
        <Input
          id={`${id}-base`}
          type="url"
          value={value.apiBase}
          placeholder={EMISSARY_DEFAULT_API_BASE}
          onChange={(event) => onChange({ ...value, apiBase: event.target.value })}
        />
      </div>
    </div>
  );
}

interface LoadStatusProps {
  error: string | null;
  modelsError: boolean;
  empty: boolean;
}

function LoadStatus({ error, modelsError, empty }: LoadStatusProps) {
  const { t } = useTranslation();
  return (
    <>
      {error && (
        <p role="alert" className="text-sm text-destructive">
          {error}
        </p>
      )}
      {modelsError && (
        <p role="alert" className="text-sm text-destructive">
          {t("addModel.emissaryRouterForm.modelsLoadFailed")}
        </p>
      )}
      {empty && <p className="text-sm text-muted-foreground">{t("addModel.emissaryRouterForm.noRouterModels")}</p>}
    </>
  );
}

export default function EmissaryRouterForm({
  mode,
  accessToken,
  routerName,
  modelId,
  storedApiBase,
  value,
  onChange,
}: Props) {
  const { t } = useTranslation();
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const saved = mode === "edit" && modelId ? { modelId } : undefined;
  const { data: models = [], isError: modelsError } = useQuery({
    queryKey: ["availableModels", "emissary", accessToken],
    queryFn: () => fetchAvailableModels(accessToken),
    enabled: Boolean(accessToken),
  });
  const stored = useQuery({
    queryKey: ["emissaryRouterModels", accessToken, modelId],
    queryFn: async () => toCatalog(await emissaryRouterModelsCall(accessToken, { model_id: modelId })),
    enabled: saved !== undefined,
  });
  const catalog = value.catalog ?? stored.data ?? null;
  const shownError = error ?? (value.catalog ? null : stored.error?.message ?? null);
  const load = async () => {
    const invalid = emissaryConnectionError(value, storedApiBase);
    if (invalid) return setError(invalid);
    setLoading(true);
    setError(null);
    try {
      const response = await emissaryRouterModelsCall(accessToken, emissaryRouterModelsRequest(value, saved));
      onChange(withCatalog(value, toCatalog(response)));
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : t("addModel.emissaryRouterForm.loadFailed"));
    } finally {
      setLoading(false);
    }
  };
  return (
    <div className="space-y-6">
      <ConnectionFields mode={mode} value={value} onChange={onChange} />
      <Button type="button" variant="outline" disabled={loading} onClick={() => void load()}>
        {loading ? t("addModel.emissaryRouterForm.loading") : t("addModel.emissaryRouterForm.loadRouterModels")}
      </Button>
      <LoadStatus error={shownError} modelsError={modelsError} empty={catalog?.routerModels.length === 0} />
      {Boolean(catalog?.routerModels.length || value.config.router_model) && (
        <EmissaryConfigFields
          config={value.config}
          onChange={(config) => onChange({ ...value, config })}
          routerModels={catalog?.routerModels ?? []}
          suggestedMapping={catalog?.suggestedMapping ?? {}}
          modelGroups={models.map((model) => model.model_group)}
          routerName={routerName}
        />
      )}
    </div>
  );
}

export function useEmissaryOption(accessToken: string, routerName: string, enabled: boolean) {
  const { t } = useTranslation();
  const [selected, setSelected] = useState(false);
  const [draft, setDraft] = useState(emptyDraft);
  return {
    selected,
    deselect: () => setSelected(false),
    option: (deselectOthers: () => void): VendorCard | undefined =>
      enabled
        ? {
            value: "emissary",
            label: productNames.emissary,
            description: t("addModel.emissaryRouterForm.cardDescription"),
            selected,
            onSelect: () => {
              deselectOthers();
              setSelected(true);
            },
            fields: (
              <EmissaryRouterForm
                mode="add"
                accessToken={accessToken}
                routerName={routerName}
                value={draft}
                onChange={setDraft}
              />
            ),
          }
        : undefined,
    submit: (
      name: string,
      modelInfo: { team_id?: string; access_groups?: string[] },
      resetForm: () => void,
      onSuccess: AutoRouterCreated,
    ) => {
      const { config, apiKey, apiBase } = draft;
      const router = { name, config, apiKey, apiBase, modelInfo };
      // Clearing the draft after a create drops the typed key from memory.
      const reset = () => {
        setDraft(emptyDraft());
        resetForm();
      };
      return handleAddEmissarySubmit(router, accessToken, reset, onSuccess);
    },
  };
}

interface SavedEmissaryRouter {
  model_name: string;
  litellm_params: { emissary_router_config?: unknown; api_base?: string | null };
  model_info: { id: string };
}

interface EditFormProps {
  accessToken: string;
  modelData: SavedEmissaryRouter;
  onSaved: (payload: ReturnType<typeof emissaryRouterPayload>) => void;
}

function EmissaryRouterEditForm({ accessToken, modelData, onSaved }: EditFormProps) {
  const { t } = useTranslation();
  const id = useId();
  const storedApiBase = modelData.litellm_params.api_base ?? undefined;
  const [initial] = useState(() => emissaryConfigSchema.safeParse(modelData.litellm_params.emissary_router_config));
  const [name, setName] = useState(modelData.model_name);
  const [draft, setDraft] = useState<EmissaryDraft>(() => ({
    ...emptyDraft(),
    config: initial.success ? initial.data : emptyEmissaryConfig(),
    apiBase: storedApiBase ?? "",
  }));
  const [error, setError] = useState<string | null>(() =>
    initial.success ? null : t("addModel.emissaryRouterForm.invalidStoredConfig"),
  );
  const [saving, setSaving] = useState(false);
  const save = async () => {
    const invalid = emissaryConnectionError(draft, storedApiBase) ?? emissarySaveError(name, draft.config);
    if (invalid) return setError(invalid);
    setSaving(true);
    setError(null);
    try {
      // A blank key field leaves api_key out of the PATCH, so the stored key is kept.
      const payload = emissaryRouterPayload(name, draft.config, draft);
      await modelPatchUpdateCall(accessToken, payload, modelData.model_info.id);
      onSaved(payload);
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : t("addModel.emissaryRouterForm.saveFailed"));
    } finally {
      setSaving(false);
    }
  };
  return (
    <form
      className="space-y-6"
      onSubmit={(event) => {
        event.preventDefault();
        void save();
      }}
    >
      <div className="space-y-2">
        <label htmlFor={`${id}-name`} className="text-sm font-medium">
          {t("addModel.emissaryRouterForm.routerName")}
        </label>
        <Input id={`${id}-name`} value={name} onChange={(event) => setName(event.target.value)} />
      </div>
      <EmissaryRouterForm
        mode="edit"
        accessToken={accessToken}
        routerName={name}
        modelId={modelData.model_info.id}
        storedApiBase={storedApiBase}
        value={draft}
        onChange={setDraft}
      />
      {error && (
        <p role="alert" className="text-sm text-destructive">
          {error}
        </p>
      )}
      <div className="flex justify-end">
        <Button type="submit" disabled={saving}>
          {saving ? t("addModel.emissaryRouterForm.saving") : t("addModel.emissaryRouterForm.saveChanges")}
        </Button>
      </div>
    </form>
  );
}

interface EditDialogProps {
  isVisible: boolean;
  onCancel: () => void;
  onSuccess: (updated: SavedEmissaryRouter) => void;
  accessToken: string;
  modelData: SavedEmissaryRouter;
}

export function EmissaryEditDialog({ isVisible, onCancel, onSuccess, accessToken, modelData }: EditDialogProps) {
  const { t } = useTranslation();
  return (
    <Dialog
      open={isVisible}
      onOpenChange={(open) => {
        if (!open) onCancel();
      }}
    >
      <DialogContent className="max-h-[90vh] overflow-y-auto sm:max-w-3xl">
        <DialogHeader>
          <DialogTitle>{t("editAutoRouter.editAutoRouterModal.emissaryTitle")}</DialogTitle>
        </DialogHeader>
        <EmissaryRouterEditForm
          key={modelData.model_info.id}
          accessToken={accessToken}
          modelData={modelData}
          onSaved={({ model_name, litellm_params: { emissary_router_config, api_base } }) => {
            onSuccess({
              ...modelData,
              model_name,
              litellm_params: {
                ...modelData.litellm_params,
                emissary_router_config,
                ...(api_base ? { api_base } : {}),
              },
            });
            onCancel();
          }}
        />
      </DialogContent>
    </Dialog>
  );
}
