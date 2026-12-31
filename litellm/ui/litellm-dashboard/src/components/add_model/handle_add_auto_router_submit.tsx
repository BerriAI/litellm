import { z } from "zod";
import type { AutoRouterDeployment } from "@/app/(dashboard)/hooks/models/useModels";
import { modelCreateCall } from "../networking";
import { toast } from "@/lib/toast";
import i18n from "@/i18n/i18n";
import type { ComplexityRouterConfigPayload } from "./build_complexity_router_config";
import type { AutoRouterCompressionLitellmParams } from "./buildAutoRouterCompression";
import { switchyardRouterPayload, switchyardSaveError, type SwitchyardConfig } from "./switchyard_config";
import {
  emissaryConnectionError,
  emissaryRouterPayload,
  emissarySaveError,
  type EmissaryConfig,
  type EmissaryConnection,
} from "./emissary_config";

export interface AddAutoRouterValues extends AutoRouterCompressionLitellmParams {
  auto_router_name: string;
  auto_router_default_model: string | undefined;
  model_type: "complexity_router";
  complexity_router_config: ComplexityRouterConfigPayload;
  team_id?: string;
  model_access_group?: string[];
}

export type AutoRouterCreated = (created: AutoRouterDeployment | null) => void;

// The stored row /model/new returns encrypts every litellm_params string, so only its id and
// audit fields are read back. The list row is built from the display fields that were submitted.
const createdRow = z.object({
  model_id: z.string(),
  created_at: z.string().nullish(),
  created_by: z.string().nullish(),
});

const createdDeployment = (
  response: unknown,
  modelName: string,
  litellmParams: NonNullable<AutoRouterDeployment["litellm_params"]>,
  teamId: string | undefined,
): AutoRouterDeployment | null => {
  const row = createdRow.safeParse(response).data;
  if (!row) return null;
  return {
    model_name: modelName,
    litellm_params: litellmParams,
    model_info: {
      id: row.model_id,
      db_model: true,
      created_at: row.created_at,
      created_by: row.created_by,
      team_id: teamId ?? null,
    },
  };
};

export const handleAddAutoRouterSubmit = async (
  values: AddAutoRouterValues,
  accessToken: string,
  resetForm: () => void,
  callback?: AutoRouterCreated,
) => {
  try {
    const autoRouterConfig = {
      model_name: values.auto_router_name,
      litellm_params: {
        model: "auto_router/complexity_router",
        complexity_router_config: values.complexity_router_config,
        complexity_router_default_model: values.auto_router_default_model,
        ...(values.auto_router_routing_compression === undefined
          ? {}
          : {
              auto_router_routing_compression: values.auto_router_routing_compression,
            }),
        ...(values.auto_router_model_compression === undefined
          ? {}
          : {
              auto_router_model_compression: values.auto_router_model_compression,
            }),
      },
      model_info: {
        ...(values.team_id ? { team_id: values.team_id } : {}),
        ...(values.model_access_group?.length ? { access_groups: values.model_access_group } : {}),
      },
    };

    const created = await modelCreateCall(accessToken, autoRouterConfig);

    toast.success(i18n.t("addModel.handleAddAutoRouterSubmit.created", { name: values.auto_router_name }));

    resetForm();

    if (callback) {
      callback(
        createdDeployment(
          created,
          values.auto_router_name,
          {
            model: autoRouterConfig.litellm_params.model,
            complexity_router_config: {
              tiers: values.complexity_router_config.tiers,
              classifier_type: values.complexity_router_config.classifier_type,
            },
            complexity_router_default_model: values.auto_router_default_model,
          },
          values.team_id,
        ),
      );
    }
  } catch (error) {
    console.error("Failed to add auto router:", error);
    toast.fromError(i18n.t("addModel.handleAddAutoRouterSubmit.failed", { error: String(error) }));
  }
};

export interface SwitchyardModelInfo {
  team_id?: string;
  access_groups?: string[];
}

export const handleAddSwitchyardSubmit = async (
  draft: { name: string; config: SwitchyardConfig; toolSemanticsError: string | null; modelInfo: SwitchyardModelInfo },
  accessToken: string,
  resetForm: () => void,
  callback: AutoRouterCreated,
) => {
  const invalid = draft.toolSemanticsError ?? switchyardSaveError(draft.name, draft.config);
  if (invalid) return toast.fromError(invalid);
  try {
    const payload = switchyardRouterPayload(draft.name, draft.config);
    const created = await modelCreateCall(accessToken, { ...payload, model_info: draft.modelInfo });
    toast.success(i18n.t("addModel.handleAddAutoRouterSubmit.created", { name: draft.name }));
    resetForm();
    callback(
      createdDeployment(
        created,
        payload.model_name,
        {
          model: payload.litellm_params.model,
          switchyard_router_config: { models: payload.litellm_params.switchyard_router_config.models },
        },
        draft.modelInfo.team_id,
      ),
    );
  } catch (error) {
    toast.fromError(i18n.t("addModel.handleAddAutoRouterSubmit.failed", { error: String(error) }));
  }
};

export const handleAddEmissarySubmit = async (
  draft: EmissaryConnection & {
    name: string;
    config: EmissaryConfig;
    modelInfo: { team_id?: string; access_groups?: string[] };
  },
  accessToken: string,
  resetForm: () => void,
  callback: AutoRouterCreated,
) => {
  const invalid = emissaryConnectionError(draft) ?? emissarySaveError(draft.name, draft.config);
  if (invalid) return toast.fromError(invalid);
  try {
    const payload = emissaryRouterPayload(draft.name, draft.config, draft);
    const created = await modelCreateCall(accessToken, { ...payload, model_info: draft.modelInfo });
    toast.success(i18n.t("addModel.handleAddAutoRouterSubmit.created", { name: payload.model_name }));
    resetForm();
    callback(
      createdDeployment(
        created,
        payload.model_name,
        {
          model: payload.litellm_params.model,
          emissary_router_config: { models: payload.litellm_params.emissary_router_config.models },
        },
        draft.modelInfo.team_id,
      ),
    );
  } catch (error) {
    toast.fromError(i18n.t("addModel.handleAddAutoRouterSubmit.failed", { error: String(error) }));
  }
};
