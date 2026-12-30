// fetch_models.ts

import { excludeProxyWideSentinel } from "@/components/key_team_helpers/fetch_available_models_team_key";
import { modelAvailableCall, modelHubCall } from "@/components/networking";

export interface ModelGroup {
  model_group: string;
  providers?: string[];
  mode?: string;
  supports_reasoning?: boolean;
  supports_fast_mode?: boolean;
  supports_background_chat?: boolean;
  supports_web_search?: boolean;
  supported_reasoning_efforts?: string[] | null;
  supported_endpoints?: string[];
}

interface AvailableModel {
  model_group?: string | null;
  model_name?: string | null;
  id?: string | null;
  providers?: string[] | null;
  mode?: string | null;
  supports_reasoning?: boolean | null;
  supports_fast_mode?: boolean | null;
  supports_background_chat?: boolean | null;
  supports_web_search?: boolean | null;
  supported_reasoning_efforts?: string[] | null;
  supported_endpoints?: string[] | null;
}

const toModelGroup = (item: AvailableModel): ModelGroup => {
  const groupName = (item.model_group || item.id || item.model_name) ?? "";
  return {
    model_group: groupName,
    ...(item.providers && { providers: item.providers }),
    ...(item.mode && { mode: item.mode }),
    ...(item.supports_reasoning === true && { supports_reasoning: true }),
    ...(item.supports_web_search === true && { supports_web_search: true }),
    ...(item.supports_background_chat === true && { supports_background_chat: true }),
    ...(item.supports_fast_mode === true && { supports_fast_mode: true }),
    ...(item.supported_reasoning_efforts !== undefined && {
      supported_reasoning_efforts: item.supported_reasoning_efforts,
    }),
    ...(item.supported_endpoints && { supported_endpoints: item.supported_endpoints }),
  };
};

export const fetchAvailableModelsForTeam = async (accessToken: string, teamId: string): Promise<ModelGroup[]> => {
  const response = await modelAvailableCall(accessToken, "", "", false, teamId);
  const modelNames: string[] = (response?.data ?? []).map((model: { id: string }) => model.id);

  return excludeProxyWideSentinel(Array.from(new Set(modelNames)))
    .sort((a, b) => a.localeCompare(b))
    .map((model) => ({ model_group: model }));
};

/**
 * Fetches available models using modelHubCall and formats them for the selection dropdown.
 */
export const fetchAvailableModels = async (accessToken: string, teamId?: string): Promise<ModelGroup[]> => {
  try {
    const fetchedModels = await modelHubCall(accessToken, teamId);
    const fetchedData: unknown = fetchedModels?.data;
    const models: ModelGroup[] = (Array.isArray(fetchedData) ? fetchedData : [])
      .map(toModelGroup)
      .filter((model: ModelGroup) => model.model_group !== "")
      .sort((a: ModelGroup, b: ModelGroup) => a.model_group.localeCompare(b.model_group));
    return Array.from(new Map(models.map((model) => [model.model_group, model])).values());
  } catch (error) {
    console.error("Error fetching model info:", error);
    throw error;
  }
};

export const fetchAutoRouterModels = async (
  accessToken: string,
  teamId: string | null | undefined,
): Promise<ModelGroup[]> =>
  teamId
    ? (await fetchAvailableModels(accessToken, teamId)).filter(
        (model) => model.model_group !== "all-proxy-models" && !model.providers?.includes("a2a"),
      )
    : [];
