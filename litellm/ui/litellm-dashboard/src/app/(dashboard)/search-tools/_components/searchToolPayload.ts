import type { SearchToolInfo, SearchToolLiteLLMParams } from "./types";

export interface SearchToolFormValues {
  search_tool_name: string;
  search_provider: string;
  api_key?: string | null;
  description?: string | null;
  input_cost_per_query?: number | null;
}

export interface SearchToolPayload {
  search_tool_name: string;
  litellm_params: SearchToolLiteLLMParams;
  search_tool_info: SearchToolInfo | undefined;
}

export const buildSearchToolPayload = (
  values: SearchToolFormValues,
  storedParams?: SearchToolLiteLLMParams,
): SearchToolPayload => ({
  search_tool_name: values.search_tool_name,
  litellm_params: {
    ...(storedParams?.search_provider === values.search_provider ? storedParams : {}),
    search_provider: values.search_provider,
    api_key: values.api_key,
    input_cost_per_query: values.input_cost_per_query,
  },
  search_tool_info: values.description ? { description: values.description } : undefined,
});
