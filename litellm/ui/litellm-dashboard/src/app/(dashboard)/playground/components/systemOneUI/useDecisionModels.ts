import { useDebouncedValue } from "@tanstack/react-pacer/debouncer";
import { useQuery } from "@tanstack/react-query";
import { useMemo } from "react";
import { fetchDecisionModelCatalog, type DecisionModelInfo } from "../../llm_calls/system_one";

export type ApiKeySource = "session" | "custom";

export interface DecisionModelsLookup {
  decisionModels: string[];
  decisionModelInfo: Record<string, DecisionModelInfo>;
  isLoaded: boolean;
}

const TYPED_KEY_DEBOUNCE_WAIT_MS = 400;
const NO_DECISION_MODELS: string[] = [];
const NO_DECISION_MODEL_INFO: Record<string, DecisionModelInfo> = {};

export function useDecisionModels(
  apiKeySource: ApiKeySource,
  apiKey: string,
  customBaseUrl: string | undefined,
): DecisionModelsLookup {
  const typedApiKey = apiKeySource === "custom" ? apiKey : "";
  const [settledTypedApiKey] = useDebouncedValue(typedApiKey, { wait: TYPED_KEY_DEBOUNCE_WAIT_MS });
  const lookupApiKey = apiKeySource === "session" ? apiKey : settledTypedApiKey;
  const queryOptions = {
    queryKey: ["playground", "systemOne", "decisionModels", customBaseUrl ?? "", lookupApiKey],
    queryFn: ({ signal }: { signal: AbortSignal }) => fetchDecisionModelCatalog(lookupApiKey, customBaseUrl, signal),
    enabled: lookupApiKey !== "",
    retry: false,
    staleTime: 60 * 1000,
  };
  const query = useQuery(queryOptions);
  const decisionModels = useMemo(
    () => (query.data ? query.data.map((entry) => entry.model_group) : NO_DECISION_MODELS),
    [query.data],
  );
  const decisionModelInfo = useMemo(
    () =>
      query.data ? Object.fromEntries(query.data.map((entry) => [entry.model_group, entry])) : NO_DECISION_MODEL_INFO,
    [query.data],
  );
  return { decisionModels, decisionModelInfo, isLoaded: query.isSuccess };
}
