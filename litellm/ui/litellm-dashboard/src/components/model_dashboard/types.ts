export interface PerSecondCostTier {
  resolution: string;
  cost: number;
}

export interface ModelInfo {
  id: string;
  logo_url?: string | null;
  created_at: string;
  updated_at: string;
  created_by: string;
  team_id: string;
  db_model: boolean;
  access_groups: string[] | null;
  blocked?: boolean;
  team_public_model_name?: string;
  key?: string;
  mode?: string | null;
  input_cost_per_image?: number | null;
  output_cost_per_image?: number | null;
  input_cost_per_image_token?: number | null;
  output_cost_per_image_token?: number | null;
  input_cost_per_token?: number | null;
  output_cost_per_token?: number | null;
  provider_specific_entry?: { volcengine_image?: { free_input_images?: number } };
  pricing_overrides?: string[];
}

export interface LiteLLMParams {
  model: string;
  api_base?: string;
  input_cost_per_token?: number;
  output_cost_per_token?: number;
  custom_llm_provider?: string;
  litellm_credential_name?: string;
  [key: string]: any;
}

export interface RuntimePrice {
  field: string;
  value: unknown;
  source: "litellm_params" | "model_info" | "cost_map";
}

/** The `runtime_pricing` object the model info routes attach to each row: the prices that bill and where each comes from. */
export interface RuntimePricing {
  billed_from: "deployment" | "cost_map" | "unresolved";
  cost_map_key: string | null;
  inherits_from: string | null;
  base_model: string | null;
  pricing_provider: string | null;
  request_dependent: boolean;
  provider_cost_beats_custom_price: boolean;
  custom_priced: boolean;
  prices: RuntimePrice[];
  ptu: {
    ptu_count: number | string | null;
    cost_per_ptu_per_hour: number | string | null;
    ptu_effective_from: string | null;
    ptu_effective_to: string | null;
    bills_flat_cost: boolean;
  } | null;
}

export interface ModelData {
  runtime_pricing?: RuntimePricing | null;
  model_info: ModelInfo;
  model_name: string;
  provider: string;
  litellm_model_name: string;
  input_cost: string | null;
  output_cost: string | null;
  input_cost_per_second?: number | null;
  output_cost_per_second?: number | null;
  output_cost_per_second_tiers?: PerSecondCostTier[];
  max_tokens?: number;
  max_input_tokens?: number;
  api_base?: string;
  litellm_params: LiteLLMParams;
  cleanedLitellmParams: Record<string, any>;
  accessToken?: string;
}

export interface ModelDashboardProps {
  accessToken: string;
  token: string;
  userRole: string;
  userID: string;
  modelData: { data: ModelData[] };
  keys: any[];
  setModelData: (data: any) => void;
  premiumUser: boolean;
  teams: any[];
}
