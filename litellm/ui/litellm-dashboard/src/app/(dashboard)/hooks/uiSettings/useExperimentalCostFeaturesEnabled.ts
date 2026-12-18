import { useUISettings } from "./useUISettings";

export const EXPERIMENTAL_COST_FEATURES_SETTING_KEY = "enable_experimental_cost_features";

/**
 * Whether the proxy opted into the cost features that ship before launch: provider cost
 * reconciliation and prompt cache alerts.
 *
 * Derived on the proxy from LITELLM_ENABLE_EXPERIMENTAL_COST_FEATURES and returned read-only on
 * /get/ui_settings. Anything other than an explicit true (including a settings fetch that has
 * not resolved) counts as off.
 */
export const useExperimentalCostFeaturesEnabled = (): boolean => {
  const { data } = useUISettings();
  return data?.values?.[EXPERIMENTAL_COST_FEATURES_SETTING_KEY] === true;
};
