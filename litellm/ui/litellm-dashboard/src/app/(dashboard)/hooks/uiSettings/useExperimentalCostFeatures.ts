import { useUISettings } from "./useUISettings";

const useEnvGatedFeature = (settingKey: string): boolean => {
  const { data } = useUISettings();
  return data?.values?.[settingKey] === true;
};

/**
 * Whether the proxy opted into provider cost reconciliation, which ships before launch.
 *
 * Derived on the proxy from LITELLM_ENABLE_EXPERIMENTAL_SPEND_RECONCILIATION and returned read-only on
 * /get/ui_settings. Anything other than an explicit true (including a settings fetch that has
 * not resolved) counts as off.
 */
export const useSpendReconciliationEnabled = (): boolean => useEnvGatedFeature("enable_spend_reconciliation");

/**
 * Whether the proxy opted into prompt cache alerts and the Prompt Caching view, which ship before
 * launch. Derived from LITELLM_ENABLE_EXPERIMENTAL_PROMPT_CACHE_ALERTS the same way.
 */
export const usePromptCacheAlertsEnabled = (): boolean => useEnvGatedFeature("enable_prompt_cache_alerts");
