import type { ProxyConfigResponse } from "@/app/(dashboard)/hooks/proxyConfig/useProxyConfig";
import type { ModelSettingsFields } from "./schema";

export const configToModelSettings = (config: ProxyConfigResponse | undefined): ModelSettingsFields => {
  const raw = config?.find((field) => field.field_name === "store_model_in_db")?.field_value;
  return {
    store_model_in_db: typeof raw === "boolean" || typeof raw === "string" ? raw : false,
  };
};
