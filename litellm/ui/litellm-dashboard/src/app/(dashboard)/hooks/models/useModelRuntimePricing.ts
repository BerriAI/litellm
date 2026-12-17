import { useQuery } from "@tanstack/react-query";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { backgroundFetchClient } from "@/lib/http/api";
import type { components } from "@/lib/http/schema";
import { isProxyAdminTierRole } from "@/utils/roles";
import { createQueryKeys } from "../common/queryKeysFactory";

export type RuntimePricing = components["schemas"]["RuntimePricingResponse"];
export type RuntimePrice = components["schemas"]["RuntimePrice"];

export const modelRuntimePricingKeys = createQueryKeys("modelRuntimePricing");

export const useModelRuntimePricing = (modelId: string) => {
  const { accessToken, userRole } = useAuthorized();
  const options = {
    queryKey: modelRuntimePricingKeys.detail(modelId),
    queryFn: async (): Promise<RuntimePricing> => {
      const { data } = await backgroundFetchClient.GET("/model/{model_id}/runtime_pricing", {
        params: { path: { model_id: modelId } },
      });
      if (data === undefined) {
        throw new Error("The proxy returned no runtime pricing payload");
      }
      return data;
    },
    enabled: Boolean(accessToken) && Boolean(modelId) && isProxyAdminTierRole(userRole),
    retry: false,
  };
  return useQuery(options);
};
