import { getProxyBaseUrl, getGlobalLitellmHeaderName } from "@/components/networking";
import { createApiClient } from "@/lib/http/client";
import type { components } from "@/lib/http/schema";

export type CyberArkConfig = components["schemas"]["CyberArkConfig"];

export interface CyberArkConfigResponse
  extends Omit<components["schemas"]["ConfigOverrideSettingsResponse"], "values" | "field_schema"> {
  values: CyberArkConfig;
  field_schema: {
    description?: string;
    properties: Partial<Record<keyof CyberArkConfig, { description?: string; type?: string }>>;
  };
}

export interface CyberArkStatusResponse {
  status: string;
  message: string;
}

const apiClient = createApiClient({
  getBaseUrl: getProxyBaseUrl,
  getAuthHeaderName: getGlobalLitellmHeaderName,
});

export const getCyberArkConfig = async (accessToken: string): Promise<CyberArkConfigResponse> =>
  apiClient.get<CyberArkConfigResponse>("/config_overrides/cyberark", { accessToken });

export const updateCyberArkConfig = async (
  accessToken: string,
  config: CyberArkConfig,
): Promise<CyberArkStatusResponse> =>
  apiClient.post<CyberArkStatusResponse>("/config_overrides/cyberark", { accessToken, body: config });

export const deleteCyberArkConfig = async (accessToken: string): Promise<CyberArkStatusResponse> =>
  apiClient.delete<CyberArkStatusResponse>("/config_overrides/cyberark", { accessToken });

export const testCyberArkConnection = async (accessToken: string): Promise<CyberArkStatusResponse> =>
  apiClient.post<CyberArkStatusResponse>("/config_overrides/cyberark/test_connection", { accessToken });
