import { apiClient } from "@/components/networking";
import type { components } from "@/lib/http/schema";

export type HashicorpVaultConfig = components["schemas"]["HashicorpVaultConfig"];

export interface HashicorpVaultConfigResponse
  extends Omit<components["schemas"]["ConfigOverrideSettingsResponse"], "values" | "field_schema"> {
  values: HashicorpVaultConfig;
  field_schema: {
    description?: string;
    properties: Partial<Record<keyof HashicorpVaultConfig, { description?: string; type?: string }>>;
  };
}

export interface HashicorpVaultStatusResponse {
  status: string;
  message: string;
}

const HASHICORP_VAULT_PATH = "/config_overrides/hashicorp_vault";

export const getHashicorpVaultConfig = (accessToken: string): Promise<HashicorpVaultConfigResponse> =>
  apiClient.get<HashicorpVaultConfigResponse>(HASHICORP_VAULT_PATH, { accessToken });

export const updateHashicorpVaultConfig = (
  accessToken: string,
  config: HashicorpVaultConfig,
): Promise<HashicorpVaultStatusResponse> =>
  apiClient.post<HashicorpVaultStatusResponse>(HASHICORP_VAULT_PATH, { accessToken, body: config });

export const deleteHashicorpVaultConfig = (accessToken: string): Promise<HashicorpVaultStatusResponse> =>
  apiClient.delete<HashicorpVaultStatusResponse>(HASHICORP_VAULT_PATH, { accessToken });

export const testHashicorpVaultConnection = (accessToken: string): Promise<HashicorpVaultStatusResponse> =>
  apiClient.post<HashicorpVaultStatusResponse>(`${HASHICORP_VAULT_PATH}/test_connection`, { accessToken });
