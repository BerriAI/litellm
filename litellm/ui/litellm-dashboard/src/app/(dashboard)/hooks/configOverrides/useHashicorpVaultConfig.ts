import { getHashicorpVaultConfig, type HashicorpVaultConfigResponse } from "./hashicorpVaultApi";
import { useQuery, type UseQueryOptions } from "@tanstack/react-query";
import useAuthorized from "../useAuthorized";
import { createQueryKeys } from "../common/queryKeysFactory";

export const hashicorpVaultKeys = createQueryKeys("hashicorpVaultConfig");

export const useHashicorpVaultConfig = () => {
  const { accessToken } = useAuthorized();

  const options: UseQueryOptions<HashicorpVaultConfigResponse> = {
    queryKey: hashicorpVaultKeys.list({}),
    queryFn: async () => {
      if (!accessToken) {
        throw new Error("Access token is required");
      }
      return getHashicorpVaultConfig(accessToken);
    },
    enabled: !!accessToken,
    staleTime: 60 * 60 * 1000,
    gcTime: 60 * 60 * 1000,
  };
  return useQuery(options);
};
