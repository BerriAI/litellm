import { useQuery, type UseQueryOptions } from "@tanstack/react-query";
import { createApiClient } from "@/lib/http/client";

export function usePublicSkillIndex(gatewayUrl: string, enabled: boolean) {
  const options: UseQueryOptions<unknown> = {
    queryKey: ["public-skill-index", gatewayUrl],
    queryFn: ({ signal }) =>
      createApiClient({ getBaseUrl: () => gatewayUrl }).get<unknown>("/.well-known/agent-skills/index.json", {
        signal,
        credentials: "omit",
        redirect: "error",
      }),
    enabled,
    retry: false,
    staleTime: Infinity,
    gcTime: 0,
    refetchOnMount: "always",
  };
  const index = useQuery(options);
  return index.isSuccess && !index.isFetching ? index.data : undefined;
}
