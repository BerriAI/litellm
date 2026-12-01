import { useQuery } from "@tanstack/react-query";
import {
  fetchMcpManagementCapabilities,
  type MCPManagementCapabilitiesResponse,
} from "@/utils/mcpCapabilities";

export const useMCPManagementCapabilities = (accessToken: string | null) => {
  const queryOptions = {
    queryKey: ["mcpManagementCapabilities", accessToken],
    queryFn: () => fetchMcpManagementCapabilities(accessToken!),
    enabled: Boolean(accessToken),
    staleTime: 60_000,
    retry: false,
  };
  return useQuery<MCPManagementCapabilitiesResponse>(queryOptions);
};
