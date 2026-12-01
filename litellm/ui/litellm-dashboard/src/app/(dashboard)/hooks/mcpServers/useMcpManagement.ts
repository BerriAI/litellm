import { useAuth } from "@/contexts/AuthContext";
import { backgroundFetchClient } from "@/lib/http/api";
import { ApiError } from "@/lib/http/client";
import { getAuthHeaderName, getRequestBaseUrl } from "@/lib/http/runtime";
import { decodeToken } from "@/utils/jwtUtils";
import { isMcpManagementRole } from "@/utils/roles";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useMemo } from "react";

export function useMcpManagement() {
  const { token } = useAuth();
  const session = decodeToken(token);
  const scoped = isMcpManagementRole(session?.user_role);
  const key = typeof session?.key === "string" ? session.key : null;
  const principal = typeof session?.user_id === "string" ? session.user_id : null;
  const authHeader = typeof session?.auth_header_name === "string" ? session.auth_header_name : getAuthHeaderName();
  const baseUrl = getRequestBaseUrl();
  const role = session?.user_role;
  const scope = useMemo(
    () => ["mcp-management", baseUrl, principal, role, key] as const,
    [baseUrl, principal, role, key],
  );
  const queryClient = useQueryClient();
  const capabilityOptions = {
    queryKey: [...scope, "capabilities"],
    enabled: scoped && key !== null,
    queryFn: async ({ signal }: { signal: AbortSignal }) => {
      const result = await backgroundFetchClient.GET("/v1/mcp/management-capabilities", {
        headers: { [authHeader]: `Bearer ${key}` },
        signal,
      });
      if (!result.data) throw new Error("Missing MCP management capabilities");
      return result.data;
    },
    retry: false,
    staleTime: 5_000,
    refetchInterval: 15_000,
    gcTime: 0,
  };
  const query = useQuery(capabilityOptions);
  const { refetch } = query;
  useEffect(() => {
    if (!scoped) return;
    const unsubscribe = queryClient.getQueryCache().subscribe((event) => {
      if (event.type !== "updated" || event.action.type !== "error") return;
      const queryKey = event.query.queryKey;
      if (!scope.every((part, index) => queryKey[index] === part) || queryKey[scope.length] === "capabilities") return;
      if (event.action.error instanceof ApiError && event.action.error.status === 403) void refetch();
    });
    return unsubscribe;
  }, [scoped, queryClient, scope, refetch]);
  return { scoped, scope, query, request: { headers: { [authHeader]: `Bearer ${key}` } }, key };
}
