import { useEffect, useRef } from "react";
import { listMCPTools } from "../networking";

export type DiscoveryFailure = "toolsUnavailable" | "noTools" | "accessDenied" | "unreachable";
type DiscoveryResult = DiscoveryFailure | "available" | "superseded";

export function useChatToolDiscovery(accessToken: string) {
  const latest = useRef(new Map<string, ReturnType<typeof listMCPTools>>());

  useEffect(() => {
    const requests = latest.current;
    return () => requests.clear();
  }, [accessToken]);

  return async (id: string): Promise<DiscoveryResult> => {
    const request = listMCPTools(accessToken, id);
    latest.current.set(id, request);
    const result = await request.catch(() => null);
    if (latest.current.get(id) !== request) return "superseded";
    latest.current.delete(id);

    if (!result) return "toolsUnavailable";
    if (!result.error) return result.tools?.length ? "available" : "noTools";
    if ((result.details?.detail?.error ?? result.error) === "unreachable") return "unreachable";
    return result.status === 403 ? "accessDenied" : "toolsUnavailable";
  };
}
