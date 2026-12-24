import { getProxyBaseUrl, getUiSettings } from "@/components/networking";
import { useControlPlane } from "@/contexts/ControlPlaneContext";
import { useQuery } from "@tanstack/react-query";
import { createQueryKeys } from "../common/queryKeysFactory";

const uiSettingsKeys = createQueryKeys("uiSettings");

export type AriaInternalUserAccess = "none" | "own_usage" | "own_and_team_usage";
type UISettings = {
  enable_change_requests?: boolean;
  enable_roles?: boolean;
  supports_similarity_threshold?: boolean;
  ui_theme_image_uploads_available?: boolean;
  values?: Record<string, unknown> & {
    agent_instructions_template?: string | null;
    aria_internal_user_access?: AriaInternalUserAccess;
    disable_aria?: boolean;
    disable_blog_posts?: boolean;
    enabled_ui_pages_internal_users?: string[] | null;
    usage_default_time_range?: string;
    moyai_url?: string | null;
  };
  field_schema?: {
    description?: string;
    properties?: Record<string, { description?: string }>;
  };
  source?: Record<string, "config" | "db" | "env" | "default" | "unset">;
};

/**
 * UI settings, cached for an hour by default because they rarely change.
 *
 * Both options are per observer in react-query, so a caller reading a value that tracks
 * proxy process state, rather than a persisted setting, can refresh it on its own cadence
 * without changing how long every other caller caches. `staleTime` alone only marks the
 * cached copy stale; a screen that stays mounted and focused never refetches on its own,
 * so a caller that needs to notice a change also has to poll.
 */
export const useUISettings = (options?: {
  staleTime?: number;
  refetchInterval?: number;
  enabled?: boolean;
  retryOnMount?: boolean;
  selectedDataplane?: boolean;
}) => {
  const controlPlane = useControlPlane();
  const proxyBaseUrl = getProxyBaseUrl();
  const selection = options?.selectedDataplane && controlPlane?.selected;
  const queryOptions = {
    queryKey: [...uiSettingsKeys.list({}), proxyBaseUrl, ...(selection ? [selection] : [])],
    queryFn: async () => await getUiSettings(proxyBaseUrl),
    staleTime: options?.staleTime ?? 60 * 60 * 1000, // 1 hour - data rarely changes
    gcTime: 60 * 60 * 1000, // 1 hour - keep in cache for 1 hour
    refetchInterval: options?.refetchInterval,
    enabled: (!controlPlane || Boolean(selection)) && options?.enabled !== false,
    retryOnMount: options?.retryOnMount,
  };
  return useQuery<UISettings>(queryOptions);
};
