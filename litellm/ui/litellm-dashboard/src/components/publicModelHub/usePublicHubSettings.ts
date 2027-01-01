"use client";

import { useEffect } from "react";

import { useUISettings } from "@/app/(dashboard)/hooks/uiSettings/useUISettings";
import { getProxyBaseUrl, getUiPageUrl } from "@/components/networking";
import { useWorkerRouteLoading } from "@/contexts/AuthContext";
import { getCookie } from "@/utils/cookieUtils";
import { checkTokenValidity } from "@/utils/jwtUtils";
import { getLoginUrl } from "@/utils/returnUrlUtils";
import { isWorkerRouteInvalidated } from "@/utils/workerSessions";

export function usePublicHubSettings() {
  const isWorkerLoading = useWorkerRouteLoading();
  const { data, isEnabled, isLoadingError, refetch } = useUISettings({ enabled: !isWorkerLoading });
  const values = isEnabled ? data?.values : undefined;
  const redirect =
    !isWorkerLoading && values?.require_auth_for_public_ai_hub === true && !checkTokenValidity(getCookie("token"));
  useEffect(() => {
    if (redirect && !isWorkerRouteInvalidated()) {
      window.location.replace(getUiPageUrl(getLoginUrl(getProxyBaseUrl())));
    }
  }, [redirect]);
  const showAgentsAndMcp =
    isWorkerLoading || redirect || (isEnabled && !data)
      ? undefined
      : values?.show_agents_and_mcp_on_public_ai_hub === true;
  return { showAgentsAndMcp, isLoadingError, refetch };
}
