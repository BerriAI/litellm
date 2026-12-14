"use client";

import { useEffect } from "react";

import { useUISettings } from "@/app/(dashboard)/hooks/uiSettings/useUISettings";
import { getProxyBaseUrl, getUiPageUrl } from "@/components/networking";
import { getCookie } from "@/utils/cookieUtils";
import { checkTokenValidity } from "@/utils/jwtUtils";
import { getLoginUrl } from "@/utils/returnUrlUtils";

export function usePublicHubSettings() {
  const { data, isPending, fetchStatus, isLoadingError, refetch } = useUISettings();
  const redirect = data?.values?.require_auth_for_public_ai_hub === true && !checkTokenValidity(getCookie("token"));
  useEffect(() => {
    if (redirect) {
      window.location.replace(getUiPageUrl(getLoginUrl(getProxyBaseUrl())));
    }
  }, [redirect]);
  const neverRead = isPending && fetchStatus === "idle";
  const showAgentsAndMcp =
    redirect || (!data && !neverRead) ? undefined : data?.values?.show_agents_and_mcp_on_public_ai_hub === true;
  return { showAgentsAndMcp, isLoadingError, refetch };
}
