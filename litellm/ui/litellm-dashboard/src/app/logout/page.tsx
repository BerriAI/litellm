"use client";

import { useEffect } from "react";
import { useProxySettingsQuery } from "@/app/(dashboard)/hooks/proxySettings/useProxySettings";
import { revokeSessionAndClearClientState } from "@/app/(dashboard)/hooks/useLogout";
import LoadingScreen from "@/components/common_components/LoadingScreen";
import { getProxyBaseUrl, getUiPageUrl } from "@/components/networking";
import { useAuth } from "@/contexts/AuthContext";
import { getLoginUrl } from "@/utils/returnUrlUtils";

export default function LogoutPage() {
  const { authLoading, token, accessToken } = useAuth();
  const { data: proxySettings, isLoading: settingsLoading } = useProxySettingsQuery(accessToken);
  const sessionLoading = authLoading || (token !== null && accessToken === null);
  const ready = !sessionLoading && !settingsLoading;
  const logoutUrl = proxySettings?.PROXY_LOGOUT_URL;

  useEffect(() => {
    if (!ready) return;
    void revokeSessionAndClearClientState(accessToken).finally(() => {
      window.location.replace(getUiPageUrl(logoutUrl || getLoginUrl(getProxyBaseUrl())));
    });
  }, [ready, accessToken, logoutUrl]);

  return <LoadingScreen />;
}
