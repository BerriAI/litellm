import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { createQueryKeys } from "../common/queryKeysFactory";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { backgroundFetchClient, fetchClient } from "@/lib/http/api";
import { TELEMETRY_WINDOW_MS } from "@/lib/telemetry/uiEvents";
import type { components } from "@/lib/http/schema";
import { proxyAdminTierRoles } from "@/utils/roles";

export type TelemetrySettings = components["schemas"]["TelemetrySettingsResponse"];
export type TelemetryGroup = components["schemas"]["TelemetryGroup"];
export type TelemetryDestination = components["schemas"]["TelemetryDestination"];
export type OssTelemetryConsent = components["schemas"]["OssTelemetryConsentResponse"];
export type TelemetrySettingsUpdate = {
  groups: readonly TelemetryGroup[];
  destination: TelemetryDestination | null;
};

export const telemetrySettingsKeys = createQueryKeys("telemetrySettings");
export const ossTelemetryConsentKeys = createQueryKeys("ossTelemetryConsent");

const fetchTelemetrySettings = async (): Promise<TelemetrySettings> =>
  (await backgroundFetchClient.GET("/telemetry/settings")).data as TelemetrySettings;

const fetchOssTelemetryConsent = async (): Promise<OssTelemetryConsent> =>
  (await backgroundFetchClient.GET("/telemetry/oss")).data as OssTelemetryConsent;

export const useTelemetrySettings = () => {
  const { accessToken, userRole } = useAuthorized();
  const options = {
    queryKey: telemetrySettingsKeys.detail("current"),
    queryFn: fetchTelemetrySettings,
    enabled: Boolean(accessToken) && proxyAdminTierRoles.includes(userRole || ""),
    staleTime: TELEMETRY_WINDOW_MS,
  };
  return useQuery<TelemetrySettings>(options);
};

export const useUpdateTelemetrySettings = () => {
  const queryClient = useQueryClient();
  return useMutation<TelemetrySettings, Error, TelemetrySettingsUpdate>({
    mutationFn: async ({ groups, destination }) =>
      (await fetchClient.PUT("/telemetry/settings", { body: { groups: [...groups], destination } }))
        .data as TelemetrySettings,
    onSuccess: (settings) => queryClient.setQueryData(telemetrySettingsKeys.detail("current"), settings),
  });
};

export const useOssTelemetryConsent = () => {
  const { accessToken, userRole } = useAuthorized();
  const options = {
    queryKey: ossTelemetryConsentKeys.detail("current"),
    queryFn: fetchOssTelemetryConsent,
    enabled: Boolean(accessToken) && proxyAdminTierRoles.includes(userRole || ""),
    staleTime: TELEMETRY_WINDOW_MS,
  };
  return useQuery<OssTelemetryConsent>(options);
};

export const useUpdateOssTelemetryConsent = () => {
  const queryClient = useQueryClient();
  return useMutation<OssTelemetryConsent, Error, boolean>({
    mutationFn: async (enabled) =>
      (await fetchClient.PUT("/telemetry/oss", { body: { enabled } })).data as OssTelemetryConsent,
    onSuccess: (consent) => queryClient.setQueryData(ossTelemetryConsentKeys.detail("current"), consent),
  });
};
