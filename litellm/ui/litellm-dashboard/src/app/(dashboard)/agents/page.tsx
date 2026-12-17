"use client";

import AgentsPanel from "./_components/AgentsPanel";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { useTeams } from "@/app/(dashboard)/hooks/teams/useTeams";
import { useUISettings } from "@/app/(dashboard)/hooks/uiSettings/useUISettings";
import { getProxyBaseUrl } from "@/components/networking";
import { useControlPlane } from "@/contexts/ControlPlaneContext";

export default function Agents() {
  const { accessToken, userRole, userId, isViewOnly } = useAuthorized();
  const controlPlane = useControlPlane();
  const scope = JSON.stringify([getProxyBaseUrl(), controlPlane?.selected, userId, userRole]);
  const { data: teams, isError, refetch } = useTeams({ scope });
  const settings = useUISettings({ selectedDataplane: true, staleTime: 0 });
  const enabled = settings.isSuccess && settings.isFetchedAfterMount && settings.data.enable_change_requests === true;
  const canParticipate = enabled && !isViewOnly && accessToken;
  return (
    <AgentsPanel
      key={scope}
      accessToken={accessToken}
      userRole={userRole}
      teams={teams ?? null}
      changes={
        canParticipate && userId ? { scope, userId, teamsFailed: isError, retryTeams: () => void refetch() } : undefined
      }
    />
  );
}
