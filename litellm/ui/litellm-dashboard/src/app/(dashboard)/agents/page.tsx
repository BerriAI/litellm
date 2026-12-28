"use client";

import AgentsPanel from "./_components/AgentsPanel";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { useTeams } from "@/app/(dashboard)/hooks/teams/useTeams";
import { useUISettings } from "@/app/(dashboard)/hooks/uiSettings/useUISettings";

export default function Agents() {
  const { accessToken, userRole, userId, isViewOnly } = useAuthorized();
  const { data: teams } = useTeams();
  const { data: uiSettings } = useUISettings({ staleTime: 0 });
  return (
    <AgentsPanel
      accessToken={accessToken}
      userRole={userRole}
      isViewOnly={isViewOnly}
      teams={teams ?? null}
      // The proxy takes no proposal from a view-only user.
      proposerId={uiSettings?.enable_change_requests && !isViewOnly ? userId : null}
    />
  );
}
