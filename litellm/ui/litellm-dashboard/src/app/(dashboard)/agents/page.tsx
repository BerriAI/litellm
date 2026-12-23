"use client";

import AgentChanges from "./_components/AgentChanges";
import AgentsPanel from "./_components/AgentsPanel";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { useTeams } from "@/app/(dashboard)/hooks/teams/useTeams";
import { useUISettings } from "@/app/(dashboard)/hooks/uiSettings/useUISettings";
import { isProxyAdminRole } from "@/utils/roles";

export default function Agents() {
  const { accessToken, userRole, userId, isViewOnly } = useAuthorized();
  const { data: teams } = useTeams();
  const { data: uiSettings } = useUISettings();
  return (
    <AgentsPanel
      accessToken={accessToken}
      userRole={userRole}
      teams={teams ?? null}
      actions={
        // The proxy takes no proposal from a view-only user, so they are offered nothing.
        uiSettings?.enable_change_requests && userId && !isViewOnly
          ? (agents, onDeployed) => (
              <AgentChanges
                admin={isProxyAdminRole(userRole ?? "")}
                userId={userId}
                agents={agents}
                teams={teams ?? []}
                onDeployed={onDeployed}
              />
            )
          : undefined
      }
    />
  );
}
