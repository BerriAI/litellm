"use client";

import { MCPServers } from "./_components";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { useAuth } from "@/contexts/AuthContext";
import { decodeToken } from "@/utils/jwtUtils";
import { isMcpManagementRole } from "@/utils/roles";
import { ScopedMcpWorkspace } from "./_components/ScopedMcpWorkspace";

function LegacyMcpServers() {
  const { accessToken, userRole, userId, isViewOnly } = useAuthorized();
  return <MCPServers accessToken={accessToken} userRole={userRole} userID={userId} isViewOnly={isViewOnly} />;
}

export default function McpServers() {
  const { token } = useAuth();
  return isMcpManagementRole(decodeToken(token)?.user_role) ? <ScopedMcpWorkspace /> : <LegacyMcpServers />;
}
