import React from "react";
import { useTranslation } from "react-i18next";
import { isProxyAdminRole } from "@/utils/roles";
import type { MCPServer } from "@/components/mcp_tools/types";
import McpAuthProfilePicker from "./McpAuthProfilePicker";
import { authProfileGrantsUnreadable, parseAuthProfileGrants, type AuthProfileGrants } from "./mcpAuthProfileGrants";

interface AuthProfileGrantPickerProps {
  readonly userRole: string | null | undefined;
  /** The form field as stored: a map, nothing, or the API's marker for grants it could not read. */
  readonly value: unknown;
  readonly onChange: (grants: AuthProfileGrants) => void;
  readonly reachedServers: readonly MCPServer[] | undefined;
  readonly followsTeam?: boolean;
}

/** Only proxy admins choose profiles; everyone else sees nothing of this section. */
export const AuthProfileGrantPicker: React.FC<AuthProfileGrantPickerProps> = ({ userRole, value, ...picker }) => {
  const { t } = useTranslation();
  if (userRole == null || !isProxyAdminRole(userRole)) return null;
  if (authProfileGrantsUnreadable(value)) {
    return (
      <p className="mb-6 text-xs text-muted-foreground">{t("mcpServerManagement.authProfilePicker.unreadable")}</p>
    );
  }
  return <McpAuthProfilePicker value={parseAuthProfileGrants(value)} {...picker} />;
};
