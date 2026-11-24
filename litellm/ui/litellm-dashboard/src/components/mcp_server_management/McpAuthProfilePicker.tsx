import React from "react";
import { useTranslation } from "react-i18next";
import { Label } from "@/components/ui/label";
import { ItemSelect } from "@/components/shared/ItemSelect";
import type { MCPServer } from "@/components/mcp_tools/types";
import {
  DEFAULT_PROFILE_ID,
  grantChoiceFor,
  grantableProfileIds,
  profileServers,
  withServerProfile,
  type AuthProfileGrants,
  type GrantChoice,
} from "./mcpAuthProfileGrants";

interface McpAuthProfilePickerProps {
  readonly value: AuthProfileGrants | undefined;
  readonly onChange: (grants: AuthProfileGrants) => void;
  readonly reachedServers: readonly MCPServer[] | undefined;
  /** A key that belongs to a team: leaving a server unset follows the team, and "default" is its own choice. */
  readonly followsTeam?: boolean;
}

const NO_GRANT_VALUE = "*none";

const problemIdOf = (selectId: string): string => `${selectId}-problem`;

const selectedValue = (choice: GrantChoice, followsTeam: boolean): string => {
  switch (choice.kind) {
    case "inherit":
      return NO_GRANT_VALUE;
    case "default":
      return followsTeam ? DEFAULT_PROFILE_ID : NO_GRANT_VALUE;
    case "profile":
    case "unavailable":
    case "awaiting_review":
      return choice.id;
  }
};

const McpAuthProfilePicker: React.FC<McpAuthProfilePickerProps> = ({
  value,
  onChange,
  reachedServers,
  followsTeam = false,
}) => {
  const { t } = useTranslation();
  const idPrefix = React.useId();
  const grants = value ?? {};
  const servers = profileServers(reachedServers ?? [], grants);
  if (servers.length === 0) return null;
  const defaultLabel = t("mcpServerManagement.authProfilePicker.defaultProfile");
  const noGrantLabel = followsTeam ? t("mcpServerManagement.authProfilePicker.teamOrDefaultProfile") : defaultLabel;

  return (
    <div role="group" aria-labelledby={`${idPrefix}-title`} className="mb-6 space-y-3">
      <div>
        <p id={`${idPrefix}-title`} className="text-sm font-medium text-foreground">
          {t("mcpServerManagement.authProfilePicker.title")}
        </p>
        <p className="text-xs text-muted-foreground">{t("mcpServerManagement.authProfilePicker.description")}</p>
      </div>
      {servers.map((server) => {
        const choice = grantChoiceFor(grants, server);
        const items = [
          { value: NO_GRANT_VALUE, label: noGrantLabel },
          ...(followsTeam ? [{ value: DEFAULT_PROFILE_ID, label: defaultLabel }] : []),
          ...grantableProfileIds(server).map((id) => ({ value: id, label: id })),
          ...(choice.kind === "unavailable"
            ? [
                {
                  value: choice.id,
                  label: t("mcpServerManagement.authProfilePicker.unavailable", { id: choice.id }),
                },
              ]
            : []),
        ];
        const selectId = `${idPrefix}-${server.server_id}`;
        const problemId = problemIdOf(selectId);
        const unresolved = choice.kind === "unavailable";
        return (
          <div key={server.server_id} className="space-y-1">
            <div className="flex items-center justify-between gap-4">
              <Label htmlFor={selectId}>{server.alias || server.server_name || server.server_id}</Label>
              <ItemSelect
                id={selectId}
                value={selectedValue(choice, followsTeam)}
                items={items}
                className="w-56"
                invalid={unresolved}
                describedBy={unresolved ? problemId : undefined}
                onChange={(next) => onChange(withServerProfile(grants, server, next === NO_GRANT_VALUE ? null : next))}
              />
            </div>
            {unresolved && (
              <p id={problemId} className="text-sm text-destructive">
                {t("mcpServerManagement.authProfilePicker.unresolved")}
              </p>
            )}
          </div>
        );
      })}
    </div>
  );
};

export default McpAuthProfilePicker;
