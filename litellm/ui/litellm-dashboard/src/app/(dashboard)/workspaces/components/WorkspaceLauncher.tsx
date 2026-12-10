"use client";

import { useState } from "react";
import { useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import type { Workspace, WorkspaceTeam } from "@/lib/http/workspacesService";
import { productNames } from "@/i18n/untranslated/productNames";
import { needsTeamChoice } from "../utils";

interface WorkspaceLauncherProps {
  teams: readonly WorkspaceTeam[];
  workspace: Workspace | undefined;
  starting: boolean;
  error: string | null;
  onStart: (teamId?: string) => void;
  onRepositoryAccess: () => void;
}

export function WorkspaceLauncher({
  teams,
  workspace,
  starting,
  error,
  onStart,
  onRepositoryAccess,
}: WorkspaceLauncherProps) {
  const { t } = useTranslation();
  const mustChoose = needsTeamChoice(teams);
  const previous = teams.find((team) => team.id === workspace?.team_id)?.id;
  const [teamId, setTeamId] = useState<string | undefined>(previous);
  const items = teams.map((team) => ({ value: team.id, label: team.alias }));
  return (
    <div className="flex flex-1 items-center justify-center px-6 py-16">
      <section className="w-full max-w-lg" aria-labelledby="workspaces-launcher-title">
        <h1 id="workspaces-launcher-title" className="text-2xl font-semibold tracking-tight sm:text-3xl">
          {productNames.liteLLMWorkspaces}
        </h1>
        <p className="mt-4 text-sm leading-6 text-muted-foreground">{t("workspaces.launcher.body")}</p>
        {workspace?.state === "stopped" && (
          <p className="mt-3 text-sm leading-6 text-muted-foreground">{t("workspaces.launcher.stopped")}</p>
        )}
        {mustChoose && (
          <div className="mt-6 flex flex-col gap-2">
            <span id="workspaces-team-label" className="text-sm font-medium">
              {t("workspaces.launcher.team")}
            </span>
            <Select items={items} value={teamId ?? null} onValueChange={(next) => setTeamId(next ?? undefined)}>
              <SelectTrigger aria-labelledby="workspaces-team-label" className="w-72">
                <SelectValue placeholder={t("workspaces.launcher.teamPlaceholder")} />
              </SelectTrigger>
              <SelectContent>
                {items.map((item) => (
                  <SelectItem key={item.value} value={item.value}>
                    {item.label}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
            <p className="text-sm text-muted-foreground">{t("workspaces.launcher.teamHelp")}</p>
          </div>
        )}
        {error && (
          <p role="alert" className="mt-4 text-sm text-destructive">
            {error}
          </p>
        )}
        <div className="mt-6 flex flex-wrap items-center gap-3">
          <Button
            disabled={starting || (mustChoose && !teamId)}
            onClick={() => onStart(mustChoose ? teamId : undefined)}
          >
            {t(workspace ? "workspaces.launcher.resume" : "workspaces.launcher.start")}
          </Button>
          <Button variant="outline" onClick={onRepositoryAccess}>
            {t("workspaces.panel.repositoryAccess")}
          </Button>
        </div>
        <p className="mt-8 text-xs leading-5 text-muted-foreground">{t("workspaces.disclaimer")}</p>
      </section>
    </div>
  );
}
