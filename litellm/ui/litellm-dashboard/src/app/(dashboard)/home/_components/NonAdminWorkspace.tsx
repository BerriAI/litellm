"use client";

import { useMemo, useState } from "react";
import { ArrowRight, Check, Copy, Cpu, KeyRound, Play, Plus, Users } from "lucide-react";
import { useTranslation } from "react-i18next";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { useKeys } from "@/app/(dashboard)/hooks/keys/useKeys";
import { useUserModels } from "@/app/(dashboard)/hooks/models/useModels";
import { useTeams } from "@/app/(dashboard)/hooks/teams/useTeams";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { uiHref } from "@/utils/uiHref";
import {
  type AccessibleModelItem,
  deriveAccessibleModels,
  formatSpendBudget,
  MAX_WORKSPACE_KEYS,
  MAX_WORKSPACE_MODELS,
  MAX_WORKSPACE_TEAMS,
  summarizeWorkspaceKeys,
  summarizeWorkspaceTeams,
  type WorkspaceKeyItem,
  type WorkspaceTeamItem,
} from "./nonAdminWorkspace";

function WorkspaceModelsCard({
  models,
  isLoading,
  isError,
  isViewOnly,
  onRetry,
}: {
  models: readonly AccessibleModelItem[];
  isLoading: boolean;
  isError: boolean;
  isViewOnly: boolean;
  onRetry: () => void;
}) {
  const { t } = useTranslation();
  const [copiedModel, setCopiedModel] = useState<string | null>(null);
  const visibleModels = models.slice(0, MAX_WORKSPACE_MODELS);
  const extraModelsCount = Math.max(0, models.length - visibleModels.length);

  const handleCopyModel = async (modelName: string) => {
    try {
      await navigator.clipboard.writeText(modelName);
      setCopiedModel(modelName);
      window.setTimeout(() => {
        setCopiedModel((current) => (current === modelName ? null : current));
      }, 1500);
    } catch {
      // Clipboard API can be unavailable in non-secure contexts
    }
  };

  let body: React.ReactNode;
  if (isLoading) {
    body = (
      <div className="flex flex-col gap-2" data-testid="home-workspace-models-loading">
        <Skeleton className="h-9 rounded-md" />
        <Skeleton className="h-9 rounded-md" />
        <Skeleton className="h-9 rounded-md" />
      </div>
    );
  } else if (isError) {
    body = (
      <div className="flex items-center justify-between gap-2 rounded-lg border bg-muted/30 px-3 py-2.5 text-sm">
        <span className="text-destructive">{t("home.workspace.models.failed")}</span>
        <Button variant="outline" size="sm" onClick={onRetry}>
          {t("home.page.retry")}
        </Button>
      </div>
    );
  } else if (visibleModels.length > 0) {
    body = (
      <>
        <ul className="m-0 flex list-none flex-col divide-y divide-border rounded-lg border bg-background p-0">
          {visibleModels.map((model) => (
            <li key={model.name} className="flex items-center justify-between gap-2 px-3 py-2">
              <div className="flex min-w-0 items-center gap-2">
                <span className="truncate font-mono text-xs font-medium text-foreground">{model.name}</span>
                {model.teamNames[0] && (
                  <Badge variant="outline" className="hidden max-w-40 truncate sm:inline-flex">
                    {model.teamNames[0]}
                  </Badge>
                )}
              </div>
              <Button
                type="button"
                variant="ghost"
                size="sm"
                className="h-7 shrink-0 px-2 text-xs text-muted-foreground"
                aria-label={t("home.workspace.models.copyModelAria", { model: model.name })}
                onClick={() => void handleCopyModel(model.name)}
              >
                {copiedModel === model.name ? (
                  <>
                    <Check className="size-3.5 text-success" />
                    {t("home.workspace.models.copied")}
                  </>
                ) : (
                  <>
                    <Copy className="size-3.5" />
                    {t("home.workspace.models.copy")}
                  </>
                )}
              </Button>
            </li>
          ))}
        </ul>

        <div className="mt-auto flex flex-wrap items-center justify-between gap-2 pt-1">
          <span className="text-xs text-muted-foreground">
            {extraModelsCount > 0
              ? t("home.workspace.models.moreCount", { count: extraModelsCount })
              : t("home.workspace.models.readyHint")}
          </span>
          {!isViewOnly && (
            <Button variant="outline" size="sm" nativeButton={false} render={<a href={uiHref("llm-playground")} />}>
              <Play className="size-3.5" />
              {t("home.workspace.models.tryPlayground")}
            </Button>
          )}
        </div>
      </>
    );
  } else {
    body = (
      <div className="flex flex-1 flex-col items-start justify-center gap-2 rounded-lg border border-dashed bg-muted/20 p-4">
        <div className="text-sm font-medium text-foreground">{t("home.workspace.models.emptyTitle")}</div>
        <p className="m-0 text-xs text-muted-foreground">{t("home.workspace.models.emptyBody")}</p>
        <Button variant="outline" size="sm" nativeButton={false} render={<a href={uiHref("teams")} />}>
          {t("home.workspace.models.viewTeams")}
        </Button>
      </div>
    );
  }

  return (
    <Card className="flex flex-col gap-3 px-5 py-4" data-testid="home-workspace-models">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Cpu className="size-4 text-muted-foreground" />
          <h2 className="text-base font-semibold text-foreground">{t("home.workspace.models.title")}</h2>
          {!isLoading && (
            <Badge variant="secondary" className="tabular-nums">
              {models.length}
            </Badge>
          )}
        </div>
        <a
          href={uiHref("model-hub-table")}
          className="inline-flex items-center gap-1 text-xs font-medium text-muted-foreground transition-colors hover:text-foreground"
        >
          {t("home.workspace.models.browseHub")}
          <ArrowRight className="size-3.5" />
        </a>
      </div>
      {body}
    </Card>
  );
}

function WorkspaceKeysCard({
  keys,
  totalCount,
  isLoading,
  isError,
  isViewOnly,
  onRetry,
}: {
  keys: readonly WorkspaceKeyItem[];
  totalCount: number;
  isLoading: boolean;
  isError: boolean;
  isViewOnly: boolean;
  onRetry: () => void;
}) {
  const { t } = useTranslation();

  let body: React.ReactNode;
  if (isLoading) {
    body = (
      <div className="flex flex-col gap-2" data-testid="home-workspace-keys-loading">
        <Skeleton className="h-9 rounded-md" />
        <Skeleton className="h-9 rounded-md" />
        <Skeleton className="h-9 rounded-md" />
      </div>
    );
  } else if (isError) {
    body = (
      <div className="flex items-center justify-between gap-2 rounded-lg border bg-muted/30 px-3 py-2.5 text-sm">
        <span className="text-destructive">{t("home.workspace.keys.failed")}</span>
        <Button variant="outline" size="sm" onClick={onRetry}>
          {t("home.page.retry")}
        </Button>
      </div>
    );
  } else if (keys.length > 0) {
    body = (
      <>
        <ul className="m-0 flex list-none flex-col divide-y divide-border rounded-lg border bg-background p-0">
          {keys.map((keyItem) => (
            <li key={keyItem.id} className="flex items-center justify-between gap-3 px-3 py-2">
              <div className="flex min-w-0 flex-col">
                <div className="flex items-center gap-2">
                  <span className="truncate text-xs font-medium text-foreground">{keyItem.displayName}</span>
                  {keyItem.teamName && (
                    <Badge variant="outline" className="hidden max-w-36 truncate sm:inline-flex">
                      {keyItem.teamName}
                    </Badge>
                  )}
                </div>
                {keyItem.maskedKey && (
                  <span className="font-mono text-[11px] text-muted-foreground">{keyItem.maskedKey}</span>
                )}
              </div>
              <span className="shrink-0 font-mono text-xs text-muted-foreground tabular-nums">
                {formatSpendBudget(keyItem.spend, keyItem.maxBudget)}
              </span>
            </li>
          ))}
        </ul>

        <div className="mt-auto flex flex-wrap items-center justify-between gap-2 pt-1">
          <span className="text-xs text-muted-foreground">{t("home.workspace.keys.useHint")}</span>
          {!isViewOnly ? (
            <Button
              variant="outline"
              size="sm"
              nativeButton={false}
              render={<a href={uiHref("api-keys?create=true")} />}
            >
              <Plus className="size-3.5" />
              {t("home.workspace.keys.createKey")}
            </Button>
          ) : (
            <Button variant="outline" size="sm" nativeButton={false} render={<a href={uiHref("api-keys")} />}>
              {t("home.workspace.keys.viewAll")}
            </Button>
          )}
        </div>
      </>
    );
  } else {
    body = (
      <div className="flex flex-1 flex-col items-start justify-center gap-2 rounded-lg border border-dashed bg-muted/20 p-4">
        <div className="text-sm font-medium text-foreground">{t("home.workspace.keys.emptyTitle")}</div>
        <p className="m-0 text-xs text-muted-foreground">
          {isViewOnly ? t("home.workspace.keys.emptyBodyViewer") : t("home.workspace.keys.emptyBody")}
        </p>
        {!isViewOnly ? (
          <Button size="sm" nativeButton={false} render={<a href={uiHref("api-keys?create=true")} />}>
            <Plus className="size-3.5" />
            {t("home.workspace.keys.createKey")}
          </Button>
        ) : (
          <Button variant="outline" size="sm" nativeButton={false} render={<a href={uiHref("api-keys")} />}>
            {t("home.workspace.keys.viewAll")}
          </Button>
        )}
      </div>
    );
  }

  return (
    <Card className="flex flex-col gap-3 px-5 py-4" data-testid="home-workspace-keys">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <KeyRound className="size-4 text-muted-foreground" />
          <h2 className="text-base font-semibold text-foreground">{t("home.workspace.keys.title")}</h2>
          {!isLoading && (
            <Badge variant="secondary" className="tabular-nums">
              {totalCount}
            </Badge>
          )}
        </div>
        <a
          href={uiHref("api-keys")}
          className="inline-flex items-center gap-1 text-xs font-medium text-muted-foreground transition-colors hover:text-foreground"
        >
          {t("home.workspace.keys.viewAll")}
          <ArrowRight className="size-3.5" />
        </a>
      </div>
      {body}
    </Card>
  );
}

function WorkspaceTeamsCard({ teams }: { teams: readonly WorkspaceTeamItem[] }) {
  const { t } = useTranslation();
  const visibleTeams = teams.slice(0, MAX_WORKSPACE_TEAMS);

  return (
    <Card className="flex flex-col gap-3 px-5 py-4" data-testid="home-workspace-teams">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Users className="size-4 text-muted-foreground" />
          <h2 className="text-base font-semibold text-foreground">{t("home.workspace.teams.title")}</h2>
          <Badge variant="secondary" className="tabular-nums">
            {teams.length}
          </Badge>
        </div>
        <a
          href={uiHref("teams")}
          className="inline-flex items-center gap-1 text-xs font-medium text-muted-foreground transition-colors hover:text-foreground"
        >
          {t("home.workspace.teams.viewAll")}
          <ArrowRight className="size-3.5" />
        </a>
      </div>

      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
        {visibleTeams.map((team) => (
          <a
            key={team.teamId}
            href={uiHref("teams")}
            className="flex flex-col gap-1.5 rounded-lg border bg-background px-3.5 py-3 transition-colors hover:bg-muted/40"
          >
            <div className="flex items-center justify-between gap-2">
              <span className="truncate text-sm font-medium text-foreground">{team.teamName}</span>
              <Badge variant={team.isTeamAdmin ? "default" : "secondary"} className="shrink-0">
                {team.isTeamAdmin ? t("home.workspace.teams.roleAdmin") : t("home.workspace.teams.roleMember")}
              </Badge>
            </div>
            <div className="flex items-center justify-between gap-2 text-xs text-muted-foreground">
              <span>
                {team.hasAllProxyModels
                  ? t("home.workspace.teams.allProxyModels")
                  : t("home.workspace.teams.modelCount", { count: team.modelCount })}
              </span>
              <span className="font-mono tabular-nums">{formatSpendBudget(team.spend, team.maxBudget)}</span>
            </div>
          </a>
        ))}
      </div>
    </Card>
  );
}

export default function NonAdminWorkspace() {
  const { t } = useTranslation();
  const { userId, isViewOnly } = useAuthorized();

  const modelsQuery = useUserModels();
  const teamsQuery = useTeams();
  const keysQuery = useKeys(
    1,
    MAX_WORKSPACE_KEYS,
    { userID: userId ?? undefined },
    { enabled: Boolean(userId) },
  );

  const accessibleModels = useMemo(
    () => deriveAccessibleModels(modelsQuery.data, teamsQuery.data),
    [modelsQuery.data, teamsQuery.data],
  );
  const workspaceKeys = useMemo(
    () => summarizeWorkspaceKeys(keysQuery.data?.keys, teamsQuery.data),
    [keysQuery.data?.keys, teamsQuery.data],
  );
  const workspaceTeams = useMemo(
    () => summarizeWorkspaceTeams(teamsQuery.data, userId),
    [teamsQuery.data, userId],
  );

  const modelsLoading = modelsQuery.isLoading || teamsQuery.isLoading;
  const modelsError = modelsQuery.isError && accessibleModels.length === 0;
  const totalKeysCount = keysQuery.data?.total_count ?? workspaceKeys.length;

  return (
    <section
      aria-label={t("home.workspace.sectionAria")}
      data-testid="home-non-admin-workspace"
      className="flex flex-col gap-4"
    >
      <div className="grid gap-4 lg:grid-cols-2">
        <WorkspaceModelsCard
          models={accessibleModels}
          isLoading={modelsLoading}
          isError={modelsError}
          isViewOnly={isViewOnly}
          onRetry={() => void modelsQuery.refetch()}
        />
        <WorkspaceKeysCard
          keys={workspaceKeys}
          totalCount={totalKeysCount}
          isLoading={keysQuery.isLoading}
          isError={keysQuery.isError}
          isViewOnly={isViewOnly}
          onRetry={() => void keysQuery.refetch()}
        />
      </div>

      {!teamsQuery.isLoading && workspaceTeams.length > 0 && <WorkspaceTeamsCard teams={workspaceTeams} />}
    </section>
  );
}
