"use client";

import { parseAsStringLiteral, useQueryState } from "nuqs";
import { useState } from "react";
import { useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { ApiError } from "@/lib/http/client";
import { isWorkspacesUnconfigured } from "@/lib/http/workspacesService";
import { productNames } from "@/i18n/untranslated/productNames";
import { codeSamples } from "@/i18n/untranslated/codeSamples";
import { AllWorkspacesTable } from "./components/AllWorkspacesTable";
import { RepositoryAccessDialog } from "./components/RepositoryAccessDialog";
import { WorkspaceBar } from "./components/WorkspaceBar";
import { WorkspaceFrame } from "./components/WorkspaceFrame";
import { WorkspaceLauncher } from "./components/WorkspaceLauncher";
import { useAllWorkspaces, useMyWorkspace, useWorkspaceActions, useWorkspacesService } from "./hooks/useWorkspaces";
import { workspacePhase } from "./utils";

const TABS = ["mine", "all"] as const;
const START_ERRORS = {
  team_required: "workspaces.launcher.errors.teamRequired",
  team_not_allowed: "workspaces.launcher.errors.teamNotAllowed",
  user_removed: "workspaces.launcher.errors.userRemoved",
} as const;

function Notice({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="flex flex-1 items-center justify-center px-6 py-16">
      <section className="w-full max-w-lg">
        <h1 className="text-2xl font-semibold tracking-tight sm:text-3xl">{title}</h1>
        <div className="mt-4 flex flex-col gap-4 text-sm leading-6 text-muted-foreground">{children}</div>
      </section>
    </div>
  );
}

export default function WorkspacesView() {
  const { t } = useTranslation();
  const service = useWorkspacesService();
  const me = useMyWorkspace(service);
  const actions = useWorkspaceActions(service);
  const [tab, setTab] = useQueryState("tab", parseAsStringLiteral(TABS).withDefault("mine"));
  const [repositoriesOpen, setRepositoriesOpen] = useState(false);
  const isAdmin = me.data?.user.admin === true;
  const showAll = isAdmin && tab === "all";
  const all = useAllWorkspaces(service, showAll);

  if (me.isPending)
    return (
      <p role="status" className="p-8 text-sm text-muted-foreground">
        {t("workspaces.loading")}
      </p>
    );

  if (me.isError) {
    if (isWorkspacesUnconfigured(me.error))
      return (
        <Notice title={productNames.liteLLMWorkspaces}>
          <p>{t("workspaces.unconfigured.body")}</p>
          <p>
            {t("workspaces.unconfigured.setup")} <code>{codeSamples.workspacesUrlEnv}</code>{" "}
            <code>{codeSamples.workspacesSigningKeyEnv}</code>
          </p>
          <p className="text-xs">{t("workspaces.disclaimer")}</p>
        </Notice>
      );
    return (
      <Notice title={t("workspaces.unreachable.title")}>
        <p role="alert">{t("workspaces.unreachable.body")}</p>
        <Button variant="outline" className="self-start" onClick={() => me.refetch()}>
          {t("workspaces.retry")}
        </Button>
      </Notice>
    );
  }

  const { workspace, teams, usage, git } = me.data;
  const phase = workspacePhase(me.data);
  const startReason = actions.start.error instanceof ApiError ? actions.start.error.message : null;
  const startError = actions.start.isError
    ? t(START_ERRORS[startReason as keyof typeof START_ERRORS] ?? "workspaces.launcher.errors.other")
    : null;
  const openRepositories = () => setRepositoriesOpen(true);

  return (
    <div className="flex h-full min-h-0 flex-col">
      {isAdmin && (
        <Tabs value={tab} onValueChange={(next) => void setTab(next === "all" ? "all" : "mine")} className="px-4 pt-3">
          <TabsList>
            <TabsTrigger value="mine">{t("workspaces.tabs.mine")}</TabsTrigger>
            <TabsTrigger value="all">{t("workspaces.tabs.all")}</TabsTrigger>
          </TabsList>
        </Tabs>
      )}
      {showAll ? (
        <div className="min-h-0 flex-1 overflow-y-auto p-4">
          {all.isError ? (
            <p role="alert" className="text-sm text-destructive">
              {t("workspaces.unreachable.body")}
            </p>
          ) : (
            <AllWorkspacesTable
              workspaces={all.data ?? []}
              busy={actions.act.isPending}
              onAction={(id, action) => actions.act.mutate({ id, action })}
            />
          )}
        </div>
      ) : (
        <>
          {phase === "running" && workspace && (
            <>
              <WorkspaceBar
                workspace={workspace}
                usage={usage}
                stopping={actions.stop.isPending}
                onStop={() => actions.stop.mutate()}
                onRepositoryAccess={openRepositories}
              />
              <WorkspaceFrame key={workspace.started_at ?? workspace.id} service={service} />
            </>
          )}
          {phase === "starting" && (
            <Notice title={t("workspaces.starting.title")}>
              <p role="status">{t("workspaces.starting.body")}</p>
            </Notice>
          )}
          {phase === "removed" && (
            <Notice title={t("workspaces.removed.title")}>
              <p>{t("workspaces.removed.body")}</p>
            </Notice>
          )}
          {(phase === "none" || phase === "stopped") && (
            <WorkspaceLauncher
              teams={teams}
              workspace={workspace}
              starting={actions.start.isPending}
              error={startError}
              onStart={(teamId) => actions.start.mutate(teamId)}
              onRepositoryAccess={openRepositories}
            />
          )}
        </>
      )}
      <RepositoryAccessDialog
        open={repositoriesOpen}
        onOpenChange={setRepositoriesOpen}
        credentials={git.credentials}
        githubEnabled={git.github}
        service={service}
        saving={actions.saveGitToken.isPending}
        onSave={(input) => actions.saveGitToken.mutateAsync(input)}
        onRemove={(host) => actions.removeGitCredential.mutate(host)}
        onConnected={() => void me.refetch()}
      />
    </div>
  );
}
