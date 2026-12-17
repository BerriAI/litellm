"use client";

import React from "react";
import { GitBranch, RefreshCw } from "lucide-react";
import { useTranslation } from "react-i18next";

import type { SkillHubSyncResult, SkillHubSyncStatus } from "@/components/claude_code_plugins/types";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/cva.config";
import {
  formatRelativeSyncTime,
  formatSyncChangeSummary,
  formatSyncInterval,
  safeHttpsRepoUrl,
  shortCommitSha,
} from "./skillHubSyncFormat";

interface SkillHubSyncBarProps {
  status?: SkillHubSyncStatus;
  canSync: boolean;
  isSyncing: boolean;
  lastManualResult?: SkillHubSyncResult | null;
  onSyncNow: () => void;
}

function RepoName({ repo, url }: { repo: string; url: string | null | undefined }) {
  const repoHref = safeHttpsRepoUrl(url);
  if (!repoHref) {
    return <span className="font-mono text-xs font-medium text-foreground">{repo}</span>;
  }
  return (
    <a
      href={repoHref}
      target="_blank"
      rel="noopener noreferrer"
      className="font-mono text-xs font-medium text-foreground underline-offset-4 hover:underline"
    >
      {repo}
    </a>
  );
}

function SyncTiming({
  isSyncing,
  refName,
  syncedAt,
  intervalMinutes,
}: {
  isSyncing: boolean;
  refName: string | null | undefined;
  syncedAt: string | null | undefined;
  intervalMinutes: number | null | undefined;
}) {
  const { t } = useTranslation();
  if (isSyncing) {
    return (
      <span className="inline-flex items-center gap-1.5 text-xs text-foreground" role="status">
        <RefreshCw className="size-3 animate-spin" />
        {t("skills.sync.pulling", { ref: refName ?? "main" })}
      </span>
    );
  }
  const relativeTime = formatRelativeSyncTime(syncedAt, t);
  const intervalLabel = formatSyncInterval(intervalMinutes, t);
  return (
    <span className="text-xs">
      {relativeTime}
      {intervalLabel ? ` (${intervalLabel})` : ""}
    </span>
  );
}

function resolveSyncDisplay(
  status: SkillHubSyncStatus,
  lastManualResult: SkillHubSyncResult | null | undefined,
  t: ReturnType<typeof useTranslation>["t"],
) {
  const sha = shortCommitSha(lastManualResult?.commit_sha ?? status.last_commit_sha);
  const syncedAt = lastManualResult?.synced_at ?? status.last_synced_at;
  const errorMessage = lastManualResult?.status === "error" ? lastManualResult.error : status.last_error;
  const changeSummary =
    lastManualResult?.status === "success"
      ? formatSyncChangeSummary(lastManualResult.added, lastManualResult.updated, t)
      : null;
  return { sha, syncedAt, errorMessage, changeSummary };
}

export const SkillHubSyncBar: React.FC<SkillHubSyncBarProps> = ({
  status,
  canSync,
  isSyncing,
  lastManualResult,
  onSyncNow,
}) => {
  const { t } = useTranslation();

  if (!status?.enabled || !status.repo) return null;

  const { sha, syncedAt, errorMessage, changeSummary } = resolveSyncDisplay(status, lastManualResult, t);

  return (
    <div
      data-testid="skill-hub-sync-bar"
      className="my-3 flex flex-wrap items-center justify-between gap-3 rounded-lg border border-border bg-muted/40 px-3.5 py-2.5 text-sm"
    >
      <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1 text-muted-foreground">
        <span className="inline-flex items-center gap-1.5 text-foreground">
          <GitBranch className="size-3.5 text-muted-foreground" />
          <span>{t("skills.sync.label")}</span>
          <RepoName repo={status.repo} url={status.url} />
        </span>

        {status.ref && (
          <span className="rounded bg-muted px-1.5 py-0.5 font-mono text-xs text-foreground">{status.ref}</span>
        )}

        {sha && <span className="font-mono text-xs text-muted-foreground">{sha}</span>}

        <span aria-hidden="true">·</span>

        <SyncTiming
          isSyncing={isSyncing}
          refName={status.ref}
          syncedAt={syncedAt}
          intervalMinutes={status.interval_minutes}
        />

        {!isSyncing && changeSummary && (
          <span
            role="status"
            className="rounded-full bg-emerald-500/10 px-2 py-0.5 text-xs font-medium text-emerald-700 dark:text-emerald-400"
          >
            {changeSummary}
          </span>
        )}

        {!isSyncing && errorMessage && (
          <span role="alert" className="text-xs text-destructive">
            {errorMessage}
          </span>
        )}
      </div>

      {canSync && (
        <Button variant="outline" size="sm" onClick={onSyncNow} disabled={isSyncing}>
          <RefreshCw className={cn("size-3.5", isSyncing && "animate-spin")} />
          {isSyncing ? t("skills.sync.syncing") : t("skills.sync.syncNow")}
        </Button>
      )}
    </div>
  );
};
