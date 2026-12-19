"use client";

import React from "react";
import { useQuery } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import { CheckCircle2, FileText, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { apiClient } from "@/components/networking";
import { detectGitProvider, GitProviderIcon, gitProviderLabel } from "@/components/claude_code_plugins/GitProviderIcon";
import type { SkillHubSkill } from "@/components/claude_code_plugins/types";

interface LoadedSkillPreviewProps {
  skill: SkillHubSkill | null;
  accessToken: string | null;
  onOpen: () => void;
  onDismiss: () => void;
}

const formatImportSource = (skill: SkillHubSkill): string | null => {
  const source = skill.import_source;
  if (!source?.url) return null;
  const ref = source.ref && source.ref !== "HEAD" ? ` (${source.ref})` : "";
  const path = source.path ? ` · ${source.path}` : "";
  return `${source.url}${ref}${path}`;
};

function LoadedSkillContentBox({
  description,
  content,
  isLoading,
}: {
  description?: string | null;
  content?: string;
  isLoading: boolean;
}) {
  const { t } = useTranslation();
  const hasContent = Boolean(content || isLoading);
  if (!description && !hasContent) return null;
  return (
    <div className="space-y-2 rounded-md border border-emerald-200/80 bg-background/90 p-3 text-foreground dark:border-emerald-900/80">
      {description && <p className="text-xs leading-relaxed text-muted-foreground">{description}</p>}
      {hasContent && (
        <div className="space-y-1.5">
          <div className="flex items-center gap-1.5 text-xs font-medium text-muted-foreground">
            <FileText className="size-3.5 shrink-0" />
            <span>{t("skills.panel.loadedPreviewLabel")}</span>
          </div>
          {isLoading ? (
            <p className="text-xs text-muted-foreground">{t("skills.panel.loadingPreview")}</p>
          ) : (
            <pre className="max-h-48 overflow-auto whitespace-pre-wrap rounded border bg-muted/40 p-2.5 font-mono text-xs leading-relaxed text-foreground">
              {content}
            </pre>
          )}
        </div>
      )}
    </div>
  );
}

export function LoadedSkillPreview({ skill, accessToken, onOpen, onDismiss }: LoadedSkillPreviewProps) {
  const { t } = useTranslation();
  const contentPath = skill?.content_url ? `/skill-hub/skills/${encodeURIComponent(skill.name)}/content` : null;
  const contentQueryOptions = {
    queryKey: ["skill-hub-preview-content", skill?.id, contentPath, accessToken],
    queryFn: async () => {
      const blob = await apiClient.getBlob(contentPath!, { accessToken: accessToken!, redirect: "error" });
      return blob.text();
    },
    enabled: Boolean(skill && contentPath && accessToken),
    retry: false,
  };
  const content = useQuery(contentQueryOptions);

  if (!skill) return null;
  const provider = detectGitProvider(skill.import_source?.url, skill.import_source?.git_host);
  const sourceSummary = formatImportSource(skill);
  const providerName = provider ? gitProviderLabel(provider) : "GitHub";

  return (
    <div
      role="status"
      className="space-y-3 rounded-lg border border-emerald-200 bg-emerald-50/80 p-4 text-sm text-emerald-950 dark:border-emerald-900 dark:bg-emerald-950/35 dark:text-emerald-100"
    >
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="flex items-start gap-3">
          {provider && (
            <div className="flex size-9 shrink-0 items-center justify-center rounded-md border border-emerald-200/80 bg-background shadow-xs dark:border-emerald-800">
              <GitProviderIcon provider={provider} className="size-5" />
            </div>
          )}
          <div className="space-y-1">
            <div className="flex flex-wrap items-center gap-2">
              <CheckCircle2 className="size-4 shrink-0 text-emerald-600 dark:text-emerald-400" />
              <span className="font-medium">{t("skills.panel.loadedTitle", { name: skill.name })}</span>
              {skill.version && (
                <span className="rounded bg-emerald-100 px-1.5 py-0.5 text-xs font-medium text-emerald-800 dark:bg-emerald-900/60 dark:text-emerald-200">
                  v{skill.version}
                </span>
              )}
              {provider && (
                <span className="inline-flex items-center gap-1 rounded bg-background/90 px-1.5 py-0.5 text-xs font-medium text-foreground ring-1 ring-emerald-200 dark:ring-emerald-800">
                  <GitProviderIcon provider={provider} className="size-3" />
                  {providerName}
                </span>
              )}
            </div>
            <p className="text-xs text-emerald-900/80 dark:text-emerald-200/80">
              {t("skills.panel.loadedSubtitle", { provider: providerName })}
            </p>
            {sourceSummary && (
              <p className="break-all font-mono text-xs text-emerald-900/75 dark:text-emerald-200/75">
                {sourceSummary}
              </p>
            )}
          </div>
        </div>
        <div className="flex items-center gap-2">
          <Button type="button" size="sm" variant="outline" onClick={onOpen}>
            {t("skills.panel.viewAndInstall")}
          </Button>
          <Button
            type="button"
            size="icon-sm"
            variant="ghost"
            aria-label={t("skills.panel.dismiss")}
            onClick={onDismiss}
          >
            <X className="size-4" />
          </Button>
        </div>
      </div>

      <LoadedSkillContentBox description={skill.description} content={content.data} isLoading={content.isLoading} />
    </div>
  );
}
