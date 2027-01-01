import { displayDate } from "@/i18n/displayDate";
import React, { useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { ArrowLeft, Check, Copy, Download, Link2, RefreshCw } from "lucide-react";
import { Controller } from "react-hook-form";
import { Trans, useTranslation } from "react-i18next";
import { useClaudeCodeMarketplaceRequiresKey } from "@/app/(dashboard)/hooks/claudeCodeMarketplace/useClaudeCodeMarketplaceRequiresKey";
import { cn } from "@/lib/cva.config";
import { downloadBlob } from "@/components/EntityUsageExport/utils";
import { apiClient, getProxyBaseUrl, refreshSkillHubSkill } from "@/components/networking";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Tabs, TabsList, TabsTrigger, TabsContent } from "@/components/ui/tabs";
import { useZodForm } from "@/lib/forms/useZodForm";
import { toast } from "@/lib/toast";
import { initialSkillRefreshValues, toSkillRefreshPayload } from "./skill-refresh/mapper";
import { skillRefreshSchema } from "./skill-refresh/schema";
import { SkillDownloads, skillDownloadsQueryKey } from "./SkillDownloads";
import {
  buildMarketplaceSettingsSnippet,
  formatInstallCommand,
  getManagedSkillArchivePath,
  getSourceDisplayText,
  getSourceLink,
  MARKETPLACE_KEY_PLACEHOLDER,
} from "./helpers";
import { isPendingSkill, type Plugin, type SkillHubSkill, type SkillMutationResponse } from "./types";
import SkillVersionHistory from "./SkillVersionHistory";
import SkillInstallDialog from "./SkillInstallDialog";
import { userIdentityLabel, type UserIdentityLookup } from "@/app/(dashboard)/hooks/users/useUsers";

type SkillDetailData = Pick<
  SkillHubSkill,
  | "id"
  | "name"
  | "source"
  | "import_source"
  | "version"
  | "description"
  | "domain"
  | "namespace"
  | "keywords"
  | "updated_at"
> &
  Pick<Plugin, "enabled"> &
  Partial<Pick<Plugin, "created_at" | "created_by" | "approved_by" | "category" | "author" | "homepage">> & {
    portable?: boolean;
    downloadAvailable?: boolean;
  };

export const legacySkillDetail = (skill: Plugin): SkillDetailData => skill;

export const skillHubDetail = (skill: SkillHubSkill): SkillDetailData => ({
  ...skill,
  enabled: skill.visibility === "public",
  portable: Boolean(skill.content_url),
  downloadAvailable: Boolean(skill.download_url),
});

const SkillSource: React.FC<
  Pick<SkillDetailProps, "skill" | "accessToken" | "isAdmin"> & { archivePath: string | null }
> = ({ skill, accessToken, isAdmin, archivePath }) => {
  const { t } = useTranslation();
  const queryClient = useQueryClient();
  const [downloading, setDownloading] = useState(false);
  const [downloadError, setDownloadError] = useState<string | null>(null);
  const { source } = skill;
  const downloadArchive = async () => {
    if (!archivePath || downloading) return;
    setDownloading(true);
    setDownloadError(null);
    try {
      const blob = await apiClient.getBlob(archivePath, { accessToken, redirect: "error" });
      downloadBlob(blob, `${skill.name}.zip`);
      if (isAdmin) {
        await queryClient.invalidateQueries({
          queryKey: skillDownloadsQueryKey(skill, accessToken),
          exact: true,
          refetchType: "all",
        });
        await queryClient.invalidateQueries({ queryKey: ["skill-hub", accessToken] });
      }
    } catch (error) {
      setDownloadError(
        error instanceof Error ? error.message : t("claudeCodePlugins.skillDetail.overview.downloadFailed"),
      );
    } finally {
      setDownloading(false);
    }
  };
  const href = getSourceLink(source);
  if (!archivePath && !href && !source.url) return null;
  return (
    <div className="mb-6">
      <div className="mb-1 text-xs text-muted-foreground">{t("claudeCodePlugins.skillDetail.overview.source")}</div>
      {archivePath && (
        <Button variant="link" className="h-auto p-0 text-[13px]" onClick={downloadArchive} disabled={downloading}>
          <Download className="size-3 shrink-0" />
          {t(
            downloading
              ? "claudeCodePlugins.skillDetail.overview.downloading"
              : "claudeCodePlugins.skillDetail.overview.downloadZip",
          )}
        </Button>
      )}
      {!archivePath && href && (
        <a
          href={href}
          target="_blank"
          rel="noopener noreferrer"
          className="flex items-center gap-1 break-all text-[13px] text-info"
        >
          {href.replace("https://", "")}
          <Link2 className="size-3 shrink-0" />
        </a>
      )}
      {!href && <div className="break-all text-[13px] text-foreground">{getSourceDisplayText(source)}</div>}
      {skill.import_source && (
        <div className="mt-2 break-all text-xs text-muted-foreground">
          <span>{t("claudeCodePlugins.skillDetail.overview.importedFrom")}: </span>
          <span className="text-foreground">{skill.import_source.url}</span>
          {skill.import_source.ref && skill.import_source.ref !== "HEAD" && <span> ({skill.import_source.ref})</span>}
        </div>
      )}
      {downloadError && (
        <p role="alert" className="mt-2 text-xs text-destructive">
          {downloadError}
        </p>
      )}
    </div>
  );
};

function SkillRefreshDialog({
  skill,
  accessToken,
  open,
  onOpenChange,
  onRefreshed,
}: {
  skill: SkillDetailData;
  accessToken: string;
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onRefreshed?: (response: SkillMutationResponse) => void;
}) {
  const { t } = useTranslation();
  const form = useZodForm(skillRefreshSchema, { defaultValues: initialSkillRefreshValues });
  const submitting = form.formState.isSubmitting;
  const [error, setError] = useState<string | null>(null);
  const importSource = skill.import_source;
  if (!importSource) return null;

  const handleClose = (nextOpen: boolean) => {
    if (!nextOpen) {
      form.setValue("ref", "");
      form.setValue("accessToken", "");
      setError(null);
    }
    onOpenChange(nextOpen);
  };

  const submit = form.handleSubmit(async (values) => {
    setError(null);
    try {
      const payload = toSkillRefreshPayload(values, skill.updated_at);
      const response = await refreshSkillHubSkill(accessToken, skill.name, payload);
      if (isPendingSkill(response)) {
        toast.success(t("skills.refresh.toasts.submitted"));
        onRefreshed?.(response);
      } else if (response.version === skill.version && response.updated_at === skill.updated_at) {
        toast.info(t("skills.refresh.toasts.upToDate"));
      } else {
        toast.success(t("skills.refresh.toasts.refreshed", { name: response.name, version: response.version ?? "" }));
        onRefreshed?.(response);
      }
      handleClose(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : t("skills.refresh.toasts.failed"));
    }
  });
  const handleSubmit = (event: React.FormEvent) => {
    event.preventDefault();
    if (!submitting) void submit(event);
  };

  return (
    <Dialog open={open} onOpenChange={handleClose}>
      <DialogContent className="sm:max-w-md">
        <DialogHeader>
          <DialogTitle>{t("skills.refresh.title")}</DialogTitle>
        </DialogHeader>
        <form onSubmit={handleSubmit} className="space-y-4">
          <div className="space-y-1">
            <div className="text-xs font-medium text-muted-foreground">{t("skills.refresh.sourceLabel")}</div>
            <div className="break-all rounded-md border border-border bg-muted/40 px-3 py-2 font-mono text-xs text-foreground">
              {importSource.url}
              {importSource.path ? ` (${importSource.path})` : ""}
            </div>
          </div>
          <div className="space-y-1">
            <label htmlFor="skill-refresh-ref" className="text-sm font-medium text-foreground">
              {t("skills.refresh.refLabel")}
            </label>
            <Controller
              control={form.control}
              name="ref"
              render={({ field }) => (
                <Input
                  id="skill-refresh-ref"
                  ref={field.ref}
                  value={field.value}
                  onChange={field.onChange}
                  placeholder={importSource.ref || "HEAD"}
                />
              )}
            />
            <p className="text-xs text-muted-foreground">{t("skills.refresh.refHint")}</p>
          </div>
          <div className="space-y-1">
            <label htmlFor="skill-refresh-token" className="text-sm font-medium text-foreground">
              {t("skills.refresh.accessTokenLabel")}
            </label>
            <Controller
              control={form.control}
              name="accessToken"
              render={({ field }) => (
                <Input
                  id="skill-refresh-token"
                  type="password"
                  autoComplete="off"
                  ref={field.ref}
                  value={field.value}
                  onChange={field.onChange}
                />
              )}
            />
            <p className="text-xs text-muted-foreground">{t("skills.refresh.accessTokenHint")}</p>
          </div>
          {error && (
            <p role="alert" className="text-xs text-destructive">
              {error}
            </p>
          )}
          <div className="flex justify-end gap-2">
            <Button type="button" variant="outline" onClick={() => handleClose(false)} disabled={submitting}>
              {t("skills.panel.deleteDialog.cancel")}
            </Button>
            <Button type="submit" disabled={submitting}>
              {t(submitting ? "skills.refresh.refreshing" : "skills.refresh.submit")}
            </Button>
          </div>
        </form>
      </DialogContent>
    </Dialog>
  );
}

interface SkillDetailProps {
  users?: UserIdentityLookup;
  skill: SkillDetailData;
  onBack: () => void;
  isAdmin?: boolean;
  accessToken?: string | null;
  onPublishClick?: () => void;
  onVisibilityClick?: () => void;
  visibilityActionLabel?: string;
  onEditClick?: () => void;
  onRestored?: (skill: SkillHubSkill) => void;
  canRefresh?: boolean;
  onRefreshed?: (response: SkillMutationResponse) => void;
}

const SkillDetail: React.FC<SkillDetailProps> = ({
  users = {},
  skill,
  onBack,
  accessToken,
  onEditClick,
  onVisibilityClick,
  visibilityActionLabel,
  onRestored,
  canRefresh = false,
  onRefreshed,
  isAdmin = false,
}) => {
  const { t, i18n: locale } = useTranslation();
  const [activeTab, setActiveTab] = useState("overview");
  const showRefresh = Boolean(canRefresh && accessToken && skill.import_source);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const [installOpen, setInstallOpen] = useState(false);
  const [refreshOpen, setRefreshOpen] = useState(false);
  const marketplaceRequiresKey = useClaudeCodeMarketplaceRequiresKey();
  const visibleTab = activeTab === "downloads" && !isAdmin ? "overview" : activeTab;
  const portableArchivePath = skill.downloadAvailable
    ? `/skill-hub/skills/${encodeURIComponent(skill.name)}/archive`
    : null;
  const archivePath = skill.portable
    ? portableArchivePath
    : getManagedSkillArchivePath(
        skill.name,
        skill.source,
        getProxyBaseUrl(),
        typeof window !== "undefined" ? window.location.origin : undefined,
      );
  const installDialogPath = skill.portable && installOpen ? archivePath : null;

  const copyToClipboard = (text: string, key: string) => {
    navigator.clipboard.writeText(text);
    setCopiedKey(key);
    setTimeout(() => setCopiedKey(null), 2000);
  };

  const installCommand = formatInstallCommand(skill);

  const proxyBaseUrl = getProxyBaseUrl().replace(/\/+$/, "");
  const marketplaceCommand = `/plugin marketplace add ${proxyBaseUrl}/claude-code/marketplace.json`;
  const settingsSnippet = buildMarketplaceSettingsSnippet(proxyBaseUrl, marketplaceRequiresKey);
  const creator = skill.created_by ? users[skill.created_by] : undefined;
  const author = skill.author ?? (creator ? { name: creator.user_alias, email: creator.user_email } : undefined);

  const detailRows = [
    ...(skill.category
      ? [{ property: t("claudeCodePlugins.skillDetail.properties.category"), value: skill.category }]
      : []),
    ...(skill.domain ? [{ property: t("claudeCodePlugins.skillDetail.properties.domain"), value: skill.domain }] : []),
    ...(skill.namespace
      ? [{ property: t("claudeCodePlugins.skillDetail.properties.namespace"), value: skill.namespace }]
      : []),
    ...(skill.version
      ? [{ property: t("claudeCodePlugins.skillDetail.properties.version"), value: skill.version }]
      : []),
    ...(author?.name ? [{ property: t("claudeCodePlugins.skillDetail.properties.author"), value: author.name }] : []),
    ...(author?.email
      ? [{ property: t("claudeCodePlugins.skillDetail.properties.authorEmail"), value: author.email }]
      : []),
    ...(accessToken && skill.created_by
      ? [{ property: t("skills.table.columns.createdBy"), value: userIdentityLabel(skill.created_by, users) }]
      : []),
    ...(accessToken && skill.approved_by
      ? [{ property: t("skills.table.columns.approvedBy"), value: userIdentityLabel(skill.approved_by, users) }]
      : []),
    ...(skill.homepage ? [{ property: t("skills.submissions.fields.homepage"), value: skill.homepage }] : []),
    ...(skill.created_at
      ? [
          {
            property: t("claudeCodePlugins.skillDetail.properties.added"),
            value: displayDate(new Date(skill.created_at), locale.language),
          },
        ]
      : []),
  ];

  const tabs = [
    { key: "overview", label: t("claudeCodePlugins.skillDetail.tabs.overview") },
    ...(!skill.portable ? [{ key: "usage", label: t("claudeCodePlugins.skillDetail.tabs.usage") }] : []),
    ...(accessToken ? [{ key: "history", label: t("claudeCodePlugins.skillDetail.history.title") }] : []),
    ...(isAdmin ? [{ key: "downloads", label: t("claudeCodePlugins.skillDetail.tabs.downloads") }] : []),
  ];

  return (
    <Tabs value={visibleTab} onValueChange={setActiveTab} className="block py-6 pl-0 pr-8">
      {/* Back link */}
      <div
        onClick={onBack}
        className="mb-6 inline-flex cursor-pointer items-center gap-1.5 text-sm text-muted-foreground"
      >
        <ArrowLeft className="size-3" />
        <span>{t("claudeCodePlugins.skillDetail.back")}</span>
      </div>

      {/* Header */}
      <div className="mb-2">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <h1 className="m-0 text-[28px] font-normal leading-tight text-foreground">{skill.name}</h1>
          <div className="flex items-center gap-2">
            {showRefresh && (
              <Button variant="outline" onClick={() => setRefreshOpen(true)}>
                <RefreshCw className="size-4" />
                {t("skills.refresh.button")}
              </Button>
            )}
            {onEditClick && (
              <Button variant="outline" onClick={onEditClick}>
                {t("skills.panel.editButton")}
              </Button>
            )}
            {(onVisibilityClick || visibilityActionLabel) && (
              <Button variant="outline" onClick={onVisibilityClick} disabled={!onVisibilityClick}>
                {visibilityActionLabel ?? t(skill.enabled ? "skills.panel.makePrivate" : "skills.panel.makePublic")}
              </Button>
            )}
            {skill.portable && archivePath && (
              <Button onClick={() => setInstallOpen(true)}>
                <Download className="size-4" />
                {t("skills.install.action")}
              </Button>
            )}
          </div>
        </div>
        {skill.description && (
          <p className="mb-0 ml-0 mr-0 mt-2 text-sm leading-relaxed text-muted-foreground">{skill.description}</p>
        )}
      </div>

      {showRefresh && accessToken && (
        <SkillRefreshDialog
          key={skill.id}
          skill={skill}
          accessToken={accessToken}
          open={refreshOpen}
          onOpenChange={setRefreshOpen}
          onRefreshed={onRefreshed}
        />
      )}

      {installDialogPath && (
        <SkillInstallDialog
          key={`${skill.id}:${getProxyBaseUrl()}`}
          name={skill.name}
          archivePath={installDialogPath}
          open={installOpen}
          onOpenChange={setInstallOpen}
        />
      )}

      {/* Tab bar */}
      <div className="mb-7 mt-6 border-b border-border">
        <TabsList variant="line" className="h-auto p-0">
          {tabs.map((tab) => (
            <TabsTrigger
              key={tab.key}
              value={tab.key}
              className={cn(
                "-mb-px h-auto cursor-pointer rounded-none border-b-[3px] px-5 py-3 text-sm after:hidden",
                visibleTab === tab.key
                  ? "border-info font-medium text-info"
                  : "border-transparent font-normal text-muted-foreground",
              )}
            >
              {tab.label}
            </TabsTrigger>
          ))}
        </TabsList>
      </div>

      {/* Overview tab */}
      {visibleTab === "history" && accessToken && (
        <TabsContent value="history">
          <SkillVersionHistory
            key={`${skill.id}:${accessToken}:${isAdmin}`}
            skill={skill}
            accessToken={accessToken}
            isAdmin={isAdmin}
            onRestored={onRestored}
          />
        </TabsContent>
      )}
      {visibleTab === "overview" && (
        <TabsContent value="overview" className="flex gap-16">
          {/* Left column */}
          <div className="min-w-0 flex-1">
            <h2 className="m-0 mb-1 text-lg font-normal text-foreground">
              {t("claudeCodePlugins.skillDetail.overview.title")}
            </h2>
            <p className="m-0 mb-4 text-[13px] text-muted-foreground">
              {t(skill.portable ? "skills.detail.subtitle" : "claudeCodePlugins.skillDetail.overview.subtitle")}
            </p>
            <table className="w-full border-collapse text-sm">
              <thead>
                <tr className="border-b border-border">
                  <th className="w-40 py-3 text-left font-medium text-muted-foreground">
                    {t("claudeCodePlugins.skillDetail.overview.propertyHeader")}
                  </th>
                  <th className="py-3 text-left font-medium text-muted-foreground">{skill.name}</th>
                </tr>
              </thead>
              <tbody>
                {detailRows.map((row, i) => (
                  <tr key={i} className="border-b border-border">
                    <td className="py-3 text-foreground">{row.property}</td>
                    <td className="py-3 text-foreground">{row.value}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Right sidebar */}
          <div className="w-60 shrink-0">
            <div className="mb-6">
              <div className="mb-1 text-xs text-muted-foreground">
                {t("claudeCodePlugins.skillDetail.overview.status")}
              </div>
              <span
                className={cn(
                  "rounded-xl px-2.5 py-[3px] text-xs font-medium",
                  skill.enabled ? "bg-success/10 text-success" : "bg-muted text-muted-foreground",
                )}
              >
                {skill.enabled
                  ? t("claudeCodePlugins.skillDetail.overview.public")
                  : t(skill.portable ? "skills.detail.private" : "claudeCodePlugins.skillDetail.overview.draft")}
              </span>
            </div>

            <SkillSource
              key={skill.id}
              skill={skill}
              accessToken={accessToken}
              isAdmin={isAdmin}
              archivePath={archivePath}
            />

            {skill.keywords && skill.keywords.length > 0 && (
              <div className="mb-6">
                <div className="mb-2 text-xs text-muted-foreground">
                  {t("claudeCodePlugins.skillDetail.overview.tags")}
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {skill.keywords.map((kw) => (
                    <span
                      key={kw}
                      className="rounded-2xl border border-border bg-card px-3 py-1 text-xs text-foreground"
                    >
                      {kw}
                    </span>
                  ))}
                </div>
              </div>
            )}

            <div>
              <div className="mb-1 text-xs text-muted-foreground">
                {t("claudeCodePlugins.skillDetail.overview.skillId")}
              </div>
              <div className="break-all font-mono text-xs text-foreground">{skill.id}</div>
            </div>
          </div>
        </TabsContent>
      )}

      {/* How to Use tab */}
      {visibleTab === "usage" && (
        <TabsContent value="usage" className="max-w-[640px]">
          <h2 className="m-0 mb-2 text-lg font-normal text-foreground">
            {t("claudeCodePlugins.skillDetail.usage.title")}
          </h2>
          <p className="m-0 mb-6 text-sm leading-relaxed text-muted-foreground">
            {t("claudeCodePlugins.skillDetail.usage.intro")}
          </p>

          {/* Install command */}
          <div className="mb-6 overflow-hidden rounded-lg border border-border">
            <div className="flex items-center justify-between border-b border-border bg-muted px-4 py-2.5">
              <span className="text-[13px] font-medium text-foreground">
                {t("claudeCodePlugins.skillDetail.runInClaudeCode")}
              </span>
              <button
                onClick={() => copyToClipboard(installCommand, "install")}
                className={cn(
                  "flex cursor-pointer items-center gap-1 border-none bg-transparent p-0 text-xs",
                  copiedKey === "install" ? "text-success" : "text-info",
                )}
              >
                {copiedKey === "install" ? <Check className="size-3" /> : <Copy className="size-3" />}
                {copiedKey === "install"
                  ? t("claudeCodePlugins.skillDetail.copied")
                  : t("claudeCodePlugins.skillDetail.copy")}
              </button>
            </div>
            <pre className="m-0 bg-card px-4 py-3.5 font-mono text-sm text-foreground">{installCommand}</pre>
          </div>

          {/* Shown when the marketplace catalog is stale and the plugin isn't found yet */}
          <div className="mb-4 rounded-lg border border-warning/30 bg-warning/10 px-4 py-3">
            <p className="m-0 mb-2 text-[13px] leading-relaxed text-muted-foreground">
              {t("claudeCodePlugins.skillDetail.usage.staleCatalog", { name: skill.name })}
            </p>
            <pre className="m-0 bg-transparent font-mono text-[13px] text-foreground">
              /plugin marketplace update litellm
            </pre>
          </div>

          <p className="m-0 text-[13px] leading-relaxed text-muted-foreground">
            {t("claudeCodePlugins.skillDetail.usage.notConfigured")}{" "}
            <span onClick={() => setActiveTab("setup")} className="cursor-pointer text-info">
              {t("claudeCodePlugins.skillDetail.usage.seeSetup")}
            </span>
          </p>
        </TabsContent>
      )}

      {/* Setup tab (linked from usage) */}
      {visibleTab === "setup" && (
        <TabsContent value="setup" className="max-w-[640px]">
          <h2 className="m-0 mb-2 text-lg font-normal text-foreground">
            {t("claudeCodePlugins.skillDetail.setup.title")}
          </h2>

          {marketplaceRequiresKey ? (
            <>
              <div className="mb-4 rounded-lg border border-warning/30 bg-warning/10 px-4 py-3">
                <p className="m-0 mb-2 text-[13px] leading-relaxed text-muted-foreground">
                  {t("claudeCodePlugins.skillDetail.setup.removeFirst")}
                </p>
                <pre className="m-0 bg-transparent font-mono text-[13px] text-foreground">
                  /plugin marketplace remove litellm
                </pre>
              </div>
              <p className="m-0 mb-3 text-sm leading-relaxed text-muted-foreground">
                <Trans
                  i18nKey="claudeCodePlugins.skillDetail.setup.requiresKey"
                  components={{
                    settings: (
                      <code className="rounded bg-muted px-1.5 py-px text-[13px]">~/.claude/settings.json</code>
                    ),
                    placeholder: (
                      <code className="rounded bg-muted px-1.5 py-px text-[13px]">{MARKETPLACE_KEY_PLACEHOLDER}</code>
                    ),
                  }}
                />
              </p>
            </>
          ) : (
            <>
              {/* Option 1: single command — fastest path for most users */}
              <p className="m-0 mb-3 text-sm leading-relaxed text-muted-foreground">
                {t("claudeCodePlugins.skillDetail.setup.runCommand")}
              </p>
              <div className="mb-6 overflow-hidden rounded-lg border border-border">
                <div className="flex items-center justify-between border-b border-border bg-muted px-4 py-2.5">
                  <span className="text-[13px] font-medium text-foreground">
                    {t("claudeCodePlugins.skillDetail.runInClaudeCode")}
                  </span>
                  <button
                    onClick={() => copyToClipboard(marketplaceCommand, "marketplace-cmd")}
                    className={cn(
                      "flex cursor-pointer items-center gap-1 border-none bg-transparent p-0 text-xs",
                      copiedKey === "marketplace-cmd" ? "text-success" : "text-info",
                    )}
                  >
                    {copiedKey === "marketplace-cmd" ? <Check className="size-3" /> : <Copy className="size-3" />}
                    {copiedKey === "marketplace-cmd"
                      ? t("claudeCodePlugins.skillDetail.copied")
                      : t("claudeCodePlugins.skillDetail.copy")}
                  </button>
                </div>
                <pre className="m-0 bg-card px-4 py-3.5 font-mono text-[13px] text-foreground">
                  {marketplaceCommand}
                </pre>
              </div>

              {/* Option 2: settings.json — for persistent config or managed deployments.
                  extraKnownMarketplaces requires source to be a nested object, not a flat string. */}
              <p className="m-0 mb-3 text-sm leading-relaxed text-muted-foreground">
                <Trans
                  i18nKey="claudeCodePlugins.skillDetail.setup.orSettings"
                  components={{
                    settings: (
                      <code className="rounded bg-muted px-1.5 py-px text-[13px]">~/.claude/settings.json</code>
                    ),
                  }}
                />
              </p>
            </>
          )}
          <div className="overflow-hidden rounded-lg border border-border">
            <div className="flex items-center justify-between border-b border-border bg-muted px-4 py-2.5">
              <span className="text-[13px] font-medium text-foreground">~/.claude/settings.json</span>
              <button
                onClick={() => copyToClipboard(settingsSnippet, "settings")}
                className={cn(
                  "flex cursor-pointer items-center gap-1 border-none bg-transparent p-0 text-xs",
                  copiedKey === "settings" ? "text-success" : "text-info",
                )}
              >
                {copiedKey === "settings" ? <Check className="size-3" /> : <Copy className="size-3" />}
                {copiedKey === "settings"
                  ? t("claudeCodePlugins.skillDetail.copied")
                  : t("claudeCodePlugins.skillDetail.copy")}
              </button>
            </div>
            <pre className="m-0 bg-card px-4 py-3.5 font-mono text-[13px] text-foreground">{settingsSnippet}</pre>
          </div>
        </TabsContent>
      )}
      {isAdmin && visibleTab === "downloads" && (
        <TabsContent value="downloads">
          <SkillDownloads skill={skill} accessToken={accessToken} />
        </TabsContent>
      )}
    </Tabs>
  );
};

export default SkillDetail;
