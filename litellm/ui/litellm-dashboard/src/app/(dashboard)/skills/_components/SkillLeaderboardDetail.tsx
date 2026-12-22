"use client";

import { useQuery } from "@tanstack/react-query";
import { Download } from "lucide-react";
import { useState, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";

import { getSourceLink } from "@/components/claude_code_plugins/helpers";
import SkillInstallDialog from "@/components/claude_code_plugins/SkillInstallDialog";
import { buildPublicHubInstallCommand, findPublicSkill } from "@/components/claude_code_plugins/skillInstall";
import type { SkillHubSkill } from "@/components/claude_code_plugins/types";
import { usePublicSkillIndex } from "@/components/claude_code_plugins/usePublicSkillIndex";
import { getProxyBaseUrl, getSkillHubSkill, getSkillHubSkillContent } from "@/components/networking";
import { Button, buttonVariants } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { displayDate } from "@/i18n/displayDate";
import { codeSamples } from "@/i18n/untranslated/codeSamples";
import { cn } from "@/lib/cva.config";
import { uiHref } from "@/utils/uiHref";

import { InstallBox, SectionLabel } from "./SkillsHubParts";
import { skillSourceLabel, stripFrontmatter } from "./skillLeaderboard";

const MARKDOWN_ELEMENTS = [
  "h1",
  "h2",
  "h3",
  "h4",
  "p",
  "a",
  "strong",
  "em",
  "ul",
  "ol",
  "li",
  "blockquote",
  "pre",
  "code",
  "table",
  "thead",
  "tbody",
  "tr",
  "td",
  "th",
  "hr",
];

const MARKDOWN_STYLES = cn(
  "text-[15px] leading-7 text-muted-foreground",
  "[&_h1]:mb-4 [&_h1]:mt-2 [&_h1]:text-3xl [&_h1]:font-semibold [&_h1]:tracking-tight [&_h1]:text-foreground",
  "[&_h2]:mb-2 [&_h2]:mt-8 [&_h2]:text-xl [&_h2]:font-semibold [&_h2]:text-foreground",
  "[&_h3]:mb-2 [&_h3]:mt-6 [&_h3]:font-semibold [&_h3]:text-foreground",
  "[&_p]:my-3 [&_ul]:my-3 [&_ul]:list-disc [&_ul]:pl-6 [&_ol]:my-3 [&_ol]:list-decimal [&_ol]:pl-6 [&_li]:my-1",
  "[&_a]:text-foreground [&_a]:underline [&_strong]:text-foreground",
  "[&_code]:rounded [&_code]:bg-muted [&_code]:px-1 [&_code]:py-0.5 [&_code]:font-mono [&_code]:text-[13px] [&_code]:text-foreground",
  "[&_pre]:my-4 [&_pre]:overflow-x-auto [&_pre]:rounded-md [&_pre]:bg-muted [&_pre]:p-4 [&_pre_code]:bg-transparent [&_pre_code]:p-0",
  "[&_table]:my-4 [&_table]:w-full [&_table]:text-sm [&_th]:border-b [&_th]:border-border [&_th]:py-2 [&_th]:text-left [&_th]:font-medium [&_th]:text-foreground [&_td]:border-b [&_td]:border-border [&_td]:py-2",
  "[&_blockquote]:border-l-2 [&_blockquote]:border-border [&_blockquote]:pl-4",
);

interface SkillLeaderboardDetailProps {
  name: string;
  accessToken: string | null;
  manageLabel: string | null;
  onBack: () => void;
}

function Section({ label, children }: { label: string; children: ReactNode }) {
  return (
    <section className="flex flex-col gap-4">
      <div className="border-b border-border pb-3">
        <SectionLabel>{label}</SectionLabel>
      </div>
      {children}
    </section>
  );
}

function Fact({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="flex flex-col gap-2">
      <SectionLabel>{label}</SectionLabel>
      <div className="font-mono text-sm text-foreground">{children}</div>
    </div>
  );
}

function Installation({ skill }: { skill: SkillHubSkill }) {
  const { t } = useTranslation();
  const [dialogOpen, setDialogOpen] = useState(false);
  const gatewayUrl = getProxyBaseUrl().replace(/\/+$/, "");
  const archivePath = skill.download_url ? `/skill-hub/skills/${encodeURIComponent(skill.name)}/archive` : null;
  const index = usePublicSkillIndex(gatewayUrl, Boolean(archivePath));
  const publicSkill =
    archivePath && index !== undefined ? findPublicSkill(index, `${gatewayUrl}${archivePath}`) : undefined;
  const command = publicSkill ? buildPublicHubInstallCommand(gatewayUrl, publicSkill.name) : null;
  if (!archivePath) {
    return <p className="text-sm text-muted-foreground">{t("skills.hubDetail.installUnavailable")}</p>;
  }
  return (
    <div className="flex flex-col gap-3">
      {command ? (
        <InstallBox command={command} label={t("skills.install.command")} />
      ) : (
        <p className="text-sm text-muted-foreground">{t("skills.hubDetail.privateInstall")}</p>
      )}
      <Button variant="outline" size="sm" className="self-start" onClick={() => setDialogOpen(true)}>
        <Download />
        {t("skills.hubDetail.installOptions")}
      </Button>
      {dialogOpen && (
        <SkillInstallDialog name={skill.name} archivePath={archivePath} open onOpenChange={setDialogOpen} />
      )}
    </div>
  );
}

function SkillMarkdown({ skill, accessToken }: { skill: SkillHubSkill; accessToken: string }) {
  const { t } = useTranslation();
  const content = useQuery({
    queryKey: ["skill-hub", accessToken, "content", skill.name, skill.updated_at],
    queryFn: () => getSkillHubSkillContent(accessToken, skill.name),
  });
  if (content.isLoading) return <Skeleton className="h-40 w-full" />;
  if (content.isError) {
    return (
      <p role="alert" className="text-sm text-destructive">
        {t("skills.hubDetail.contentFailed")}
      </p>
    );
  }
  return (
    <article className={MARKDOWN_STYLES}>
      <Markdown remarkPlugins={[remarkGfm]} allowedElements={MARKDOWN_ELEMENTS} unwrapDisallowed skipHtml>
        {stripFrontmatter(content.data ?? "")}
      </Markdown>
    </article>
  );
}

function SkillFacts({
  skill,
  source,
  manageLabel,
}: {
  skill: SkillHubSkill;
  source: string | null;
  manageLabel: string | null;
}) {
  const { t, i18n } = useTranslation();
  const repositoryUrl = skill.import_source?.url
    ? getSourceLink({ source: "url", url: skill.import_source.url })
    : getSourceLink(skill.source);
  return (
    <aside className="flex flex-col gap-10 lg:pt-12">
      <div className="flex flex-col gap-2">
        <SectionLabel>{t("skills.leaderboard.columns.downloads")}</SectionLabel>
        <p className="font-mono text-4xl font-semibold text-foreground">
          {t("format.compactNumber", { val: skill.download_count ?? 0 })}
        </p>
      </div>
      {source && (
        <Fact label={t("skills.hubDetail.repository")}>
          {repositoryUrl ? (
            <a href={repositoryUrl} target="_blank" rel="noopener noreferrer" className="break-all hover:underline">
              {source}
            </a>
          ) : (
            <span className="break-all">{source}</span>
          )}
        </Fact>
      )}
      {skill.created_at && (
        <Fact label={t("skills.hubDetail.firstSeen")}>{displayDate(new Date(skill.created_at), i18n.language)}</Fact>
      )}
      {skill.version && <Fact label={t("claudeCodePlugins.skillDetail.properties.version")}>{skill.version}</Fact>}
      <Fact label={t("skills.hubDetail.visibility")}>
        {t(skill.visibility === "public" ? "skills.hubDetail.public" : "skills.leaderboard.private")}
      </Fact>
      <Fact label={t("skills.table.columns.securityScan")}>
        <span className={skill.security_scan_passed ? "text-success" : "text-muted-foreground"}>
          {t(skill.security_scan_passed ? "skills.hubDetail.scanPassed" : "skills.hubDetail.scanMissing")}
        </span>
      </Fact>
      {manageLabel && (
        <a
          href={uiHref("skills/manage")}
          className={cn(buttonVariants({ variant: "outline", size: "sm" }), "self-start")}
        >
          {manageLabel}
        </a>
      )}
    </aside>
  );
}

export default function SkillLeaderboardDetail({
  name,
  accessToken,
  manageLabel,
  onBack,
}: SkillLeaderboardDetailProps) {
  const { t } = useTranslation();
  const detail = useQuery({
    queryKey: ["skill-hub", accessToken, "detail", name],
    queryFn: () => getSkillHubSkill(accessToken!, name),
    enabled: Boolean(accessToken),
  });
  const skill = detail.data;
  const source = skill ? skillSourceLabel(skill) : null;

  return (
    <div className="mx-auto flex w-full max-w-5xl flex-col gap-10 py-6">
      <nav
        aria-label={t("skills.hubDetail.breadcrumb")}
        className="flex items-center gap-2 text-sm text-muted-foreground"
      >
        <button type="button" onClick={onBack} className="hover:text-foreground">
          {t("skills.leaderboard.title")}
        </button>
        {source && (
          <>
            <span aria-hidden="true">/</span>
            <span className="font-mono">{source}</span>
          </>
        )}
        <span aria-hidden="true">/</span>
        <span className="text-foreground">{name}</span>
      </nav>

      {detail.isError && (
        <div role="alert" className="flex items-center gap-2 text-sm text-destructive">
          {t("skills.panel.detailFailed")}
          <Button variant="link" onClick={() => void detail.refetch()}>
            {t("skills.submissions.retry")}
          </Button>
        </div>
      )}
      {detail.isLoading && <Skeleton className="h-64 w-full" />}

      {skill && (
        <>
          <header className="-mt-4 flex flex-col gap-3">
            <h1 className="text-4xl font-semibold tracking-tight text-foreground">{skill.name}</h1>
            {skill.keywords && skill.keywords.length > 0 && (
              <ul aria-label={t("claudeCodePlugins.skillDetail.overview.tags")} className="flex flex-wrap gap-1.5">
                {skill.keywords.map((tag) => (
                  <li
                    key={tag}
                    className="rounded-full border border-border px-2.5 py-0.5 text-xs text-muted-foreground"
                  >
                    {tag}
                  </li>
                ))}
              </ul>
            )}
          </header>

          <div className="grid gap-12 lg:grid-cols-[minmax(0,1fr)_14rem]">
            <div className="flex min-w-0 flex-col gap-10">
              <Section label={t("skills.hubDetail.installation")}>
                <Installation skill={skill} />
              </Section>
              {skill.description && (
                <Section label={t("skills.hubDetail.summary")}>
                  <p className="rounded-md bg-muted px-6 py-5 text-sm font-medium leading-relaxed text-foreground">
                    {skill.description}
                  </p>
                </Section>
              )}
              {skill.content_url && accessToken && (
                <Section label={codeSamples.skills.manifestFile}>
                  <SkillMarkdown skill={skill} accessToken={accessToken} />
                </Section>
              )}
            </div>

            <SkillFacts skill={skill} source={source} manageLabel={manageLabel} />
          </div>
        </>
      )}
    </div>
  );
}
