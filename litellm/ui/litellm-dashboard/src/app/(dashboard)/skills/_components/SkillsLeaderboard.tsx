"use client";

import { useQuery } from "@tanstack/react-query";
import { ChevronDown, Lock, Search } from "lucide-react";
import { parseAsString, useQueryState } from "nuqs";
import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";

import { useSkillFilters } from "@/components/claude_code_plugins/skillCatalog";
import { buildPublicHubInstallCommand } from "@/components/claude_code_plugins/skillInstall";
import type { SkillHubSkill } from "@/components/claude_code_plugins/types";
import { usePublicSkillIndex } from "@/components/claude_code_plugins/usePublicSkillIndex";
import { getProxyBaseUrl, listSkillHubSkills } from "@/components/networking";
import { PageContent } from "@/components/shared/Page";
import { Button, buttonVariants } from "@/components/ui/button";
import { Kbd } from "@/components/ui/kbd";
import { Skeleton } from "@/components/ui/skeleton";
import { useUrlTab } from "@/hooks/useUrlTab";
import { cn } from "@/lib/cva.config";
import { uiHref } from "@/utils/uiHref";

import { skillPermissions } from "./ClaudeCodePluginsPanel";
import SkillLeaderboardDetail from "./SkillLeaderboardDetail";
import { InstallBox, SectionLabel } from "./skillsHubParts";
import {
  LEADERBOARD_SORT,
  LEADERBOARD_TABS,
  leaderboardRows,
  skillSourceLabel,
  type LeaderboardRow,
  type LeaderboardTab,
} from "./skillLeaderboard";

interface SkillsLeaderboardProps {
  accessToken: string | null;
  userRole?: string;
  isViewOnly?: boolean;
}

const ROW = "grid h-14 grid-cols-[3rem_minmax(0,1fr)_7rem] items-center gap-4 border-b border-border";

const isTypingTarget = (target: EventTarget | null) =>
  target instanceof HTMLElement && (target.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName));

function useSlashToFocus() {
  const ref = useRef<HTMLInputElement>(null);
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== "/" || event.metaKey || event.ctrlKey || event.altKey || isTypingTarget(event.target)) return;
      event.preventDefault();
      ref.current?.focus();
    };
    document.addEventListener("keydown", onKeyDown);
    return () => document.removeEventListener("keydown", onKeyDown);
  }, []);
  return ref;
}

function Hero({ manageLabel }: { manageLabel: string | null }) {
  const { t } = useTranslation();
  const gatewayUrl = getProxyBaseUrl().replace(/\/+$/, "");
  const index = usePublicSkillIndex(gatewayUrl, true);
  const hasPublicSkills =
    typeof index === "object" && index !== null && "skills" in index && Array.isArray(index.skills)
      ? index.skills.length > 0
      : false;
  const command = hasPublicSkills ? buildPublicHubInstallCommand(gatewayUrl) : null;
  return (
    <section className="grid gap-x-16 gap-y-8 md:grid-cols-[minmax(0,2fr)_minmax(0,3fr)]">
      <div>
        <h1 className="text-5xl font-semibold tracking-tight text-foreground">{t("skills.leaderboard.title")}</h1>
        <p className="mt-3 font-mono text-sm font-medium uppercase tracking-wide text-foreground">
          {t("skills.leaderboard.tagline")}
        </p>
      </div>
      <div className="flex flex-col gap-4">
        <p className="text-xl leading-snug text-muted-foreground">{t("skills.leaderboard.description")}</p>
        {manageLabel && (
          <a href={uiHref("skills/manage")} className={cn(buttonVariants({ variant: "outline" }), "self-start")}>
            {manageLabel}
          </a>
        )}
      </div>
      {command && (
        <div className="flex flex-col gap-3 md:col-span-1">
          <SectionLabel>{t("skills.leaderboard.tryIt")}</SectionLabel>
          <InstallBox command={command} label={t("skills.leaderboard.hubCommand")} />
        </div>
      )}
    </section>
  );
}

function LeaderboardSkillRow({ rank, skill, onOpen }: { rank: number; skill: SkillHubSkill; onOpen: () => void }) {
  const { t } = useTranslation();
  const source = skillSourceLabel(skill);
  return (
    <li>
      <button type="button" onClick={onOpen} className={cn(ROW, "w-full text-left hover:bg-muted/50")}>
        <span className="font-mono text-sm text-muted-foreground">{rank}</span>
        <span className="flex min-w-0 flex-col justify-center gap-0.5">
          <span className="flex min-w-0 items-center gap-1.5">
            <span className="truncate font-semibold text-foreground">{skill.name}</span>
            {skill.visibility === "private" && (
              <Lock
                role="img"
                aria-label={t("skills.leaderboard.private")}
                className="size-3 shrink-0 text-muted-foreground"
              />
            )}
          </span>
          {source && <span className="truncate font-mono text-xs text-muted-foreground">{source}</span>}
        </span>
        <span className="text-right font-mono text-sm text-foreground">
          {t("format.compactNumber", { val: skill.download_count ?? 0 })}
        </span>
      </button>
    </li>
  );
}

function MoreFromSourceRow({ row, onExpand }: { row: Extract<LeaderboardRow<SkillHubSkill>, { kind: "more" }>; onExpand: () => void }) {
  const { t } = useTranslation();
  return (
    <li>
      <button type="button" onClick={onExpand} className={cn(ROW, "w-full text-left hover:bg-muted/50")}>
        <span />
        <span className="flex items-center gap-1 font-mono text-sm text-muted-foreground">
          {t("skills.leaderboard.moreFromSource", {
            count: row.skills.length,
            source: row.source,
            total: t("format.compactNumber", { val: row.total }),
          })}
          <ChevronDown className="size-3.5" />
        </span>
        <span />
      </button>
    </li>
  );
}

function LoadingRows() {
  return Array.from({ length: 8 }, (_, index) => (
    <li key={index} className={ROW} aria-hidden="true">
      <Skeleton className="h-4 w-5" />
      <span className="flex flex-col gap-1.5">
        <Skeleton className="h-4 w-40" />
        <Skeleton className="h-3 w-28" />
      </span>
      <Skeleton className="ml-auto h-4 w-10" />
    </li>
  ));
}

export default function SkillsLeaderboard({ accessToken, userRole = "", isViewOnly = false }: SkillsLeaderboardProps) {
  const { t } = useTranslation();
  const { canWrite, isAdmin } = skillPermissions(accessToken, userRole, isViewOnly);
  const [tab, setTab] = useUrlTab<LeaderboardTab>(LEADERBOARD_TABS, "all", "skills_tab");
  const [selectedSkill, setSelectedSkill] = useQueryState("skill", parseAsString.withOptions({ history: "push" }));
  const [expanded, setExpanded] = useState<ReadonlySet<string>>(new Set());
  const searchRef = useSlashToFocus();
  const { search, setSearch, pagination, onPaginationChange } = useSkillFilters();
  const { pageIndex, pageSize } = pagination;
  const query = {
    limit: pageSize,
    offset: pageIndex * pageSize,
    query: search,
    sort_by: LEADERBOARD_SORT[tab],
    sort_order: "desc" as const,
  };
  const skills = useQuery({
    queryKey: ["skill-hub", accessToken, userRole, "leaderboard", query],
    queryFn: () => listSkillHubSkills(accessToken!, query),
    enabled: Boolean(accessToken),
  });
  const manageLabel = canWrite ? t(isAdmin ? "skills.leaderboard.manage" : "skills.leaderboard.submit") : null;

  if (selectedSkill) {
    return (
      <PageContent>
        <SkillLeaderboardDetail
          name={selectedSkill}
          accessToken={accessToken}
          manageLabel={manageLabel}
          onBack={() => void setSelectedSkill(null)}
        />
      </PageContent>
    );
  }

  const rows = leaderboardRows(skills.data?.skills ?? [], pageIndex * pageSize + 1, expanded);
  const changeTab = (next: LeaderboardTab) => {
    setTab(next);
    setExpanded(new Set());
    onPaginationChange({ pageIndex: 0, pageSize });
  };
  const tabLabel = (value: LeaderboardTab) =>
    value === "all" && skills.data
      ? t("skills.leaderboard.tabs.allWithCount", { count: skills.data.count })
      : t(`skills.leaderboard.tabs.${value}`);

  return (
    <PageContent>
      <div className="mx-auto flex w-full max-w-5xl flex-col gap-14 py-6">
        <Hero manageLabel={manageLabel} />
        <section className="flex flex-col">
          <SectionLabel className="mb-5">{t("skills.leaderboard.heading")}</SectionLabel>
          <label className="flex h-11 items-center gap-3 border-b border-foreground">
            <Search aria-hidden="true" className="size-4 text-muted-foreground" />
            <input
              ref={searchRef}
              type="search"
              aria-label={t("skills.leaderboard.search")}
              placeholder={t("skills.leaderboard.search")}
              value={search}
              onChange={(event) => setSearch(event.target.value)}
              className="h-full min-w-0 flex-1 border-0 bg-transparent p-0 font-mono text-sm outline-none ring-0 placeholder:text-muted-foreground focus:ring-0"
            />
            <Kbd className="border border-border bg-transparent font-mono">/</Kbd>
          </label>
          <div role="tablist" aria-label={t("skills.leaderboard.heading")} className="mt-5 flex gap-4">
            {LEADERBOARD_TABS.map((value) => (
              <button
                key={value}
                type="button"
                role="tab"
                aria-selected={tab === value}
                onClick={() => changeTab(value)}
                className={cn(
                  "border-b pb-1.5 font-mono text-sm",
                  tab === value ? "border-foreground text-foreground" : "border-transparent text-muted-foreground",
                )}
              >
                {tabLabel(value)}
              </button>
            ))}
          </div>
          <div
            className={cn(ROW, "mt-6 h-10 font-mono text-xs uppercase tracking-wider text-muted-foreground")}
            aria-hidden="true"
          >
            <span>#</span>
            <span>{t("skills.leaderboard.columns.skill")}</span>
            <span className="text-right">{t("skills.leaderboard.columns.downloads")}</span>
          </div>
          {skills.isError && (
            <div role="alert" className="flex items-center gap-2 py-4 text-sm text-destructive">
              {t("skills.panel.loadFailed")}
              <Button variant="link" onClick={() => void skills.refetch()}>
                {t("skills.submissions.retry")}
              </Button>
            </div>
          )}
          <ol aria-label={t("skills.leaderboard.heading")}>
            {skills.isLoading && <LoadingRows />}
            {rows.map((row) =>
              row.kind === "skill" ? (
                <LeaderboardSkillRow
                  key={row.skill.id}
                  rank={row.rank}
                  skill={row.skill}
                  onOpen={() => void setSelectedSkill(row.skill.name)}
                />
              ) : (
                <MoreFromSourceRow
                  key={row.key}
                  row={row}
                  onExpand={() => setExpanded((current) => new Set([...current, row.key]))}
                />
              ),
            )}
          </ol>
          {skills.isSuccess && rows.length === 0 && (
            <p className="py-10 text-center font-mono text-sm text-muted-foreground">
              {t(search ? "skills.leaderboard.noMatches" : "skills.table.empty.title")}
            </p>
          )}
          {(pageIndex > 0 || skills.data?.next_offset != null) && (
            <div className="mt-6 flex justify-between font-mono text-sm">
              <Button
                variant="ghost"
                disabled={pageIndex === 0 || skills.isFetching}
                onClick={() => onPaginationChange({ pageIndex: pageIndex - 1, pageSize })}
              >
                {t("skills.submissions.previous")}
              </Button>
              <Button
                variant="ghost"
                disabled={skills.data?.next_offset == null || skills.isFetching}
                onClick={() => onPaginationChange({ pageIndex: pageIndex + 1, pageSize })}
              >
                {t("skills.submissions.next")}
              </Button>
            </div>
          )}
        </section>
      </div>
    </PageContent>
  );
}
