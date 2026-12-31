"use client";

import { ArrowRight, Compass, ExternalLink, Info, MoreHorizontal, RefreshCw, Search, Settings2 } from "lucide-react";
import type { ReactNode } from "react";
import { useTranslation } from "react-i18next";

import { DateCell, UserPopoverCell } from "@/components/shared/table_cells";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { buttonVariants } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { InputGroup, InputGroupAddon, InputGroupInput } from "@/components/ui/input-group";
import { Skeleton } from "@/components/ui/skeleton";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { cn } from "@/lib/cva.config";
import { uiHref } from "@/utils/uiHref";
import type { Artifact } from "../api";
import { artifactViewerHref, sharedLabel } from "../utils";
import { ArtifactActions } from "./ArtifactActions";
import { ArtifactCover } from "./ArtifactCover";
import { ArtifactsEmptyState } from "./ArtifactsTable";

export const libraryViews = ["all", "shared"] as const;
type LibraryView = (typeof libraryViews)[number];

export function ArtifactLibrary({
  filter,
  onFilter,
  search,
  onSearch,
  isAdmin,
  settings,
  recommendObjectStorage,
  onRefresh,
  refreshing,
  children,
}: {
  filter: LibraryView;
  onFilter: (value: LibraryView) => void;
  search: string;
  onSearch: (value: string) => void;
  isAdmin: boolean;
  settings?: ReactNode;
  recommendObjectStorage: boolean;
  onRefresh: () => void;
  refreshing: boolean;
  children: ReactNode;
}) {
  const { t } = useTranslation();
  return (
    <>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h1 className="text-3xl font-semibold tracking-tight">{t("artifacts.view.title")}</h1>
        <div className="flex flex-wrap items-center gap-2">
          {settings}
          <a
            href="https://github.com/BerriAI/litellm/discussions/58344#discussion-11540951"
            target="_blank"
            rel="noreferrer"
            className={buttonVariants({ variant: "ghost", size: "sm", className: "text-muted-foreground" })}
          >
            {t("artifacts.browse.shareFeedback")}
            <ExternalLink aria-hidden="true" data-icon="inline-end" />
          </a>
        </div>
      </div>
      {isAdmin && recommendObjectStorage && (
        <Alert role="note">
          <Info aria-hidden="true" />
          <AlertDescription>
            {t("artifacts.browse.storageRecommendation")}{" "}
            <a href="https://docs.litellm.ai/docs/mcp_artifacts#storage" target="_blank" rel="noreferrer">
              {t("artifacts.browse.storageSetup")}
            </a>
          </AlertDescription>
        </Alert>
      )}
      <a
        href={uiHref("artifacts/explore")}
        aria-labelledby="artifacts-explore-title artifacts-explore-action"
        aria-describedby="artifacts-explore-description"
        className="flex flex-wrap items-center justify-between gap-x-4 gap-y-3 rounded-lg border border-info/20 bg-info/10 px-4 py-3.5 transition-colors hover:bg-info/15 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring sm:px-5"
      >
        <div className="flex min-w-0 items-center gap-3">
          <Compass className="size-6 shrink-0 text-info" aria-hidden="true" />
          <div>
            <span id="artifacts-explore-title" className="block text-lg leading-6 font-semibold">
              {t("artifacts.browse.explore")}
            </span>
            <span id="artifacts-explore-description" className="block text-sm text-muted-foreground">
              {t("artifacts.browse.exploreHint")}
            </span>
          </div>
        </div>
        <span id="artifacts-explore-action" className={buttonVariants({ size: "sm" })}>
          {t("artifacts.browse.openGallery")}
          <ArrowRight aria-hidden="true" />
        </span>
      </a>

      <Tabs value={filter} onValueChange={(value) => onFilter(value === "shared" ? "shared" : "all")} className="gap-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <TabsList aria-label={t("artifacts.browse.library")}>
            <TabsTrigger value="all">{t("artifacts.browse.allLibrary")}</TabsTrigger>
            <TabsTrigger value="shared">{t("artifacts.browse.shared")}</TabsTrigger>
          </TabsList>
          <div className="flex min-w-0 grow items-center gap-1 sm:grow-0">
            <InputGroup className="min-w-0 sm:w-56">
              <InputGroupInput
                type="search"
                value={search}
                onChange={(e) => onSearch(e.target.value)}
                placeholder={t("artifacts.table.searchPlaceholder")}
                aria-label={t("artifacts.table.searchPlaceholder")}
              />
              <InputGroupAddon>
                <Search aria-hidden="true" />
              </InputGroupAddon>
            </InputGroup>
            <DropdownMenu>
              <DropdownMenuTrigger
                aria-label={t("artifacts.browse.options")}
                title={t("artifacts.browse.options")}
                className={buttonVariants({ variant: "ghost", size: "icon" })}
              >
                <MoreHorizontal />
              </DropdownMenuTrigger>
              <DropdownMenuContent align="end" className="w-max">
                <DropdownMenuItem disabled={refreshing} onClick={onRefresh}>
                  <RefreshCw />
                  {t("shared.dataTable.toolbar.refresh")}
                </DropdownMenuItem>
                {isAdmin && (
                  <DropdownMenuItem render={<a href={uiHref("artifacts/manage")} />}>
                    <Settings2 />
                    {t("artifacts.browse.manage")}
                  </DropdownMenuItem>
                )}
              </DropdownMenuContent>
            </DropdownMenu>
          </div>
        </div>
        <TabsContent value={filter}>{children}</TabsContent>
      </Tabs>
    </>
  );
}

const grid = "grid grid-cols-[repeat(auto-fill,minmax(min(100%,16rem),1fr))] gap-4";

export function LibraryGallery({
  artifacts,
  scope,
  loading,
  searching,
  hasMore,
  onShareClick,
  onDeleteClick,
}: {
  artifacts: Artifact[];
  scope: string;
  loading: boolean;
  searching: boolean;
  hasMore: boolean;
  onShareClick: (artifact: Artifact) => void;
  onDeleteClick: (artifact: Artifact) => void;
}) {
  const { t } = useTranslation();
  if (loading)
    return (
      <div className={grid} role="status" aria-label={t("artifacts.table.loading")} aria-busy="true">
        {[0, 1, 2].map((i) => (
          <Skeleton key={i} className="aspect-square rounded-xl" />
        ))}
      </div>
    );
  if (!artifacts.length) return hasMore ? null : <ArtifactsEmptyState isSearching={searching} />;
  return (
    <div className={grid}>
      {artifacts.map((artifact) => (
        <Card
          key={artifact.artifact_id}
          className="relative min-w-0 gap-0 overflow-hidden py-0 transition-shadow hover:ring-foreground/25"
        >
          <ArtifactCover
            artifact={artifact}
            scope={scope}
            collection="library"
            className="relative isolate aspect-3/2 overflow-hidden border-b bg-muted"
          />
          <div className="px-3.5 pt-2 pb-3">
            <div className="flex items-center gap-1">
              <h2 className="min-w-0 flex-1 truncate text-sm font-semibold">
                <a
                  className="after:absolute after:inset-0 focus-visible:outline-none focus-visible:after:rounded-xl focus-visible:after:ring-2 focus-visible:after:ring-inset focus-visible:after:ring-ring"
                  title={artifact.title}
                  href={artifactViewerHref(artifact.artifact_id)}
                  target="_blank"
                  rel="noopener noreferrer"
                >
                  {artifact.title}
                </a>
              </h2>
              <div className="relative -mr-1">
                <ArtifactActions artifact={artifact} onShareClick={onShareClick} onDeleteClick={onDeleteClick} />
              </div>
            </div>
            <div className="flex items-center justify-between gap-2 text-xs text-muted-foreground">
              <div className="relative min-w-0">
                <UserPopoverCell
                  userAlias={null}
                  userEmail={artifact.owner_user_email ?? null}
                  userId={artifact.owner_user_id}
                  width={220}
                />
              </div>
              {artifact.updated_at && (
                <div className="relative shrink-0" title={t("artifacts.table.columns.updated")}>
                  <DateCell value={artifact.updated_at} precision="date" />
                </div>
              )}
            </div>
            <p
              className={cn(
                "mt-1 line-clamp-2 wrap-anywhere text-xs text-muted-foreground",
                artifact.visibility === "public" && "text-destructive",
              )}
            >
              {t(`artifacts.visibility.${artifact.visibility}`)}
              {artifact.shared_via && (
                <>
                  {" "}
                  · <span>{sharedLabel(artifact.shared_via, t)}</span>
                </>
              )}
            </p>
          </div>
        </Card>
      ))}
    </div>
  );
}
