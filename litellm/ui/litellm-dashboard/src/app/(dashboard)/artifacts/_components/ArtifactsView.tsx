"use client";

import { useDebouncedValue } from "@tanstack/react-pacer/debouncer";
import { useInfiniteQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { ArrowLeft, Search } from "lucide-react";
import { parseAsString, parseAsStringLiteral, useQueryState } from "nuqs";
import React, { useCallback, useMemo, useState } from "react";
import { useTranslation } from "react-i18next";

import DeleteResourceModal from "@/components/common_components/DeleteResourceModal";
import {
  Artifact,
  ArtifactListResponse,
  ArtifactSection,
  ArtifactVisibility,
  deleteArtifact,
  enableArtifacts,
  fetchArtifactList,
  updateArtifactSharing,
} from "../api";
import { Button } from "@/components/ui/button";
import { ApiError } from "@/lib/http/client";
import { PageContent } from "@/components/shared/Page";
import { uiHref } from "@/utils/uiHref";
import { ExploreGallery } from "./ExploreGallery";
import styles from "./explore.module.css";
import { toast } from "@/lib/toast";
import { DEBOUNCE_WAIT_MS } from "@/utils/debounceConstants";

import { ArtifactSettings } from "./ArtifactSettings";
import { ArtifactShareDialog } from "./ArtifactShareDialog";
import { ARTIFACT_PREVIEW_KEY } from "./ArtifactCover";
import { ArtifactLibrary, LibraryGallery, libraryViews } from "./ArtifactLibrary";
import { ArtifactsTable } from "./ArtifactsTable";

interface ArtifactsViewProps {
  scope: string;
  section: ArtifactSection;
  isAdmin: boolean;
  enabled: boolean;
}

const ARTIFACT_LIST_KEY = "artifactList" as const;

const sectionTitles = {
  explore: "artifacts.browse.explore",
  manage: "artifacts.browse.manage",
} as const;

const sectionStyles = { library: "mx-auto w-full max-w-[84rem]", explore: styles.explore, manage: undefined };

const libraryFilter = parseAsStringLiteral(libraryViews).withDefault("all");

function ArtifactHeader({
  section,
  search,
  onSearch,
}: {
  section: Exclude<ArtifactSection, "library">;
  search: string;
  onSearch: (value: string) => void;
}) {
  const { t } = useTranslation();
  return (
    <>
      <a href={uiHref("artifacts")} className={styles.back}>
        <ArrowLeft size={14} />
        {t("artifacts.view.title")}
      </a>
      <div className={section === "explore" ? styles.galleryHeading : styles.heading}>
        <div>
          <h1>{t(sectionTitles[section])}</h1>
          {section === "explore" && <p>{t("artifacts.browse.audience")}</p>}
        </div>
        {section === "explore" && (
          <label className={styles.search}>
            <Search size={16} aria-hidden="true" />
            <input
              value={search}
              onChange={(e) => onSearch(e.target.value)}
              placeholder={t("artifacts.browse.search")}
              aria-label={t("artifacts.browse.search")}
              type="search"
            />
          </label>
        )}
      </div>
    </>
  );
}

function ArtifactLoadError({ error, isAdmin, onEnabled }: { error: Error; isAdmin: boolean; onEnabled: () => void }) {
  const { t } = useTranslation();
  const enable = useMutation({ mutationFn: enableArtifacts, onSuccess: onEnabled });
  const reason = error instanceof ApiError && error.status === 404 ? error.message : undefined;
  const disabled = reason === "artifacts_disabled" || reason === "artifacts_disabled_by_config";
  const canEnable = reason === "artifacts_disabled" && isAdmin;
  const description = isAdmin ? t("artifacts.view.off.description") : t("artifacts.view.off.askAdmin");
  const disabledMessage = reason === "artifacts_disabled_by_config" ? t("artifacts.view.off.config") : description;
  return (
    <div role="status" className="rounded-lg border bg-muted/40 p-6 text-sm">
      <div className="font-medium text-foreground">
        {disabled ? t("artifacts.view.off.title") : t("artifacts.view.loadFailed")}
      </div>
      <div className="text-muted-foreground">{disabled ? disabledMessage : error.message}</div>
      {canEnable && (
        <Button className="mt-4" disabled={enable.isPending} onClick={() => enable.mutate()}>
          {t("artifacts.view.off.enable")}
        </Button>
      )}
      {enable.error && <p role="alert">{enable.error.message}</p>}
    </div>
  );
}

function ConfirmArtifactDeletion({
  artifact,
  deleting,
  onClose,
  onConfirm,
}: {
  artifact: Artifact;
  deleting: boolean;
  onClose: () => void;
  onConfirm: () => void;
}) {
  const { t } = useTranslation();
  return (
    <DeleteResourceModal
      isOpen
      title={t("artifacts.view.deleteModal.title")}
      message={t("artifacts.view.deleteModal.message")}
      resourceInformationTitle={t("artifacts.view.deleteModal.infoTitle")}
      resourceInformation={[
        { label: t("artifacts.view.deleteModal.fields.title"), value: artifact.title },
        { label: t("artifacts.view.deleteModal.fields.artifactId"), value: artifact.artifact_id, code: true },
        {
          label: t("artifacts.view.deleteModal.fields.owner"),
          value: artifact.owner_user_email ?? artifact.owner_user_id,
          code: !artifact.owner_user_email,
        },
      ]}
      onCancel={onClose}
      onOk={onConfirm}
      confirmLoading={deleting}
    />
  );
}

function useArtifactList(scope: string, collection: ArtifactSection | "shared", titleSearch: string, enabled: boolean) {
  const listQuery = {
    queryKey: [ARTIFACT_LIST_KEY, scope, collection, titleSearch],
    queryFn: ({ pageParam }: { pageParam: number }) => fetchArtifactList(pageParam, titleSearch, collection),
    initialPageParam: 0,
    getNextPageParam: (last: ArtifactListResponse, pages: ArtifactListResponse[]) => {
      if (!last.has_more) return undefined;
      return last.next_offset ?? pages.reduce((count, page) => count + page.artifacts.length, 0);
    },
    enabled,
    retry: false,
  };
  return useInfiniteQuery(listQuery);
}

function shouldRecommendObjectStorage(page: ArtifactListResponse | undefined, enabled: boolean, error: Error | null) {
  return enabled && !error && page?.recommend_object_storage === true;
}

export function ArtifactsView({ scope, enabled, section, isAdmin }: ArtifactsViewProps) {
  const { t } = useTranslation();
  const [search, setSearch] = useQueryState("q", parseAsString.withDefault(""));
  const [filter, setFilter] = useQueryState("view", libraryFilter);
  const collection = section === "library" && filter === "shared" ? "shared" : section;
  const exploreHref =
    uiHref("artifacts/explore") + (search.trim() ? "?" + new URLSearchParams({ q: search.trim() }) : "");
  const [titleSearch] = useDebouncedValue(search.trim(), { wait: DEBOUNCE_WAIT_MS });
  const [sharing, setSharing] = useState<Artifact | null>(null);
  const [artifactToDelete, setArtifactToDelete] = useState<Artifact | null>(null);

  const queryClient = useQueryClient();
  const permitted = section !== "manage" || isAdmin;
  const { data, error, isLoading, isFetching, hasNextPage, isFetchingNextPage, fetchNextPage } = useArtifactList(
    scope,
    collection,
    titleSearch,
    enabled && permitted,
  );
  const invalidateList = useCallback(
    () => queryClient.invalidateQueries({ queryKey: [ARTIFACT_LIST_KEY, scope] }),
    [queryClient, scope],
  );

  const shareMutation = useMutation({
    mutationFn: (args: { artifact: Artifact; visibility: ArtifactVisibility; shareWith: string[] }) => {
      return updateArtifactSharing(args.artifact.artifact_id, {
        visibility: args.visibility,
        share_with: args.shareWith,
        expected_updated_at: args.artifact.updated_at,
      });
    },
    onSuccess: (artifact) => {
      toast.success(t("artifacts.view.toasts.shared", { name: artifact.title }));
      setSharing(null);
      invalidateList();
    },
    onError: (error: Error) => {
      if (error instanceof ApiError && error.status === 409) {
        setSharing(null);
        void invalidateList();
      }
      toast.error(t("artifacts.view.toasts.shareFailed", { error: error.message }));
    },
  });

  const deleteMutation = useMutation({
    mutationFn: (artifact: Artifact) => deleteArtifact(artifact.artifact_id),
    onSuccess: (_, artifact) => {
      toast.success(t("artifacts.view.toasts.deleted", { name: artifact.title }));
      setArtifactToDelete(null);
      invalidateList();
    },
    onError: (error: Error) => {
      toast.error(t("artifacts.view.toasts.deleteFailed", { error: error.message }));
    },
  });
  const firstPage = data?.pages[0];

  const rows = useMemo(() => (enabled ? data?.pages.flatMap((page) => page.artifacts) ?? [] : []), [data, enabled]);

  function renderContent() {
    if (!permitted) return <p role="status">{t("artifacts.browse.adminOnly")}</p>;
    if (error) return <ArtifactLoadError error={error} isAdmin={isAdmin} onEnabled={invalidateList} />;
    if (section === "explore")
      return (
        <ExploreGallery
          artifacts={rows}
          scope={scope}
          loading={isLoading}
          hasMore={!!hasNextPage}
          searching={Boolean(search)}
        />
      );
    if (section === "library")
      return (
        <LibraryGallery
          artifacts={rows}
          scope={scope}
          loading={isLoading}
          searching={Boolean(titleSearch)}
          hasMore={!!hasNextPage}
          onShareClick={setSharing}
          onDeleteClick={setArtifactToDelete}
        />
      );
    return (
      <ArtifactsTable
        data={rows}
        isLoading={isLoading}
        isRefreshing={isFetching && !isLoading}
        onRefresh={invalidateList}
        searchValue={search}
        onSearchChange={setSearch}
        onShareClick={setSharing}
        onDeleteClick={setArtifactToDelete}
      />
    );
  }
  const finished = !isFetching && !error && !hasNextPage;
  const emptySearch = titleSearch && rows.length === 0 && finished;

  return (
    <>
      <PageContent className={sectionStyles[section]}>
        {section === "library" ? (
          <ArtifactLibrary
            filter={filter}
            onFilter={(value) => void setFilter(value === "all" ? null : value)}
            search={search}
            onSearch={(value) => void setSearch(value || null)}
            isAdmin={isAdmin}
            settings={<ArtifactSettings isAdmin={isAdmin} page={firstPage} onSaved={invalidateList} />}
            recommendObjectStorage={shouldRecommendObjectStorage(firstPage, enabled, error)}
            onRefresh={() => {
              void invalidateList();
              void queryClient.invalidateQueries({ queryKey: [ARTIFACT_PREVIEW_KEY, scope] });
            }}
            refreshing={isFetching}
          >
            {renderContent()}
          </ArtifactLibrary>
        ) : (
          <>
            <ArtifactHeader section={section} search={search} onSearch={(value) => void setSearch(value || null)} />
            {renderContent()}
          </>
        )}
        {section === "library" && emptySearch && (
          <a className={styles.crossSearch} href={exploreHref}>
            {t("artifacts.browse.searchExplore")}
          </a>
        )}
        {hasNextPage && (
          <div className="flex justify-center">
            <Button variant="outline" size="sm" disabled={isFetchingNextPage} onClick={() => fetchNextPage()}>
              {t("artifacts.view.loadMore")}
            </Button>
          </div>
        )}
      </PageContent>

      <ArtifactShareDialog
        scope={scope}
        key={sharing?.artifact_id}
        artifact={sharing}
        allowPublicLinks={Boolean(firstPage?.allow_public_links)}
        allowSharingWithEveryone={Boolean(firstPage?.allow_sharing_with_everyone)}
        isSaving={shareMutation.isPending}
        onClose={() => setSharing(null)}
        onSave={async (nextVisibility, shareWith) => {
          if (sharing) {
            await shareMutation.mutateAsync({ artifact: sharing, visibility: nextVisibility, shareWith });
          }
        }}
      />

      {artifactToDelete && (
        <ConfirmArtifactDeletion
          artifact={artifactToDelete}
          deleting={deleteMutation.isPending}
          onClose={() => setArtifactToDelete(null)}
          onConfirm={() => deleteMutation.mutate(artifactToDelete)}
        />
      )}
    </>
  );
}

export default ArtifactsView;
