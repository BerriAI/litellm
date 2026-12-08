"use client";

import { useDebouncedValue } from "@tanstack/react-pacer/debouncer";
import { useInfiniteQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { FileCode2 } from "lucide-react";
import { parseAsString, parseAsStringLiteral, useQueryStates } from "nuqs";
import React, { useCallback, useMemo, useState } from "react";
import { useTranslation } from "react-i18next";

import DeleteResourceModal from "@/components/common_components/DeleteResourceModal";
import {
  ArtifactListResponse,
  ArtifactSummary,
  ArtifactVisibility,
  deleteArtifact,
  fetchArtifactList,
  updateArtifactSharing,
} from "../api";
import { Button } from "@/components/ui/button";
import { PageContent } from "@/components/shared/Page";
import { PageHeader, PageHeaderDescription, PageHeaderTitle } from "@/components/shared/PageHeader";
import { toast } from "@/lib/toast";
import { DEBOUNCE_WAIT_MS } from "@/utils/debounceConstants";

import { ARTIFACT_VISIBILITIES } from "../utils";
import { ArtifactShareDialog } from "./ArtifactShareDialog";
import { ArtifactsTable } from "./ArtifactsTable";
import { ArtifactViewerSheet } from "./ArtifactViewerSheet";

interface ArtifactsViewProps {
  accessToken: string | null;
}

const ARTIFACT_LIST_KEY = "artifactList" as const;

const ARTIFACT_FILTER_PARSERS = {
  search: parseAsString.withDefault(""),
  tag: parseAsString.withDefault(""),
  visibility: parseAsStringLiteral(ARTIFACT_VISIBILITIES),
};

export function ArtifactsView({ accessToken }: ArtifactsViewProps) {
  const { t } = useTranslation();
  const [{ search: searchInput, tag: tagInput, visibility }, setFilters] = useQueryStates(ARTIFACT_FILTER_PARSERS);
  const setSearchInput = useCallback((search: string) => setFilters({ search: search || null }), [setFilters]);
  const setTagInput = useCallback((tag: string) => setFilters({ tag: tag || null }), [setFilters]);
  const setVisibility = useCallback(
    (next: ArtifactVisibility | null) => setFilters({ visibility: next }),
    [setFilters],
  );
  const [debouncedSearch] = useDebouncedValue(searchInput, { wait: DEBOUNCE_WAIT_MS });
  const [debouncedTag] = useDebouncedValue(tagInput, { wait: DEBOUNCE_WAIT_MS });
  const [viewing, setViewing] = useState<ArtifactSummary | null>(null);
  const [sharing, setSharing] = useState<ArtifactSummary | null>(null);
  const [deleting, setDeleting] = useState<ArtifactSummary | null>(null);

  const queryClient = useQueryClient();
  const filters = {
    search: debouncedSearch || undefined,
    tag: debouncedTag || undefined,
    visibility: visibility ?? undefined,
  };
  const listQuery = {
    queryKey: [ARTIFACT_LIST_KEY, debouncedSearch, debouncedTag, visibility],
    queryFn: ({ pageParam }: { pageParam: number }) =>
      fetchArtifactList({ ...filters, offset: pageParam || undefined }),
    initialPageParam: 0,
    getNextPageParam: (last: ArtifactListResponse, pages: ArtifactListResponse[]) => {
      return last.has_more ? pages.reduce((count, page) => count + page.artifacts.length, 0) : undefined;
    },
    enabled: !!accessToken,
  };
  const { data, isLoading, isFetching, hasNextPage, isFetchingNextPage, fetchNextPage } = useInfiniteQuery(listQuery);
  const invalidateList = useCallback(
    () => queryClient.invalidateQueries({ queryKey: [ARTIFACT_LIST_KEY] }),
    [queryClient],
  );

  const shareMutation = useMutation({
    mutationFn: (args: { artifactId: string; visibility: ArtifactVisibility; shareWith: string[] }) => {
      return updateArtifactSharing(args.artifactId, {
        visibility: args.visibility,
        share_with: args.shareWith,
      });
    },
    onSuccess: (artifact) => {
      toast.success(t("artifacts.view.toasts.shared", { name: artifact.title }));
      setSharing(null);
      setViewing((open) => (open?.artifact_id === artifact.artifact_id ? artifact : open));
      invalidateList();
    },
    onError: (error: Error) => {
      toast.error(t("artifacts.view.toasts.shareFailed", { error: error.message }));
    },
  });

  const deleteMutation = useMutation({
    mutationFn: (artifact: ArtifactSummary) => {
      return deleteArtifact(artifact.artifact_id).then(() => artifact);
    },
    onSuccess: (artifact) => {
      toast.success(t("artifacts.view.toasts.deleted", { name: artifact.title }));
      setDeleting(null);
      setViewing((open) => (open?.artifact_id === artifact.artifact_id ? null : open));
      invalidateList();
    },
    onError: (error: Error) => {
      toast.error(t("artifacts.view.toasts.deleteFailed", { error: error.message }));
    },
  });

  const rows = useMemo(() => data?.pages.flatMap((page) => page.artifacts) ?? [], [data]);
  const hasActiveFilter = !!debouncedSearch || !!debouncedTag || visibility !== null;

  return (
    <>
      <PageContent>
        <PageHeader>
          <PageHeaderTitle>
            <FileCode2 />
            {t("artifacts.view.title")}
          </PageHeaderTitle>
          <PageHeaderDescription>{t("artifacts.view.intro")}</PageHeaderDescription>
        </PageHeader>

        <ArtifactsTable
          data={rows}
          isLoading={isLoading}
          isRefreshing={isFetching && !isLoading}
          onRefresh={invalidateList}
          searchValue={searchInput}
          onSearchChange={setSearchInput}
          tagValue={tagInput}
          onTagChange={setTagInput}
          visibility={visibility}
          onVisibilityChange={setVisibility}
          hasActiveFilter={hasActiveFilter}
          onViewClick={setViewing}
          onShareClick={setSharing}
          onDeleteClick={setDeleting}
        />
        {hasNextPage && (
          <div className="flex justify-center">
            <Button variant="outline" size="sm" disabled={isFetchingNextPage} onClick={() => fetchNextPage()}>
              {t("artifacts.view.loadMore")}
            </Button>
          </div>
        )}
      </PageContent>

      <ArtifactViewerSheet artifact={viewing} onClose={() => setViewing(null)} onShareClick={setSharing} />

      <ArtifactShareDialog
        key={sharing?.artifact_id ?? "closed"}
        artifact={sharing}
        allowPublicLinks={data?.pages[0]?.allow_public_links ?? false}
        allowSharingWithEveryone={data?.pages[0]?.allow_sharing_with_everyone ?? false}
        isSaving={shareMutation.isPending}
        onClose={() => setSharing(null)}
        onSave={(nextVisibility, shareWith) => {
          if (sharing) {
            shareMutation.mutate({ artifactId: sharing.artifact_id, visibility: nextVisibility, shareWith });
          }
        }}
      />

      <DeleteResourceModal
        isOpen={!!deleting}
        title={t("artifacts.view.deleteModal.title")}
        message={t("artifacts.view.deleteModal.message")}
        resourceInformationTitle={t("artifacts.view.deleteModal.infoTitle")}
        resourceInformation={
          deleting
            ? [
                { label: t("artifacts.view.deleteModal.fields.title"), value: deleting.title },
                { label: t("artifacts.view.deleteModal.fields.artifactId"), value: deleting.artifact_id, code: true },
                { label: t("artifacts.view.deleteModal.fields.owner"), value: deleting.owner_user_id, code: true },
              ]
            : []
        }
        onCancel={() => {
          if (!deleteMutation.isPending) setDeleting(null);
        }}
        onOk={() => {
          if (deleting) deleteMutation.mutate(deleting);
        }}
        confirmLoading={deleteMutation.isPending}
      />
    </>
  );
}

export default ArtifactsView;
