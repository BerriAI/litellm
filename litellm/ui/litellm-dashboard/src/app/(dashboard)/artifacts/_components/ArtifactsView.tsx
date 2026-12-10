"use client";

import { useDebouncedValue } from "@tanstack/react-pacer/debouncer";
import { useInfiniteQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { FileCode2 } from "lucide-react";
import React, { useCallback, useMemo, useState } from "react";
import { useTranslation } from "react-i18next";

import { ConnectArtifactsMcp } from "@/components/mcp_tools/ConnectArtifactsMcp";
import DeleteResourceModal from "@/components/common_components/DeleteResourceModal";
import {
  Artifact,
  ArtifactListResponse,
  ArtifactVisibility,
  deleteArtifact,
  fetchArtifactList,
  updateArtifactSharing,
} from "../api";
import { Button } from "@/components/ui/button";
import { ApiError } from "@/lib/http/client";
import { PageContent } from "@/components/shared/Page";
import { PageHeader, PageHeaderDescription, PageHeaderTitle } from "@/components/shared/PageHeader";
import { toast } from "@/lib/toast";
import { DEBOUNCE_WAIT_MS } from "@/utils/debounceConstants";

import { ArtifactShareDialog } from "./ArtifactShareDialog";
import { ArtifactsTable } from "./ArtifactsTable";

interface ArtifactsViewProps {
  scope: string;
  enabled: boolean;
}

const ARTIFACT_LIST_KEY = "artifactList" as const;

export function ArtifactsView({ scope, enabled }: ArtifactsViewProps) {
  const { t } = useTranslation();
  const [search, setSearch] = useState("");
  const [titleSearch] = useDebouncedValue(search.trim(), { wait: DEBOUNCE_WAIT_MS });
  const [sharing, setSharing] = useState<Artifact | null>(null);
  const [artifactToDelete, setArtifactToDelete] = useState<Artifact | null>(null);

  const queryClient = useQueryClient();
  const listQuery = {
    queryKey: [ARTIFACT_LIST_KEY, scope, titleSearch],
    queryFn: ({ pageParam }: { pageParam: number }) => fetchArtifactList(pageParam, titleSearch),
    initialPageParam: 0,
    getNextPageParam: (last: ArtifactListResponse, pages: ArtifactListResponse[]) => {
      return last.has_more ? pages.reduce((count, page) => count + page.artifacts.length, 0) : undefined;
    },
    enabled,
    retry: false,
  };
  const { data, error, isLoading, isFetching, hasNextPage, isFetchingNextPage, fetchNextPage } =
    useInfiniteQuery(listQuery);
  const turnedOff = error instanceof ApiError && error.status === 404;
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
  const deleting = deleteMutation.isPending;

  const rows = useMemo(() => (enabled ? data?.pages.flatMap((page) => page.artifacts) ?? [] : []), [data, enabled]);

  return (
    <>
      <PageContent>
        <PageHeader aside={enabled ? <ConnectArtifactsMcp /> : undefined}>
          <PageHeaderTitle>
            <FileCode2 />
            {t("artifacts.view.title")}
          </PageHeaderTitle>
          <PageHeaderDescription>
            {t("artifacts.view.intro")}{" "}
            <a
              className="text-primary underline underline-offset-4"
              href="https://docs.litellm.ai/docs/mcp_artifacts#quick-start"
              target="_blank"
              rel="noopener noreferrer"
            >
              {t("artifacts.view.quickStart")}
            </a>
          </PageHeaderDescription>
        </PageHeader>

        {error ? (
          <div role="status" className="rounded-lg border bg-muted/40 p-6 text-sm">
            <div className="font-medium text-foreground">
              {turnedOff ? t("artifacts.view.off.title") : t("artifacts.view.loadFailed")}
            </div>
            <div className="text-muted-foreground">
              {turnedOff ? t("artifacts.view.off.description") : error.message}
            </div>
          </div>
        ) : (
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
        key={sharing?.artifact_id ?? "closed"}
        artifact={sharing}
        allowPublicLinks={data?.pages[0]?.allow_public_links ?? false}
        allowSharingWithEveryone={data?.pages[0]?.allow_sharing_with_everyone ?? false}
        isSaving={shareMutation.isPending}
        onClose={() => setSharing(null)}
        onSave={(nextVisibility, shareWith) => {
          if (sharing) {
            shareMutation.mutate({ artifact: sharing, visibility: nextVisibility, shareWith });
          }
        }}
      />

      <DeleteResourceModal
        isOpen={!!artifactToDelete}
        title={t("artifacts.view.deleteModal.title")}
        message={t("artifacts.view.deleteModal.message")}
        resourceInformationTitle={t("artifacts.view.deleteModal.infoTitle")}
        resourceInformation={
          artifactToDelete
            ? [
                { label: t("artifacts.view.deleteModal.fields.title"), value: artifactToDelete.title },
                {
                  label: t("artifacts.view.deleteModal.fields.artifactId"),
                  value: artifactToDelete.artifact_id,
                  code: true,
                },
                {
                  label: t("artifacts.view.deleteModal.fields.owner"),
                  value: artifactToDelete.owner_user_id,
                  code: true,
                },
              ]
            : []
        }
        onCancel={() => setArtifactToDelete(null)}
        onOk={() => {
          if (artifactToDelete) deleteMutation.mutate(artifactToDelete);
        }}
        confirmLoading={deleting}
      />
    </>
  );
}

export default ArtifactsView;
