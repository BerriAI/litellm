import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { backgroundFetchClient } from "@/lib/http/api";
import type { components } from "@/lib/http/schema";
import { toast } from "@/lib/toast";
import { useInfiniteQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { useTranslation } from "react-i18next";

const exclusionsPath = "/lens/admin/privacy/exclusions";
const exclusionPath = "/lens/admin/privacy/exclusions/{user_id}";

export function LensExclusions({ adminId }: { adminId: string }) {
  const { t } = useTranslation();
  const queryClient = useQueryClient();
  const [userId, setUserId] = useState("");
  const [addedUserId, setAddedUserId] = useState<string | null>(null);
  const queryKey = ["lens-privacy", "exclusions", adminId];
  const loadPage = async ({ pageParam, signal }: { pageParam: string | undefined; signal: AbortSignal }) => {
    const { data } = await backgroundFetchClient.GET(exclusionsPath, {
      params: { query: { cursor: pageParam } },
      signal,
    });
    if (!data) throw new Error(t("lensPrivacy.loadExclusionsFailed"));
    return data;
  };
  const queryOptions = {
    queryKey,
    initialPageParam: undefined as string | undefined,
    queryFn: loadPage,
    getNextPageParam: (page: components["schemas"]["LensExclusionPage"]) => page.next_cursor ?? undefined,
  };
  const exclusions = useInfiniteQuery(queryOptions);
  const save = useMutation({
    mutationFn: async ({ targetId, excluded }: { targetId: string; excluded: boolean }) => {
      const params = { path: { user_id: targetId } };
      return excluded
        ? backgroundFetchClient.PUT(exclusionPath, { params })
        : backgroundFetchClient.DELETE(exclusionPath, { params });
    },
    onSuccess: async (_, { excluded, targetId }) => {
      if (excluded) {
        setUserId("");
        setAddedUserId(targetId);
      }
      await Promise.all([
        queryClient.invalidateQueries({ queryKey }),
        queryClient.invalidateQueries({ queryKey: ["get", "/lens/collection/rules"] }),
        queryClient.invalidateQueries({ queryKey: ["get", "/lens/collection/me"] }),
      ]);
    },
    onError: (error) => toast.fromError(error),
  });
  const excludedIds = exclusions.data?.pages.flatMap((page) => page.user_ids) ?? [];

  return (
    <Card>
      <CardHeader>
        <CardTitle>{t("lensPrivacy.exclusionsTitle")}</CardTitle>
        <CardDescription>{t("lensPrivacy.exclusionsDescription")}</CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        <form
          className="flex flex-wrap items-end gap-2"
          onSubmit={(event) => {
            event.preventDefault();
            if (userId.trim() && !save.isPending) {
              setAddedUserId(null);
              save.mutate({ targetId: userId.trim(), excluded: true });
            }
          }}
        >
          <div className="space-y-1">
            <Label htmlFor="lens-exclusion-user-id">{t("lensPrivacy.userId")}</Label>
            <Input
              id="lens-exclusion-user-id"
              value={userId}
              disabled={save.isPending}
              onChange={(event) => setUserId(event.target.value)}
            />
          </div>
          <Button type="submit" disabled={!userId.trim() || save.isPending}>
            {t("lensPrivacy.addExclusion")}
          </Button>
        </form>
        {addedUserId && <p role="status">{t("lensPrivacy.exclusionAdded", { userId: addedUserId })}</p>}
        {exclusions.isPending && <p role="status">{t("lensPrivacy.loadingExclusions")}</p>}
        {exclusions.isError && (
          <div className="flex items-center gap-2">
            <p role="alert">{t("lensPrivacy.loadExclusionsFailed")}</p>
            <Button
              variant="outline"
              size="sm"
              onClick={() => void exclusions.refetch()}
              disabled={exclusions.isFetching}
            >
              {t("lensPrivacy.retry")}
            </Button>
          </div>
        )}
        {exclusions.data && (
          <Table aria-label={t("lensPrivacy.exclusionsTitle")}>
            <TableHeader>
              <TableRow>
                <TableHead>{t("lensPrivacy.userId")}</TableHead>
                <TableHead className="text-right">{t("lensPrivacy.actions")}</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {excludedIds.length === 0 && (
                <TableRow>
                  <TableCell colSpan={2} className="text-muted-foreground">
                    {t("lensPrivacy.noExclusions")}
                  </TableCell>
                </TableRow>
              )}
              {excludedIds.map((id) => (
                <TableRow key={id}>
                  <TableCell className="font-mono">{id}</TableCell>
                  <TableCell className="text-right">
                    <Button
                      variant="outline"
                      size="sm"
                      aria-label={t("lensPrivacy.removeUser", { userId: id })}
                      disabled={save.isPending}
                      onClick={() => {
                        setAddedUserId(null);
                        save.mutate({ targetId: id, excluded: false });
                      }}
                    >
                      {t("lensPrivacy.remove")}
                    </Button>
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        )}
        {exclusions.hasNextPage && (
          <Button
            variant="outline"
            size="sm"
            disabled={exclusions.isFetching || save.isPending}
            onClick={() => void exclusions.fetchNextPage()}
          >
            {t("lensPrivacy.loadMore")}
          </Button>
        )}
      </CardContent>
    </Card>
  );
}
