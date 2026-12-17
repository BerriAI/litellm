import { Button } from "@/components/ui/button";
import { Switch } from "@/components/ui/switch";
import { backgroundFetchClient } from "@/lib/http/api";
import { toast } from "@/lib/toast";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";

const preferencePath = "/lens/privacy/me";

export function LensPrivacyPreference({ userId }: { userId: string }) {
  const { t } = useTranslation();
  const queryClient = useQueryClient();
  const queryKey = ["lens-privacy", "preference", userId];
  const loadStatus = async ({ signal }: { signal: AbortSignal }) => {
    const { data } = await backgroundFetchClient.GET(preferencePath, { signal, credentials: "same-origin" });
    if (!data) throw new Error(t("lensPrivacy.preferenceLoadFailed"));
    return data;
  };
  const queryOptions = {
    queryKey,
    queryFn: loadStatus,
    retry: false as const,
    gcTime: 0,
    staleTime: 0,
  };
  const { data, isError, isFetching, refetch } = useQuery(queryOptions);
  const save = useMutation({
    mutationFn: async (opted_out: boolean) =>
      (await backgroundFetchClient.PATCH(preferencePath, { body: { opted_out }, credentials: "same-origin" })).data,
    onSuccess: async (status) => {
      await queryClient.cancelQueries({ queryKey, exact: true });
      queryClient.setQueryData(queryKey, status);
      void queryClient.invalidateQueries({ queryKey: ["get", "/lens/collection/me"] });
      void queryClient.invalidateQueries({ queryKey: ["get", "/lens/collection/rules"] });
    },
    onError: () => {
      toast.error(t("lensPrivacy.preferenceSaveFailed"));
      void queryClient.invalidateQueries({ queryKey });
    },
  });

  const loadError = isError ? (
    <div className="flex items-center gap-2 px-3 py-2">
      <p className="text-sm text-foreground" role="alert">
        {t("lensPrivacy.preferenceLoadFailed")}
      </p>
      <Button variant="outline" size="sm" onClick={() => void refetch()} disabled={isFetching}>
        {t("lensPrivacy.retry")}
      </Button>
    </div>
  ) : null;

  if (!data || (!data.allow_lens_self_opt_out && !data.excluded)) return loadError;

  return (
    <div className="space-y-1 px-3 py-2">
      {data.allow_lens_self_opt_out && (
        <div className="flex items-center justify-between gap-3">
          <span className="text-sm text-foreground">{t("lensPrivacy.preference")}</span>
          <Switch
            size="sm"
            checked={data.opted_out}
            disabled={save.isPending}
            onCheckedChange={(checked) => save.mutate(checked)}
            aria-label={t("lensPrivacy.preference")}
          />
        </div>
      )}
      {loadError}
      {data.excluded && <p className="text-xs font-medium text-muted-foreground">{t("lensPrivacy.excludedByAdmin")}</p>}
    </div>
  );
}
