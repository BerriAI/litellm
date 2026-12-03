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
  const loadStatus = async ({ signal }: { signal: AbortSignal }) =>
    (await backgroundFetchClient.GET(preferencePath, { signal, credentials: "same-origin" })).data;
  const queryOptions = {
    queryKey,
    queryFn: loadStatus,
    retry: false as const,
    gcTime: 0,
    staleTime: 0,
  };
  const { data } = useQuery(queryOptions);
  const save = useMutation({
    mutationFn: async (opted_out: boolean) =>
      (await backgroundFetchClient.PATCH(preferencePath, { body: { opted_out }, credentials: "same-origin" })).data,
    onSuccess: (status) => queryClient.setQueryData(queryKey, status),
    onError: () => {
      toast.error(t("lensPrivacy.preferenceSaveFailed"));
      void queryClient.invalidateQueries({ queryKey });
    },
  });

  if (!data || (!data.allow_lens_self_opt_out && !data.excluded)) return null;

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
      {data.excluded && <p className="text-xs font-medium text-muted-foreground">{t("lensPrivacy.excludedByAdmin")}</p>}
    </div>
  );
}
