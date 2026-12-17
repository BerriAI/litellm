import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import { toast } from "@/lib/toast";
import { getSkillHubSyncStatus, triggerSkillHubSync } from "@/components/networking";
import type { SkillHubSyncResult } from "@/components/claude_code_plugins/types";

export function useSkillHubSync(
  accessToken: string | null,
  isAdmin: boolean,
  queryScope: readonly unknown[],
  refreshSkills: () => Promise<void>,
) {
  const { t } = useTranslation();
  const [isSyncing, setIsSyncing] = useState(false);
  const [lastManualSync, setLastManualSync] = useState<SkillHubSyncResult | null>(null);

  const syncQuery = {
    queryKey: [...queryScope, "sync"],
    queryFn: () => getSkillHubSyncStatus(accessToken!),
    enabled: Boolean(accessToken),
    retry: false,
  };
  const syncStatus = useQuery(syncQuery);

  const highlightedSkillNames = useMemo(() => {
    if (!lastManualSync || lastManualSync.status !== "success") return undefined;
    const names = [...(lastManualSync.added ?? []), ...(lastManualSync.updated ?? [])];
    return names.length > 0 ? new Set(names) : undefined;
  }, [lastManualSync]);

  const handleSyncNow = async () => {
    if (!accessToken || !isAdmin || isSyncing) return;
    setIsSyncing(true);
    try {
      const result = await triggerSkillHubSync(accessToken);
      setLastManualSync(result);
      await refreshSkills();
      if (result.status === "error") {
        toast.error(result.error || t("skills.sync.failed"));
      }
    } catch (error) {
      console.error("Error syncing skills from repository:", error);
      toast.error(t("skills.sync.failed"));
    } finally {
      setIsSyncing(false);
    }
  };

  return {
    syncStatus: syncStatus.data,
    isSyncing,
    lastManualSync,
    highlightedSkillNames,
    handleSyncNow,
  };
}
