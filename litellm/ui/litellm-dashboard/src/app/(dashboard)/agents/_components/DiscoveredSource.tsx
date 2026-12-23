import type { ReactNode } from "react";
import { useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import type { SyncResult } from "./discoveryRefusal";
import type { Source } from "./discoveryTypes";

export function useSourceName() {
  const { t } = useTranslation();
  return (source?: Source) =>
    source?.state === "retired" ? t("agents.discovery.retiredSource", { name: source.name }) : source?.name;
}

interface DiscoveredSourceProps {
  source: Source;
  stopped: boolean;
  canWrite: boolean;
  syncPending: boolean;
  syncResult?: SyncResult;
  onSync: () => void;
  children?: ReactNode;
}

export function DiscoveredSource({
  source,
  stopped,
  canWrite,
  syncPending,
  syncResult,
  onSync,
  children,
}: DiscoveredSourceProps) {
  const { t } = useTranslation();
  const sourceName = useSourceName();
  const localTime = (val: string) => t("format.timestamp", { val });
  return (
    <div className="flex flex-wrap items-center gap-3 break-all">
      <strong>{sourceName(source)}</strong>
      <span>{source.scope}</span>
      {source.stale && <span>{t(`agents.discovery.stale.${source.stale}`)}</span>}
      {source.error && <span>{t(`agents.discovery.failure.${source.error}`)}</span>}
      {source.scanning && <span>{t("agents.discovery.scanning")}</span>}
      {source.successful_finish && (
        <span>{t("agents.discovery.lastSuccess", { time: localTime(source.successful_finish) })}</span>
      )}
      {source.retry_after && <span>{t("agents.discovery.retry", { time: localTime(source.retry_after) })}</span>}
      {syncResult && (
        <span role="status">
          {"eligible" in syncResult
            ? t("agents.discovery.queued", { time: localTime(syncResult.eligible) })
            : t(`agents.discovery.errors.${syncResult.refused}`)}
        </span>
      )}
      {canWrite && source.state === "active" && (
        <Button
          className="data-disabled:cursor-not-allowed data-disabled:opacity-50"
          aria-label={`${t("agents.discovery.sync")} ${source.name}`}
          disabled={syncPending || stopped}
          focusableWhenDisabled
          onClick={onSync}
        >
          {t("agents.discovery.sync")}
        </Button>
      )}
      {children}
    </div>
  );
}
