import { useState } from "react";
import { useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import { DiscoveredSource, useSourceName } from "./DiscoveredSource";
import { DiscoveredTable } from "./DiscoveredTable";
import { DeploymentSwitch, SourceSwitch } from "./ScanControls";
import { useDiscovery, type InventoryPage } from "./useDiscovery";

const isEmpty = (page?: InventoryPage) => page?.rows.length === 0 && page.covered === page.configured;

function PreviousResults({ page }: { page: InventoryPage }) {
  const { t } = useTranslation();
  const sourceName = useSourceName();
  return (
    <p role="status" className="[overflow-wrap:anywhere]">
      {t("agents.discovery.previous", {
        source: sourceName(page.sources.find((s) => s.source_id === page.source)) ?? t("agents.discovery.all"),
        state: t(page.state === "listed" ? "agents.discovery.listed" : "agents.discovery.missing"),
      })}
    </p>
  );
}

export function DiscoveredAgents({ token, canWrite }: { token: string; canWrite: boolean }) {
  const { t } = useTranslation();
  const sourceName = useSourceName();
  const discovery = useDiscovery(token);
  const { source, state, cursor, page, previous, notice } = discovery;
  const [selection, setSelection] = useState("");

  function startOver(filter?: Parameters<typeof discovery.startOver>[0]) {
    discovery.startOver(filter);
    setSelection("");
  }

  function nextPage() {
    discovery.nextPage();
    setSelection("");
  }

  function coverage() {
    if (!page || previous) return t("agents.discovery.loading");
    if (!page.covered && page.configured) {
      return t(page.rows.length ? "agents.discovery.staleInventory" : "agents.discovery.noFreshResults");
    }
    return t(state === "listed" ? "agents.discovery.coverage" : "agents.discovery.missingCoverage", {
      count: page.count,
      covered: page.covered,
      total: page.configured,
    });
  }

  function sourceOptions() {
    const missingSource = source && !page?.sources.some((s) => s.source_id === source);
    return (
      <>
        <option value="">{t("agents.discovery.all")}</option>
        {missingSource && <option value={source}>{source}</option>}
        {page?.sources.map((s) => (
          <option value={s.source_id} key={s.source_id}>
            {sourceName(s)}
          </option>
        ))}
      </>
    );
  }

  if (discovery.revoked) return <p role="alert">{t("agents.discovery.revoked")}</p>;
  const showPagination = page && (page.next || cursor);
  const controls = { token, onChanged: discovery.changed, onAccessLost: discovery.accessLost };
  return (
    <section className="space-y-4">
      <div className="flex flex-wrap gap-3">
        <select
          className="min-w-0 max-w-full"
          aria-label={t("agents.discovery.source")}
          value={source}
          onChange={(event) => startOver({ agentSource: event.target.value })}
        >
          {sourceOptions()}
        </select>
        <select
          aria-label={t("agents.discovery.status")}
          value={state}
          onChange={(event) => startOver({ agentState: event.target.value === "missing" ? "missing" : "listed" })}
        >
          <option value="listed">{t("agents.discovery.listed")}</option>
          <option value="missing">{t("agents.discovery.missing")}</option>
        </select>
        <Button variant="outline" onClick={() => startOver()}>
          {t("agents.discovery.refresh")}
        </Button>
        {canWrite && page && <DeploymentSwitch stopped={page.stopped} {...controls} />}
      </div>
      <p role="status">{notice ? t(`agents.discovery.errors.${notice}`) : coverage()}</p>
      {page?.sources
        .filter((s) => !source || source === s.source_id)
        .map((s) => (
          <DiscoveredSource
            key={s.source_id}
            source={s}
            stopped={page.stopped}
            canWrite={canWrite}
            syncPending={discovery.syncPending(s.source_id)}
            syncResult={discovery.syncResult(s.source_id)}
            onSync={() => void discovery.sync(s.source_id)}
          >
            {canWrite && <SourceSwitch source={s} {...controls} />}
          </DiscoveredSource>
        ))}
      {previous && <PreviousResults page={previous} />}
      {page && (
        <DiscoveredTable
          rows={page.rows}
          sources={page.sources}
          conflicted={discovery.conflicted}
          selection={selection}
          onSelect={setSelection}
        />
      )}
      {!previous && isEmpty(page) && <p>{t("agents.discovery.empty")}</p>}
      {showPagination && (
        <Button
          className="data-disabled:cursor-not-allowed data-disabled:opacity-50"
          disabled={discovery.restartRequired || discovery.advancing || !page.next}
          focusableWhenDisabled
          onClick={nextPage}
        >
          {t("agents.discovery.next")}
        </Button>
      )}
    </section>
  );
}
