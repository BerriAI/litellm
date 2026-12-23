"use client";

import { useTranslation } from "react-i18next";

import { Spinner } from "@/components/ui/spinner";
import { Tabs, TabsContent } from "@/components/ui/tabs";
import { TooltipProvider } from "@/components/ui/tooltip";
import { ThemeProvider } from "@/contexts/ThemeContext";

import { HubHeader, type HubStatus } from "./HubHeader";
import { CatalogNavbar } from "./CatalogNavbar";
import { HubNotEnabled, LoadFailed } from "./HubEmpty";
import { ModelsPane } from "./ModelsPane";
import { AgentsPane, McpPane, SkillsPane } from "./ResourcePanes";
import { type HubData, useHubData } from "./useHubData";
import { type HubTab, useHubUrlState } from "./useHubUrlState";
import { usePublicHubSettings } from "./usePublicHubSettings";
import { catalogTypography } from "./fonts";

const hubStatus = (hub: HubData, showAgentsAndMcp: boolean): HubStatus => {
  if (!showAgentsAndMcp && hub.models.error && hub.skills.isError) return "unavailable";
  if (hub.models.isLoading || hub.skills.isPending) return "loading";
  return hub.models.error || hub.skills.isError ? "degraded" : "operational";
};

function PublicAiHubContent() {
  const { t } = useTranslation();
  const settings = usePublicHubSettings();
  const { tabs, tab, setTab, pendingTab, open, openId, setOpen } = useHubUrlState(settings.showAgentsAndMcp);
  const hub = useHubData(settings.showAgentsAndMcp ? tab : undefined);
  const status = pendingTab ? "loading" : hubStatus(hub, settings.showAgentsAndMcp === true);
  const paneProps = { selected: open, onSelect: setOpen };
  return (
    <Tabs
      value={tab}
      onValueChange={(next) => setTab(next as HubTab)}
      className={`${catalogTypography} min-h-dvh gap-0 bg-background`}
    >
      <CatalogNavbar
        title={hub.info.data?.docs_title || t("publicModelHub.header.title")}
        search={hub.models.searchValue}
        onSearchChange={(value) => {
          if (tab !== "models") setTab("models");
          hub.models.onSearchChange(value);
        }}
        tabs={tabs}
      />
      <main className="mx-auto w-full max-w-(--page-width) px-(--page-gutter) pb-12 max-[760px]:pb-7">
        <HubHeader info={hub.info.data} status={status} tab={tab} />
        {pendingTab &&
          (settings.isLoadingError ? (
            <LoadFailed noun={t(`publicModelHub.${pendingTab}Pane.noun`)} onRetry={() => void settings.refetch()} />
          ) : (
            <div role="status" className="flex items-center justify-center gap-2 py-12 text-sm text-muted-foreground">
              <Spinner aria-hidden />
              {t(`aiHub.publicModelHub.${pendingTab}.loading`)}
            </div>
          ))}
        {status === "unavailable" ? (
          <HubNotEnabled />
        ) : (
          <>
            <TabsContent value="models">
              <ModelsPane hub={hub} {...paneProps} />
            </TabsContent>
            {settings.showAgentsAndMcp && (
              <>
                <TabsContent value="agents">
                  <AgentsPane query={hub.agents} {...paneProps} selectedId={openId} />
                </TabsContent>
                <TabsContent value="mcp">
                  <McpPane query={hub.mcp} {...paneProps} selectedId={openId} />
                </TabsContent>
              </>
            )}
            <TabsContent value="skills">
              <SkillsPane query={hub.skills} {...paneProps} />
            </TabsContent>
          </>
        )}
      </main>
    </Tabs>
  );
}

export default function PublicAiHub({ accessToken }: { accessToken: string | null }) {
  return (
    <ThemeProvider accessToken={accessToken}>
      <TooltipProvider>
        <PublicAiHubContent />
      </TooltipProvider>
    </ThemeProvider>
  );
}
