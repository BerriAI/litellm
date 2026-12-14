"use client";

import { useTranslation } from "react-i18next";

import { Tabs, TabsContent } from "@/components/ui/tabs";
import { TooltipProvider } from "@/components/ui/tooltip";
import { ThemeProvider } from "@/contexts/ThemeContext";

import { HubHeader, type HubStatus } from "./HubHeader";
import { CatalogNavbar } from "./CatalogNavbar";
import { HubNotEnabled } from "./HubEmpty";
import { ModelsPane } from "./ModelsPane";
import { AgentsPane, McpPane, SkillsPane } from "./ResourcePanes";
import { type HubData, useHubData } from "./useHubData";
import { type HubTab, useHubUrlState } from "./useHubUrlState";
import { usePublicHubSettings } from "./usePublicHubSettings";
import { catalogTypography } from "./fonts";

const hubStatus = (hub: HubData, tab: HubTab, showAgentsAndMcp = false): HubStatus => {
  if (tab === "agents" || tab === "mcp") {
    if (hub[tab].isPending) return "loading";
    return hub[tab].isError ? "degraded" : "operational";
  }
  if (!showAgentsAndMcp && hub.models.error && hub.skills.isError) return "unavailable";
  if (hub.models.isLoading || hub.skills.isPending) return "loading";
  return hub.models.error || hub.skills.isError ? "degraded" : "operational";
};

function PublicAiHubContent() {
  const { t } = useTranslation();
  const showAgentsAndMcp = usePublicHubSettings();
  const { tabs, tab, setTab, open, setOpen } = useHubUrlState(showAgentsAndMcp);
  const hub = useHubData(tab);
  const status = hubStatus(hub, tab, showAgentsAndMcp);
  const paneProps = { selected: open, onSelect: setOpen };
  return (
    <Tabs
      value={tab}
      onValueChange={(next) => setTab(next as HubTab)}
      className={`${catalogTypography} min-h-dvh gap-0 bg-background`}
    >
      <CatalogNavbar
        tabs={tabs}
        title={hub.info.data?.docs_title || t("publicModelHub.header.title")}
        search={hub.models.searchValue}
        onSearchChange={(value) => {
          if (tab !== "models") setTab("models");
          hub.models.onSearchChange(value);
        }}
      />
      <main className="mx-auto w-full max-w-(--page-width) px-(--page-gutter) pb-12 max-[760px]:pb-7">
        <HubHeader info={hub.info.data} status={status} tab={tab} />
        {status === "unavailable" ? (
          <HubNotEnabled />
        ) : (
          <>
            <TabsContent value="models">
              <ModelsPane hub={hub} {...paneProps} />
            </TabsContent>
            <TabsContent value="skills">
              <SkillsPane query={hub.skills} {...paneProps} />
            </TabsContent>
            {showAgentsAndMcp && (
              <>
                <TabsContent value="agents">
                  <AgentsPane query={hub.agents} {...paneProps} />
                </TabsContent>
                <TabsContent value="mcp">
                  <McpPane query={hub.mcp} {...paneProps} />
                </TabsContent>
              </>
            )}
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
