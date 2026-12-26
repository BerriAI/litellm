"use client";

import { useTranslation } from "react-i18next";

import { Page, PageTabs, PageTabsContent, PageTabsList, PageTabsTrigger } from "@/components/shared/Page";
import { PageHeader, PageHeaderDescription, PageHeaderTitle } from "@/components/shared/PageHeader";
import { useUrlTab } from "@/hooks/useUrlTab";
import { productNames } from "@/i18n/untranslated/productNames";
import DevelopersTab from "./DevelopersTab";
import RolloutTab from "./RolloutTab";
import SpendByTeamTab from "./SpendByTeamTab";

const TABS = ["rollout", "developers", "spend"] as const;

export default function VSCodeCopilotView() {
  const { t } = useTranslation();
  const [tab, setTab] = useUrlTab(TABS, "rollout");

  return (
    <Page>
      <PageHeader>
        <PageHeaderTitle>{productNames.vscodeCopilot}</PageHeaderTitle>
        <PageHeaderDescription>{t("vscodeCopilot.description")}</PageHeaderDescription>
      </PageHeader>
      <PageTabs value={tab} onValueChange={(next) => setTab(TABS.find((value) => value === next) ?? "rollout")}>
        <PageTabsList>
          {TABS.map((value) => (
            <PageTabsTrigger key={value} value={value}>
              {t(`vscodeCopilot.tabs.${value}`)}
            </PageTabsTrigger>
          ))}
        </PageTabsList>
        <PageTabsContent value="rollout">
          <RolloutTab />
        </PageTabsContent>
        <PageTabsContent value="developers">
          <DevelopersTab onSeeSpend={() => setTab("spend")} />
        </PageTabsContent>
        <PageTabsContent value="spend">
          <SpendByTeamTab />
        </PageTabsContent>
      </PageTabs>
    </Page>
  );
}
