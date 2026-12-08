"use client";

import { createContext, Fragment, useContext, useState, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import {
  Activity,
  Bell,
  BookOpen,
  Bot,
  CalendarDays,
  ChartNoAxesColumn,
  CodeXml,
  Database,
  FlaskConical,
  Layers,
  Lightbulb,
  Radio,
  House,
  Plug,
  Settings,
  Settings2,
  Sparkles,
} from "lucide-react";
import { z } from "zod";
import { navMenuButtonClassName, navMenuClassName } from "@/components/shared/sidebarStyles";
import {
  Combobox,
  ComboboxContent,
  ComboboxInput,
  ComboboxItem,
  ComboboxList,
  ComboboxTrigger,
} from "@/components/ui/combobox";
import { SidebarMenu, SidebarMenuButton, SidebarMenuItem, useSidebar } from "@/components/ui/sidebar";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/cva.config";

export const LENS_FRAME_CHANNEL = "litellm-lens:v1";

const option = z.object({ value: z.string(), label: z.string() });
const workspaceViewAction = z.enum(["developer", "company", "settings"]);
const workspaceView = z.object({
  current: z.enum(["developer", "company"]).nullable(),
  options: z.array(option.extend({ value: workspaceViewAction })),
});
const tabFields = {
  status: z.string().optional(),
  disabledReason: z.string().optional(),
  group: z.string().optional(),
  badge: z.string().optional(),
  badgeLabel: z.string().optional(),
};
const navigationFields = {
  activeTab: z.string(),
  tabs: z.array(option.extend(tabFields)),
  currentAgent: z.string().nullable(),
  agents: z.array(option),
  agentLabel: z.string(),
  bookCallLabel: z.string(),
  workspaceView: workspaceView.optional(),
};
const model = z.object(navigationFields);

export const lensFrameMessage = z.discriminatedUnion("type", [
  z.object({ channel: z.literal(LENS_FRAME_CHANNEL), type: z.literal("location"), search: z.string() }),
  z.object({ channel: z.literal(LENS_FRAME_CHANNEL), type: z.literal("ready") }),
  z.object({ channel: z.literal(LENS_FRAME_CHANNEL), type: z.literal("auth-ready") }),
  z.object({ channel: z.literal(LENS_FRAME_CHANNEL), type: z.literal("navigation"), navigation: model }),
]);

type ViewSelection = z.infer<typeof workspaceViewAction>;
type Selection = { type: "tab" | "agent"; value: string } | { type: "workspace-view"; value: ViewSelection };
type Navigation = {
  model: z.infer<typeof model>;
  select: (selection: Selection) => void;
};

const NavigationState = createContext<Navigation | null>(null);
const SetNavigation = createContext<(navigation: Navigation | null) => void>(() => {});

export function GatewayLensNavigationProvider({ children }: { children: ReactNode }) {
  const [navigation, setNavigation] = useState<Navigation | null>(null);
  return (
    <SetNavigation.Provider value={setNavigation}>
      <NavigationState.Provider value={navigation}>{children}</NavigationState.Provider>
    </SetNavigation.Provider>
  );
}

export function useSetLensNavigation() {
  return useContext(SetNavigation);
}

const tabIcons = new Map([
  ["overview", House],
  ["work", Layers],
  ["insights", ChartNoAxesColumn],
  ["opportunities", Lightbulb],
  ["signals", Radio],
  ["home", House],
  ["agents", Bot],
  ["traces", Activity],
  ["alerts", Bell],
  ["profiles", ChartNoAxesColumn],
  ["findings", Sparkles],
  ["datasets", Database],
  ["evals", FlaskConical],
  ["optimizations", ChartNoAxesColumn],
  ["settings", Settings],
  ["connectors", Plug],
]);

const viewIcons = { developer: CodeXml, company: ChartNoAxesColumn, settings: Settings2 };

function GatewayWorkspaceView({
  view,
  collapsed,
  onChange,
}: {
  view: z.infer<typeof workspaceView>;
  collapsed: boolean;
  onChange: (value: ViewSelection) => void;
}) {
  const { t } = useTranslation();
  return (
    <div
      role="group"
      aria-label={t("lensWorkspace.viewSwitcher")}
      className={cn(
        "grid w-full shrink-0 rounded-lg border border-sidebar-border bg-muted/70 p-0.5",
        !collapsed && view.current !== null && "grid-cols-[2fr_3fr]",
      )}
    >
      {view.options.map(({ value, label }) => {
        const Icon = viewIcons[value];
        return (
          <Button
            key={value}
            variant="ghost"
            size="sm"
            className="h-8 min-w-0 whitespace-nowrap px-1 text-xs text-muted-foreground aria-pressed:bg-background aria-pressed:text-foreground aria-pressed:shadow-sm dark:aria-pressed:bg-background"
            aria-pressed={view.current === null ? undefined : view.current === value}
            title={collapsed ? label : undefined}
            onClick={() => {
              if (view.current !== value) onChange(value);
            }}
          >
            {collapsed && <Icon aria-hidden />}
            <span className={collapsed ? "sr-only" : undefined}>{label}</span>
          </Button>
        );
      })}
    </div>
  );
}

export function GatewayLensNavigation({ collapsed }: { collapsed: boolean }) {
  const navigation = useContext(NavigationState);
  const { setOpenMobile } = useSidebar();
  const { t } = useTranslation();
  if (!navigation) return null;
  const { activeTab, tabs, agents, currentAgent, agentLabel, bookCallLabel, workspaceView } = navigation.model;
  const selectedAgent =
    currentAgent === null
      ? null
      : agents.find(({ value }) => value === currentAgent) ?? { value: currentAgent, label: currentAgent };
  const select = (selection: Selection) => {
    navigation.select(selection);
    setOpenMobile(false);
  };
  const menuClassName = collapsed ? navMenuClassName : undefined;
  const buttonClassName = collapsed ? navMenuButtonClassName : undefined;
  return (
    <nav aria-label={t("lensWorkspace.frameTitle")} className={cn("flex flex-col px-3 pb-3", menuClassName ?? "gap-2")}>
      {workspaceView && (
        <GatewayWorkspaceView
          view={workspaceView}
          collapsed={collapsed}
          onChange={(value) => select({ type: "workspace-view", value })}
        />
      )}
      <SidebarMenu className={menuClassName}>
        {!collapsed && selectedAgent !== null && (
          <SidebarMenuItem>
            <Combobox
              items={agents}
              value={selectedAgent}
              isItemEqualToValue={(item, selected) => item.value === selected.value}
              itemToStringLabel={(item) => item.label}
              onValueChange={(item) => {
                if (item) select({ type: "agent", value: item.value });
              }}
            >
              <ComboboxTrigger aria-label={`${agentLabel}: ${selectedAgent.label}`} render={<SidebarMenuButton />}>
                <Bot aria-hidden />
                <span className="min-w-0 flex-1 truncate">{selectedAgent.label}</span>
              </ComboboxTrigger>
              <ComboboxContent>
                <ComboboxInput aria-label={agentLabel} showTrigger={false} />
                <ComboboxList>
                  {(item: (typeof agents)[number]) => (
                    <ComboboxItem key={item.value} value={item}>
                      {item.label}
                    </ComboboxItem>
                  )}
                </ComboboxList>
              </ComboboxContent>
            </Combobox>
          </SidebarMenuItem>
        )}
        {tabs.map(({ value, label, status, group, badge, badgeLabel, disabledReason }, index) => {
          const Icon = tabIcons.get(value) ?? Activity;
          const description = disabledReason || [badgeLabel, status].filter(Boolean).join(". ") || undefined;
          return (
            <Fragment key={value}>
              {group && group !== tabs[index - 1]?.group && (
                <li
                  className={cn(
                    "px-2 pb-1 pt-3 text-xs font-medium text-muted-foreground",
                    collapsed && "mx-2 my-2 border-t border-sidebar-border p-0",
                  )}
                >
                  <span className={collapsed ? "sr-only" : undefined}>{group}</span>
                </li>
              )}
              <SidebarMenuItem>
                <SidebarMenuButton
                  isActive={value === activeTab}
                  aria-current={value === activeTab ? "page" : undefined}
                  aria-description={description}
                  title={description}
                  aria-disabled={disabledReason ? true : undefined}
                  tooltip={disabledReason ? { children: disabledReason, hidden: false } : label}
                  className={cn(
                    buttonClassName,
                    disabledReason && "aria-disabled:pointer-events-auto cursor-default hover:bg-transparent",
                  )}
                  onClick={() => {
                    if (!disabledReason) select({ type: "tab", value });
                  }}
                >
                  <Icon aria-hidden />
                  <span className={collapsed ? "sr-only" : undefined}>{label}</span>
                  {badge && (
                    <span
                      aria-hidden
                      className={cn(
                        "inline-flex min-w-5 items-center justify-center rounded-full bg-primary/15 px-1 text-xs font-semibold tabular-nums text-primary",
                        collapsed ? "absolute right-0 top-0 h-4" : "ml-auto h-5",
                      )}
                    >
                      {badge}
                    </span>
                  )}
                </SidebarMenuButton>
              </SidebarMenuItem>
            </Fragment>
          );
        })}
      </SidebarMenu>
      <SidebarMenu className={menuClassName}>
        <SidebarMenuItem>
          <SidebarMenuButton
            tooltip={t("lensWorkspace.docs")}
            className={buttonClassName}
            render={<a href="https://docs.litellm.ai/docs/proxy/lens" target="_blank" rel="noreferrer" />}
          >
            <BookOpen aria-hidden />
            <span className={collapsed ? "sr-only" : undefined}>{t("lensWorkspace.docs")}</span>
          </SidebarMenuButton>
        </SidebarMenuItem>
        <SidebarMenuItem>
          <SidebarMenuButton
            tooltip={bookCallLabel}
            className={buttonClassName}
            render={
              <a
                href="https://calendly.com/d/dtr8-nnr-3yy/litellm-product-team-feedback"
                target="_blank"
                rel="noreferrer"
              />
            }
          >
            <CalendarDays aria-hidden />
            <span className={collapsed ? "sr-only" : undefined}>{bookCallLabel}</span>
          </SidebarMenuButton>
        </SidebarMenuItem>
      </SidebarMenu>
    </nav>
  );
}
