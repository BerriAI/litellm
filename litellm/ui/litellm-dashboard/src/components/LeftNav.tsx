import { SidebarBrand } from "@/components/shared/SidebarBrand";
import { GatewayLensNavigation } from "@/components/lens/GatewayLensNavigation";
import { canViewProjectsPage, projectReaderRoles } from "@/app/(dashboard)/hooks/projects/projectAccess";
import { useTeams } from "@/app/(dashboard)/hooks/teams/useTeams";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import useIsOrgAdmin from "@/app/(dashboard)/hooks/useIsOrgAdmin";
import { useLogout } from "@/app/(dashboard)/hooks/useLogout";
import { useTerminology } from "@/contexts/TerminologyContext";
import { ScrollArea } from "@/components/ui/scroll-area";
import {
  Sidebar,
  SidebarContent,
  SidebarFooter,
  SidebarGroup,
  SidebarGroupLabel,
  SidebarMenu,
  SidebarMenuButton,
  SidebarMenuItem,
  SidebarMenuSub,
  SidebarMenuSubButton,
  SidebarMenuSubItem,
  SidebarSeparator,
  useSidebar,
} from "@/components/ui/sidebar";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import {
  navMenuButtonClassName,
  navMenuClassName,
  navMenuSubButtonClassName,
  navMenuSubClassName,
  shellSidebarClassName,
} from "@/components/shared/sidebarStyles";
import {
  Activity,
  Aperture,
  BarChart3,
  Bell,
  Blocks,
  Bot,
  AppWindow,
  Building2,
  Boxes,
  ChevronRight,
  Database,
  ExternalLink,
  FileText,
  FlaskConical,
  Folder,
  HeartPulse,
  House,
  KeyRound,
  LayoutGrid,
  Layers,
  Network,
  Palette,
  PiggyBank,
  PlayCircle,
  Route,
  ScrollText,
  Search,
  Server,
  Settings as SettingsIcon,
  Shield,
  ShieldCheck,
  Tags,
  Terminal,
  User,
  Users,
  FileCode2,
  Wallet,
  Wrench,
  Workflow,
} from "lucide-react";
import Link from "next/link";
import ViewSwitcher from "@/components/Navbar/ViewSwitcher";
import { usePluginMode } from "@/contexts/PluginModeContext";
import { AriaSidebarLink } from "@/components/liteadmin/LiteAdmin";
import { usePathname } from "next/navigation";
import { type MouseEvent, useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { productNames } from "@/i18n/untranslated/productNames";
import type { ParseKeys } from "i18next";
import i18n from "@/i18n/i18n";
import { cn } from "@/lib/cva.config";
import { rolesWithCapability } from "../utils/capabilities";
import {
  all_admin_roles,
  formatUserRole,
  internalUserRoles,
  isAdminRole,
  isProxyAdminRole,
  isUserTeamAdminForAnyTeam,
  rolesAllowedToViewWriteScopedPages,
  rolesWithWriteAccess,
  proxyAdminTierRoles,
} from "../utils/roles";
import { useGrantedApps } from "@/app/(dashboard)/apps/_components/useGrantedApps";
import { useLensService } from "@/components/lens/useLensService";
import type { MenuVisibilityContext } from "@/components/menuVisibilityContext";

export type { MenuVisibilityContext };
import BetaBadge from "./BetaBadge";
import NewBadge from "./NewBadge";
import SidebarAccountMenu from "./SidebarAccountMenu/SidebarAccountMenu";
import SidebarUsageCard from "./SidebarUsageCard";
import { routeSegmentForPathname, uiHref } from "@/utils/uiHref";

const ICON = { strokeWidth: 1.75 } as const;

interface SidebarProps {
  enabledPagesInternalUsers?: string[] | null;
  disableAgentsForInternalUsers?: boolean;
  allowAgentsForTeamAdmins?: boolean;
  disableVectorStoresForInternalUsers?: boolean;
  allowVectorStoresForTeamAdmins?: boolean;
}

export interface MenuItem {
  key: string;
  page: string;
  route?: string;
  label: React.ReactNode;
  untranslatedLabel?: string;
  badge?: React.ReactNode;
  roles?: string[];
  children?: MenuItem[];
  icon?: React.ReactNode;
  external_url?: string;
}

export interface MenuGroup {
  groupLabel: string;
  items: MenuItem[];
  roles?: string[];
}

const adminPageVisibility = (item: MenuItem, context: MenuVisibilityContext, isAdmin: boolean): boolean | null => {
  if (item.key !== "organizations" && item.key !== "users") return null;
  const hasRoleAccess = !item.roles || item.roles.includes(context.userRole) || context.isOrgAdmin;
  if (!hasRoleAccess) return false;
  if (!isAdmin && context.enabledPagesInternalUsers != null) {
    return context.enabledPagesInternalUsers.includes(item.page);
  }
  return true;
};

const projectPageIsVisible = (item: MenuItem, context: MenuVisibilityContext): boolean => {
  if (item.key !== "projects") return true;
  return canViewProjectsPage({
    userRole: context.userRole,
    isOrgAdmin: context.isOrgAdmin,
    isTeamAdmin: context.isTeamAdmin,
  });
};

const pageIsDisabledForInternalUsers = (
  item: MenuItem,
  pageKey: "agents" | "vector-stores",
  isAdmin: boolean,
  context: MenuVisibilityContext,
): boolean => {
  const isDisabled =
    pageKey === "agents" ? context.disableAgentsForInternalUsers : context.disableVectorStoresForInternalUsers;
  const allowedForTeamAdmins =
    pageKey === "agents" ? context.allowAgentsForTeamAdmins : context.allowVectorStoresForTeamAdmins;
  if (item.key !== pageKey || isAdmin || !isDisabled) return false;
  return !(allowedForTeamAdmins && context.isTeamAdmin);
};

const pageIsEnabledForInternalUser = (item: MenuItem, context: MenuVisibilityContext): boolean => {
  const enabledPages = context.enabledPagesInternalUsers;
  if (enabledPages == null) return true;
  if (item.children?.some((child) => enabledPages.includes(child.page))) return true;
  return enabledPages.includes(item.page);
};

const CUSTOMER_PORTAL_ADMIN_KEYS: ReadonlySet<string> = new Set([
  "customers",
  "apps",
  "app-groups",
  "customer-access",
  "customer-settings",
]);

const menuItemIsVisible = (item: MenuItem, context: MenuVisibilityContext, isAdmin: boolean): boolean => {
  if (item.children && item.children.length === 0) return false;
  if (item.key === "apps" && context.hasAppGrant) return true;
  if (item.key === "lens-settings-personal" && !context.lensConnected) return false;
  if (context.isViewOnly && CUSTOMER_PORTAL_ADMIN_KEYS.has(item.key)) return false;
  if (item.key === "llm-playground" && context.isViewOnly) return false;
  const adminVisibility = adminPageVisibility(item, context, isAdmin);
  if (adminVisibility !== null) return adminVisibility;
  if (!projectPageIsVisible(item, context)) return false;
  if (pageIsDisabledForInternalUsers(item, "agents", isAdmin, context)) return false;
  if (pageIsDisabledForInternalUsers(item, "vector-stores", isAdmin, context)) return false;
  if (item.roles && !item.roles.includes(context.userRole)) return false;
  if (!isAdmin && context.enabledPagesInternalUsers != null) return pageIsEnabledForInternalUser(item, context);
  return true;
};

export const visibleMenuGroups = (groups: readonly MenuGroup[], context: MenuVisibilityContext): MenuGroup[] => {
  const isAdmin = isAdminRole(context.userRole);
  const filterItems = (items: MenuItem[]): MenuItem[] =>
    items
      .map((item) => ({ ...item, children: item.children ? filterItems(item.children) : undefined }))
      .filter((item) => menuItemIsVisible(item, context, isAdmin));

  return groups
    .filter((group) => !group.roles || group.roles.includes(context.userRole))
    .map((group) => ({ groupLabel: group.groupLabel, items: filterItems(group.items) }))
    .filter((group) => group.items.length > 0);
};

// Menu groups organized by category - defined outside component for export.
// Shape (key/page/label/roles/children) is consumed by page_utils.ts; only the
// icons changed to lucide as part of the sidebar redesign.
const customerPortalGroups: MenuGroup[] = [
  {
    groupLabel: "CUSTOMER MANAGEMENT",
    items: [
      {
        key: "customers",
        page: "customers",
        label: "shell.nav.items.customers",
        icon: <Building2 {...ICON} />,
        roles: all_admin_roles.filter(isProxyAdminRole),
      },
      {
        key: "apps",
        page: "apps",
        label: "apps.title",
        icon: <AppWindow {...ICON} />,
        roles: all_admin_roles.filter(isProxyAdminRole),
      },
      {
        key: "app-groups",
        page: "app-groups",
        label: "apps.groups.title",
        icon: <Layers {...ICON} />,
        roles: all_admin_roles.filter(isProxyAdminRole),
      },
      {
        key: "customer-access",
        page: "customers/access",
        label: "apps.internalAccess.title",
        icon: <ShieldCheck {...ICON} />,
        roles: all_admin_roles.filter(isProxyAdminRole),
      },
      {
        key: "customer-settings",
        page: "customers/settings",
        label: "customerPortal.budgetGroups.title",
        icon: <SettingsIcon {...ICON} />,
        roles: all_admin_roles.filter(isProxyAdminRole),
      },
    ],
  },
];

const menuGroups: MenuGroup[] = [
  {
    groupLabel: "AI GATEWAY",
    items: [
      { key: "home", page: "home", label: "shell.nav.items.home", icon: <House {...ICON} /> },
      { key: "api-keys", page: "api-keys", label: "shell.nav.items.virtualKeys", icon: <KeyRound {...ICON} /> },
      {
        key: "llm-playground",
        page: "llm-playground",
        route: "playground",
        label: null,
        untranslatedLabel: productNames.playground,
        icon: <PlayCircle {...ICON} />,
        roles: rolesWithWriteAccess,
      },
      {
        key: "models",
        page: "models",
        route: "models-and-endpoints",
        label: "shell.nav.items.modelsAndEndpoints",
        icon: <Network {...ICON} />,
        roles: rolesAllowedToViewWriteScopedPages,
      },
      {
        key: "agentic",
        page: "agentic",
        label: "shell.nav.items.agentic",
        icon: <Bot {...ICON} />,
        children: [
          {
            key: "agents",
            page: "agents",
            label: "shell.nav.items.agents",
            icon: <Bot {...ICON} />,
            roles: rolesAllowedToViewWriteScopedPages,
          },
          {
            key: "workflows",
            page: "workflows",
            label: "shell.nav.items.workflowRuns",
            icon: <Workflow {...ICON} />,
            roles: rolesWithCapability("viewWorkflowRuns"),
          },
          {
            key: "memory",
            page: "memory",
            label: "shell.nav.items.memory",
            icon: <Database {...ICON} />,
            roles: rolesWithCapability("viewMemory"),
          },
        ],
      },
      { key: "mcp-servers", page: "mcp-servers", label: "shell.nav.items.mcpServers", icon: <Server {...ICON} /> },
      { key: "artifacts", page: "artifacts", label: "shell.nav.items.artifacts", icon: <FileCode2 {...ICON} /> },
      {
        key: "skills",
        page: "skills",
        label: "shell.nav.items.skills",
        icon: <Blocks {...ICON} />,
        roles: [...all_admin_roles, ...internalUserRoles, formatUserRole("org_admin")],
      },
      { key: "guardrails", page: "guardrails", label: "shell.nav.items.guardrails", icon: <Shield {...ICON} /> },
      {
        key: "policies",
        page: "policies",
        label: "shell.nav.items.policies",
        icon: <ScrollText {...ICON} />,
        roles: rolesWithCapability("viewPolicies"),
      },
      {
        key: "tools",
        page: "tools",
        label: "shell.nav.items.tools",
        icon: <Wrench {...ICON} />,
        children: [
          {
            key: "search-tools",
            page: "search-tools",
            label: "shell.nav.items.searchTools",
            icon: <Search {...ICON} />,
          },
          {
            key: "vector-stores",
            page: "vector-stores",
            label: "shell.nav.items.vectorStores",
            icon: <Database {...ICON} />,
          },
          {
            key: "tool-policies",
            page: "tool-policies",
            label: "shell.nav.items.toolPolicies",
            icon: <ShieldCheck {...ICON} />,
            roles: rolesWithCapability("viewToolPolicies"),
          },
        ],
      },
    ],
  },
  {
    groupLabel: "OBSERVABILITY",
    items: [
      {
        key: "new_usage",
        page: "new_usage",
        route: "usage",
        icon: <BarChart3 {...ICON} />,
        roles: [...all_admin_roles, ...internalUserRoles],
        label: "shell.nav.items.usage",
      },
      {
        key: "alerts",
        page: "alerts",
        label: "shell.nav.items.alerts",
        icon: <Bell {...ICON} />,
        roles: rolesWithCapability("viewGlobalSpend"),
      },
      {
        key: "cost-optimization",
        page: "cost-optimization",
        icon: <PiggyBank {...ICON} />,
        roles: [...all_admin_roles, ...internalUserRoles],
        label: "shell.nav.items.costOptimization",
      },
      { key: "logs", page: "logs", label: "shell.nav.items.logs", icon: <Activity {...ICON} /> },
      {
        key: "lens",
        page: "lens",
        label: (
          <span className="flex items-center gap-2">
            {productNames.lens} <BetaBadge />
          </span>
        ),
        untranslatedLabel: productNames.lens,
        icon: <Aperture {...ICON} />,
      },
      {
        key: "lens-settings-personal",
        page: "lens-settings",
        label: "shell.nav.items.lensSettings",
        icon: <SettingsIcon {...ICON} />,
        roles: internalUserRoles,
      },
      {
        key: "guardrails-monitor",
        page: "guardrails-monitor",
        label: "shell.nav.items.guardrailsMonitor",
        icon: <HeartPulse {...ICON} />,
        roles: rolesWithCapability("viewGuardrailUsage"),
      },
    ],
  },
  {
    groupLabel: "ACCESS CONTROL",
    items: [
      { key: "teams", page: "teams", label: "shell.nav.items.teams", icon: <Users {...ICON} /> },
      {
        key: "projects",
        page: "projects",
        label: "shell.nav.items.projects",
        icon: <Folder {...ICON} />,
        roles: [...projectReaderRoles],
      },
      {
        key: "users",
        page: "users",
        label: "shell.nav.items.internalUsers",
        icon: <User {...ICON} />,
        roles: all_admin_roles,
      },
      {
        key: "organizations",
        page: "organizations",
        label: "shell.nav.items.organizations",
        icon: <Building2 {...ICON} />,
        roles: all_admin_roles,
      },
      {
        key: "access-groups",
        page: "access-groups",
        label: "shell.nav.items.accessGroups",
        icon: <Boxes {...ICON} />,
        roles: all_admin_roles,
      },
      {
        key: "budgets",
        page: "budgets",
        label: "shell.nav.items.budgets",
        badge: <NewBadge />,
        icon: <Wallet {...ICON} />,
        roles: all_admin_roles,
      },
    ],
  },
  {
    groupLabel: "DEVELOPER TOOLS",
    items: [
      {
        key: "model-hub-table",
        page: "model-hub-table",
        label: "shell.nav.items.aiHub",
        icon: <LayoutGrid {...ICON} />,
      },
      {
        key: "caching",
        page: "caching",
        label: "shell.nav.items.responseCache",
        icon: <Database {...ICON} />,
        roles: all_admin_roles,
      },
      {
        key: "experimental",
        page: "experimental",
        label: "shell.nav.items.experimental",
        icon: <FlaskConical {...ICON} />,
        children: [
          {
            key: "prompts",
            page: "prompts",
            label: "shell.nav.items.prompts",
            icon: <FileText {...ICON} />,
            roles: rolesWithCapability("viewPrompts"),
          },
          {
            key: "transform-request",
            page: "transform-request",
            label: null,
            untranslatedLabel: productNames.apiPlayground,
            icon: <Terminal {...ICON} />,
            roles: [...all_admin_roles, ...internalUserRoles],
          },
          {
            key: "tag-management",
            page: "tag-management",
            label: "shell.nav.items.tagManagement",
            icon: <Tags {...ICON} />,
            roles: all_admin_roles,
          },
        ],
      },
    ],
  },
  {
    groupLabel: "SETTINGS",
    roles: all_admin_roles,
    items: [
      {
        key: "settings",
        page: "settings",
        label: "shell.nav.items.settings",
        icon: <SettingsIcon {...ICON} />,
        roles: all_admin_roles,
        children: [
          {
            key: "router-settings",
            page: "router-settings",
            label: "shell.nav.items.routerSettings",
            icon: <Route {...ICON} />,
            roles: all_admin_roles,
          },
          {
            key: "logging-and-alerts",
            page: "logging-and-alerts",
            label: "shell.nav.items.loggingAndAlerts",
            icon: <Bell {...ICON} />,
            roles: all_admin_roles,
          },
          {
            key: "admin-panel",
            page: "admin-panel",
            label: "shell.nav.items.adminSettings",
            icon: <SettingsIcon {...ICON} />,
            roles: all_admin_roles,
          },
          {
            key: "lens-settings",
            page: "lens-settings",
            label: "shell.nav.items.lensSettings",
            icon: <Aperture {...ICON} />,
            roles: all_admin_roles,
          },
          {
            key: "cost-tracking",
            page: "cost-tracking",
            label: "shell.nav.items.costTracking",
            icon: <BarChart3 {...ICON} />,
            roles: all_admin_roles,
          },
          {
            key: "ui-theme",
            page: "ui-theme",
            label: "shell.nav.items.uiTheme",
            icon: <Palette {...ICON} />,
            roles: all_admin_roles,
          },
          {
            key: "telemetry",
            page: "telemetry",
            label: "shell.nav.items.telemetry",
            icon: <Activity {...ICON} />,
            roles: proxyAdminTierRoles,
          },
        ],
      },
    ],
  },
];

const HOME_ROUTE = "home";
const LENS_ROUTE = "lens";

export const routeOf = (item: MenuItem): string => item.route ?? item.page;

const CUSTOMER_SUBPAGES = ["customers/settings", "customers/access"] as const;

const routeForPathname = (pathname: string): string =>
  CUSTOMER_SUBPAGES.find((page) => pathname.replace(/\/$/, "").endsWith(`/${page}`)) ??
  (routeSegmentForPathname(pathname) || HOME_ROUTE);

const findParentKey = (route: string): string | null =>
  menuGroups.flatMap((g) => g.items).find((item) => item.children?.some((c) => routeOf(c) === route))?.key ?? null;

const findMenuItemKeys = (route: string): readonly string[] => {
  const keys = [...menuGroups, ...customerPortalGroups]
    .flatMap((group) => group.items.flatMap((item) => [item, ...(item.children ?? [])]))
    .filter((item) => routeOf(item) === route)
    .map((item) => item.key);
  return keys.length > 0 ? keys : [HOME_ROUTE];
};

const GROUP_LABELS: Record<string, ParseKeys> = {
  "AI GATEWAY": "shell.nav.groups.aiGateway",
  "CUSTOMER MANAGEMENT": "shell.nav.groups.customerPortal",
  OBSERVABILITY: "shell.nav.groups.observability",
  "ACCESS CONTROL": "shell.nav.groups.accessControl",
  "DEVELOPER TOOLS": "shell.nav.groups.developerTools",
  SETTINGS: "shell.nav.groups.settings",
};

export const groupText = (groupLabel: string): string =>
  Object.hasOwn(GROUP_LABELS, groupLabel) ? i18n.t(GROUP_LABELS[groupLabel]) : groupLabel;

const SECTION_DISPLAY: Record<string, ParseKeys> = {
  "AI GATEWAY": "shell.nav.sections.aiGateway",
  "CUSTOMER MANAGEMENT": "shell.nav.sections.customerPortal",
  OBSERVABILITY: "shell.nav.sections.observability",
  "ACCESS CONTROL": "shell.nav.sections.accessControl",
  "DEVELOPER TOOLS": "shell.nav.sections.developerTools",
  SETTINGS: "shell.nav.sections.settings",
};

export const sectionText = (groupLabel: string): string =>
  Object.hasOwn(SECTION_DISPLAY, groupLabel) ? i18n.t(SECTION_DISPLAY[groupLabel]) : groupLabel;

const prettify = (key: string): string =>
  key
    .split(/[-_]/)
    .map((w) => w.charAt(0).toUpperCase() + w.slice(1))
    .join(" ");

export const labelText = (item: MenuItem): string =>
  item.untranslatedLabel ?? (typeof item.label === "string" ? i18n.t(item.label as ParseKeys) : prettify(item.key));

// Breadcrumb ("Section" / "Page") for the top bar, derived from the same nav config.
export const getBreadcrumb = (pathname: string): { section: string | null; title: string } => {
  const route = routeForPathname(pathname);
  if (route === "aria") return { section: null, title: "Aria Agent" };
  for (const group of [...menuGroups, ...customerPortalGroups]) {
    for (const item of group.items) {
      const section = sectionText(group.groupLabel);
      if (routeOf(item) === route) return { section, title: labelText(item) };
      const child = item.children?.find((c) => routeOf(c) === route);
      if (child) return { section, title: labelText(child) };
    }
  }
  return { section: null, title: prettify(route) };
};

const groupsOpenFor = (route: string) => {
  const parent = findParentKey(route);
  return new Set(parent ? [parent] : []);
};

const Sidebar_: React.FC<SidebarProps> = ({
  enabledPagesInternalUsers,
  disableAgentsForInternalUsers,
  allowAgentsForTeamAdmins,
  disableVectorStoresForInternalUsers,
  allowVectorStoresForTeamAdmins,
}) => {
  const { userId, accessToken, userRole, isViewOnly } = useAuthorized();
  const { mode: pluginMode } = usePluginMode();
  const { t } = useTranslation();
  const term = useTerminology();
  const labelOf = (item: MenuItem) =>
    typeof item.label === "string" || item.label == null ? term(labelText(item)) : item.label;
  const isOrgAdmin = useIsOrgAdmin();
  const { data: teams } = useTeams();
  const logout = useLogout(accessToken);
  const { state, isMobile, setOpen, setOpenMobile } = useSidebar();
  const collapsed = state === "collapsed" && !isMobile;
  const closeMobileSidebarOnLinkClick = (event: MouseEvent) => {
    if (event.target instanceof Element && event.target.closest("a[href]")) setOpenMobile(false);
  };

  const currentRoute = routeForPathname(usePathname());
  const selectedKeys = currentRoute === "aria" ? [] : findMenuItemKeys(currentRoute);
  const inLensWorkspace = currentRoute === LENS_ROUTE;

  const [openGroups, setOpenGroups] = useState<Set<string>>(() => groupsOpenFor(currentRoute));

  // Keep the active page's parent group expanded as the user navigates, using the
  // "adjust state during render" pattern rather than an effect (avoids a
  // setState-in-effect render cascade).
  const [prevRoute, setPrevRoute] = useState(currentRoute);
  if (currentRoute !== prevRoute) {
    setPrevRoute(currentRoute);
    const parent = findParentKey(currentRoute);
    if (parent && !openGroups.has(parent)) {
      setOpenGroups((prev) => new Set(prev).add(parent));
    }
  }

  const isTeamAdmin = useMemo(() => isUserTeamAdminForAnyTeam(teams ?? null, userId ?? ""), [teams, userId]);
  const { hasGrant: hasAppGrant } = useGrantedApps();
  const { data: lensService } = useLensService(!isAdminRole(userRole));
  const lensConnected = lensService?.connected === true;

  const visibleGroups = useMemo(() => {
    const context: MenuVisibilityContext = {
      userRole,
      isViewOnly,
      isOrgAdmin,
      isTeamAdmin,
      hasAppGrant,
      lensConnected,
      enabledPagesInternalUsers,
      disableAgentsForInternalUsers,
      allowAgentsForTeamAdmins,
      disableVectorStoresForInternalUsers,
      allowVectorStoresForTeamAdmins,
    };
    return visibleMenuGroups(pluginMode === "customer-portal" ? customerPortalGroups : menuGroups, context);
  }, [
    pluginMode,
    lensConnected,
    allowAgentsForTeamAdmins,
    allowVectorStoresForTeamAdmins,
    disableAgentsForInternalUsers,
    disableVectorStoresForInternalUsers,
    enabledPagesInternalUsers,
    hasAppGrant,
    isOrgAdmin,
    isTeamAdmin,
    isViewOnly,
    userRole,
  ]);

  const setGroupOpen = (key: string, open: boolean) => {
    if (collapsed) {
      setOpen(true);
      setOpenGroups((prev) => new Set(prev).add(key));
      return;
    }
    setOpenGroups((prev) => {
      const next = new Set(prev);
      if (open) next.add(key);
      else next.delete(key);
      return next;
    });
  };

  const leafLink = (item: MenuItem) =>
    item.external_url ? (
      <a href={item.external_url} target="_blank" rel="noopener noreferrer" />
    ) : (
      <Link href={uiHref(routeOf(item))} />
    );

  const leafContent = (item: MenuItem) => (
    <>
      {item.icon}
      <span className="flex-1 truncate group-data-[collapsible=icon]:hidden">{labelOf(item)}</span>
      {item.badge && (
        <span className="shrink-0 group-data-[collapsible=icon]:hidden">{item.badge}</span>
      )}
      {item.external_url && (
        <ExternalLink className="size-3.5 shrink-0 opacity-70 group-data-[collapsible=icon]:hidden" />
      )}
    </>
  );

  const renderItem = (item: MenuItem) => {
    const active = selectedKeys.includes(item.key);
    const title = collapsed ? term(labelText(item)) : undefined;
    if (!item.children?.length) {
      return (
        <SidebarMenuItem key={item.key}>
          <SidebarMenuButton isActive={active} title={title} className={navMenuButtonClassName} render={leafLink(item)}>
            {leafContent(item)}
          </SidebarMenuButton>
        </SidebarMenuItem>
      );
    }

    const open = openGroups.has(item.key);
    return (
      <Collapsible
        key={item.key}
        open={open}
        onOpenChange={(next) => setGroupOpen(item.key, next)}
        render={<SidebarMenuItem />}
      >
        <CollapsibleTrigger
          render={<SidebarMenuButton isActive={active} title={title} className={navMenuButtonClassName} />}
        >
          {item.icon}
          <span className="flex-1 truncate group-data-[collapsible=icon]:hidden">{labelOf(item)}</span>
          <ChevronRight
            className={cn(
              "size-4 shrink-0 transition-transform group-data-[collapsible=icon]:hidden",
              open && "rotate-90",
            )}
          />
        </CollapsibleTrigger>
        <CollapsibleContent>
          <SidebarMenuSub className={navMenuSubClassName}>
            {item.children.map((child) => (
              <SidebarMenuSubItem key={child.key}>
                <SidebarMenuSubButton
                  isActive={selectedKeys.includes(child.key)}
                  className={navMenuSubButtonClassName}
                  render={leafLink(child)}
                >
                  {leafContent(child)}
                </SidebarMenuSubButton>
              </SidebarMenuSubItem>
            ))}
          </SidebarMenuSub>
        </CollapsibleContent>
      </Collapsible>
    );
  };

  return (
    <Sidebar collapsible="icon" role="complementary" className={shellSidebarClassName}>
      <div className="contents" onClickCapture={closeMobileSidebarOnLinkClick}>
        <SidebarBrand accessToken={accessToken} homeLabel={t("shell.nav.homeLink")} />

        <SidebarGroup className="gap-1 px-3 pt-3 pb-1">
          <ViewSwitcher
            collapsed={collapsed}
            className="h-9 w-full max-w-none justify-start shadow-none group-data-[collapsible=icon]:size-9 group-data-[collapsible=icon]:justify-center group-data-[collapsible=icon]:p-0 [&_[data-slot=workspace-label]]:flex-1 [&_[data-slot=workspace-label]]:text-left group-data-[collapsible=icon]:[&_[data-slot=workspace-label]]:hidden"
          />
          {!inLensWorkspace && <AriaSidebarLink active={currentRoute === "aria"} />}
        </SidebarGroup>
        <SidebarContent>
          <ScrollArea className="min-h-0 flex-1">
            {inLensWorkspace ? (
              <GatewayLensNavigation collapsed={collapsed} />
            ) : (
              <nav className="flex flex-col gap-0.5 px-3 pb-3">
                {visibleGroups.map((group, gi) => (
                  <SidebarGroup key={group.groupLabel} className="gap-0.5 px-0 py-1">
                    {gi > 0 && (
                      <SidebarSeparator
                        aria-hidden
                        className="my-2 hidden data-horizontal:w-auto group-data-[collapsible=icon]:block"
                      />
                    )}
                    <SidebarGroupLabel className="block h-auto pt-3 pb-1.5 text-[11px] font-semibold tracking-wider text-muted-foreground uppercase group-data-[collapsible=icon]:hidden">
                      {term(groupText(group.groupLabel))}
                    </SidebarGroupLabel>
                    <SidebarMenu className={navMenuClassName}>
                      {group.items.map((item) => renderItem(item))}
                    </SidebarMenu>
                  </SidebarGroup>
                ))}
              </nav>
            )}
          </ScrollArea>
        </SidebarContent>

        <SidebarFooter className="flex-none gap-2.5 border-t border-sidebar-border p-3">
          {isAdminRole(userRole) && (
            <SidebarUsageCard accessToken={accessToken} collapsed={collapsed} onExpandRail={() => setOpen(true)} />
          )}
          <SidebarAccountMenu onLogout={logout} collapsed={collapsed} />
        </SidebarFooter>
      </div>
    </Sidebar>
  );
};

export default Sidebar_;

export { menuGroups };
