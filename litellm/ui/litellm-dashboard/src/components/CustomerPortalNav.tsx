import { AppWindow, Building2, Layers, Settings as SettingsIcon, ShieldCheck } from "lucide-react";
import type { MenuGroup } from "@/components/LeftNav";
import { all_admin_roles, isProxyAdminRole } from "../utils/roles";

const ICON = { strokeWidth: 1.75 } as const;

export const customerPortalGroups: MenuGroup[] = [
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
