import type { ReactNode } from "react";

export interface MenuItem {
  key: string;
  page: string;
  route?: string;
  label: ReactNode;
  untranslatedLabel?: string;
  secondaryLabel?: "shell.nav.items.spendInsights";
  badge?: ReactNode;
  roles?: string[];
  children?: MenuItem[];
  icon?: ReactNode;
  external_url?: string;
}

export interface MenuGroup {
  groupLabel: string;
  items: MenuItem[];
  roles?: string[];
}

export interface MenuVisibilityContext {
  userRole: string;
  isViewOnly: boolean;
  isOrgAdmin: boolean;
  isTeamAdmin: boolean;
  hasAppGrant?: boolean;
  lensConnected?: boolean;
  enabledPagesInternalUsers?: string[] | null;
  disableAgentsForInternalUsers?: boolean;
  allowAgentsForTeamAdmins?: boolean;
  disableVectorStoresForInternalUsers?: boolean;
  allowVectorStoresForTeamAdmins?: boolean;
}
