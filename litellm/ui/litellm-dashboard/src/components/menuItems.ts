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
