import type { ReactElement, ReactNode } from "react";
import type { TFunction } from "i18next";
import { Layers } from "lucide-react";
import { SidebarMenuButton, SidebarMenuItem, SidebarMenuSubButton, SidebarMenuSubItem } from "@/components/ui/sidebar";
import type { MenuGroup, MenuItem } from "@/components/LeftNav";
import { controlPlaneMenuRoute, controlPlanePageReason, controlPlanePages } from "@/lib/controlPlaneNavigation";
import type { ControlPlanePrincipal } from "@/lib/http/controlPlane";

export const controlPlaneMenuGroup = {
  groupLabel: "controlPlane.globalControlPlane",
  items: Object.entries(controlPlanePages)
    .filter(([key]) => !key.startsWith("fleet-"))
    .map(([key, { label }]) => ({
      key,
      page: key,
      route: `control-plane/${key}`,
      label,
      icon: <Layers className="size-4 shrink-0" />,
    })),
} as const;

export function controlPlaneMenuGroups(
  groups: MenuGroup[],
  session: { principal: ControlPlanePrincipal; selected: string | null; fleetPages: string[] },
  t: TFunction,
) {
  const adapt = (item: MenuItem): MenuItem[] => {
    if (item.children) {
      const children = item.children.flatMap(adapt);
      return children.length ? [{ ...item, children }] : [];
    }
    const route = controlPlaneMenuRoute(item.route ?? item.page, session.selected);
    if (controlPlanePageReason(route, session, t)) return [];
    return [
      {
        ...item,
        route,
        label: item.key === "models" ? "controlPlane.models" : item.label,
      },
    ];
  };
  const gatewayGroups = groups
    .map((group) => ({ ...group, items: group.items.flatMap(adapt) }))
    .filter(({ items }) => items.length);
  const adminItems = controlPlaneMenuGroup.items.filter(({ key }) => session.fleetPages.includes(key));
  return session.selected === null && adminItems.length
    ? [...gatewayGroups, { ...controlPlaneMenuGroup, items: adminItems }]
    : gatewayGroups;
}

export function SidebarLeaf({
  active,
  title,
  link,
  nested,
  className,
  children,
}: {
  active: boolean;
  title?: string;
  link: ReactElement;
  nested?: boolean;
  className: string;
  children: ReactNode;
}) {
  const Item = nested ? SidebarMenuSubItem : SidebarMenuItem;
  const Button = nested ? SidebarMenuSubButton : SidebarMenuButton;
  return (
    <Item>
      <Button isActive={active} title={title} className={className} render={link}>
        {children}
      </Button>
    </Item>
  );
}
