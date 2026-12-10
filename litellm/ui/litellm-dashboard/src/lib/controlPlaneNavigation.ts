import type { ParseKeys, TFunction } from "i18next";
import { hasScope, type ControlPlanePrincipal } from "./http/controlPlane";
import { routeSegmentForPathname } from "@/utils/uiHref";

export function controlPlaneRoute(pathname: string) {
  const route = routeSegmentForPathname(pathname);
  if (route !== "control-plane") return route;
  const page = pathname.split("/").filter(Boolean).at(-1) ?? "";
  return gatewayPageForFleet(page) ?? `control-plane/${page}`;
}

const sharedPages = [
  ["api-keys", "fleet-keys"],
  ["models-and-endpoints", "fleet-models"],
  ["teams", "fleet-teams"],
  ["usage", "fleet-usage"],
] as const;

function gatewayPageForFleet(page: string) {
  return sharedPages.find(([, fleet]) => fleet === page)?.[0];
}

function fleetPageForGateway(route: string) {
  return sharedPages.find(([gateway]) => gateway === route)?.[1];
}

export const controlPlanePages: Record<string, { label: ParseKeys; description: ParseKeys; scope: string }> = {
  "fleet-models": {
    label: "controlPlane.models",
    description: "controlPlane.fleetModelsDescription",
    scope: "fleet:read",
  },
  "fleet-keys": {
    label: "shell.nav.items.virtualKeys",
    description: "controlPlane.fleetKeysDescription",
    scope: "fleet:read",
  },
  "fleet-teams": {
    label: "shell.nav.items.teams",
    description: "controlPlane.fleetTeamsDescription",
    scope: "fleet:read",
  },
  "fleet-drift": {
    label: "controlPlane.fleetDrift",
    description: "controlPlane.fleetDriftDescription",
    scope: "fleet:read",
  },
  "fleet-usage": {
    label: "shell.nav.items.usage",
    description: "controlPlane.fleetUsageDescription",
    scope: "usage:read",
  },
  dataplanes: {
    label: "controlPlane.dataplanes",
    description: "controlPlane.dataplanesDescription",
    scope: "dataplanes:read",
  },
  roles: { label: "controlPlane.roles", description: "controlPlane.rolesDescription", scope: "roles:write" },
  audit: {
    label: "controlPlane.auditLog",
    description: "controlPlane.latest100EventsVisibleToThisSession",
    scope: "audit:read",
  },
};

const proxiedPages = new Set([
  "api-keys",
  "teams",
  "users",
  "models-and-endpoints",
  "organizations",
  "budgets",
  "guardrails",
  "usage",
  "mcp-servers",
  "projects",
  "agents",
  "access-groups",
  "credentials",
]);

export function fleetPages(principal: ControlPlanePrincipal) {
  const pages = Object.entries(controlPlanePages).filter(([, { scope }]) => hasScope(principal, scope));
  const canManageRegistry = hasScope(principal, "dataplanes:write");
  if (!canManageRegistry && pages.every(([, { scope }]) => scope === "dataplanes:read")) return [];
  return pages.map(([page]) => page);
}

export function controlPlaneModeDestination(
  route: string,
  page: string,
  session: { selected: string | null; fleetPages: string[] } | null,
) {
  if (!session) return null;
  if (session.selected !== null) {
    if (!route) return "api-keys";
    return route === "control-plane" ? gatewayPageForFleet(page) ?? "api-keys" : null;
  }
  const [defaultPage] = session.fleetPages;
  if (!defaultPage || (route === "control-plane" && session.fleetPages.includes(page))) return null;
  const counterpart = fleetPageForGateway(route);
  return `control-plane/${counterpart && session.fleetPages.includes(counterpart) ? counterpart : defaultPage}`;
}

export function controlPlaneMenuRoute(route: string, selected: string | null) {
  const fleet = selected === null ? fleetPageForGateway(route) : undefined;
  return fleet ? `control-plane/${fleet}` : route;
}

export function controlPlanePageReason(
  route: string,
  session: { selected: string | null; principal: ControlPlanePrincipal },
  t: TFunction,
) {
  if (!route || (route === "home" && session.selected !== null)) return undefined;
  const nativeRoute = route.startsWith("control-plane/") ? route.slice("control-plane/".length) : route;
  const native = Object.hasOwn(controlPlanePages, nativeRoute) ? controlPlanePages[nativeRoute] : undefined;
  if (!native && !session.selected) return t("controlPlane.selectADataplaneToOpenThisPage");
  if (!native && !proxiedPages.has(route)) return t("controlPlane.pageUnavailable");
  const scope = native?.scope ?? "proxy:read";
  if (!hasScope(session.principal, scope)) return t("controlPlane.requiresScope", { scope });
}
