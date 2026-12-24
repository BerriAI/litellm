const PERMISSION_AREAS = ["servers", "toolsets", "submissions", "history", "guardrails", "other"] as const;

type PermissionArea = (typeof PERMISSION_AREAS)[number];

const AREA_BY_PREFIX: readonly (readonly [string, PermissionArea])[] = [
  ["mcp.server.", "servers"],
  ["mcp.toolset.", "toolsets"],
  ["mcp.submission.", "submissions"],
  ["mcp.logs.", "history"],
  ["mcp.audit.", "history"],
  ["guardrail.", "guardrails"],
];

export const areaOf = (name: string): PermissionArea =>
  AREA_BY_PREFIX.find(([prefix]) => name.startsWith(prefix))?.[1] ?? "other";

export const groupByArea = <T>(items: readonly T[], areaOfItem: (item: T) => PermissionArea) =>
  PERMISSION_AREAS.map((area) => ({ area, items: items.filter((item) => areaOfItem(item) === area) })).filter(
    (group) => group.items.length > 0,
  );

export const roleAreas = (role: { permissions: readonly string[]; unknown_permissions: readonly string[] }) =>
  groupByArea(
    [
      ...role.permissions.map((name) => ({ name, area: areaOf(name) })),
      ...role.unknown_permissions.map((name) => ({ name, area: "other" as const })),
    ],
    ({ area }) => area,
  );
