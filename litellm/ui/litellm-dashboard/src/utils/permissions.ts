export type PermissionName =
  | "mcp.server.read"
  | "mcp.server.config.read"
  | "mcp.server.create"
  | "mcp.server.limits.update"
  | "mcp.server.metadata.update"
  | "mcp.server.connection.update"
  | "mcp.server.delete"
  | "mcp.server.health.run"
  | "mcp.toolset.read"
  | "mcp.toolset.write"
  | "mcp.submission.read"
  | "mcp.submission.decide"
  | "mcp.logs.read"
  | "mcp.audit.read";

export type Permissions = readonly string[];

export const NO_PERMISSIONS: Permissions = [];

export const hasPermission = (permissions: Permissions, name: PermissionName): boolean => permissions.includes(name);
