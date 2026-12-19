import { AUTH_TYPE, TRANSPORT, type MCPServer } from "@/components/mcp_tools/types";
import { hasPermission, type PermissionName, type Permissions } from "@/utils/permissions";
import { isAdminRole, isProxyAdminRole, isProxyAdminTierRole } from "@/utils/roles";

export type EditGroup = "limits" | "metadata" | "connection" | "proxy_admin";

export const EVERY_GROUP: ReadonlySet<EditGroup> = new Set(["limits", "metadata", "connection", "proxy_admin"]);

// A save replaces a whole list of headers or variables, so editing them needs to see what is there.
const GROUP_PERMISSIONS: readonly (readonly [EditGroup, readonly PermissionName[]])[] = [
  ["limits", ["mcp.server.limits.update"]],
  ["metadata", ["mcp.server.metadata.update"]],
  ["connection", ["mcp.server.connection.update", "mcp.server.read", "mcp.server.config.read"]],
];

const ROLE_GROUPS: ReadonlySet<EditGroup> = new Set(GROUP_PERMISSIONS.map(([group]) => group));

/** Transports that run a program or read a file on the gateway, which no role may choose. */
export const PROXY_ADMIN_TRANSPORTS: ReadonlySet<string> = new Set([TRANSPORT.STDIO, TRANSPORT.OPENAPI]);

/** Sign-in methods that act with the gateway's own identity or trade a caller's, which no role may set. */
const PROXY_ADMIN_AUTH_TYPES: ReadonlySet<string> = new Set([
  AUTH_TYPE.OAUTH2_TOKEN_EXCHANGE,
  AUTH_TYPE.OAUTH2_ID_JAG,
  AUTH_TYPE.AWS_SIGV4,
]);

export const canChooseAuthType = (authType: string, editable: ReadonlySet<EditGroup>): boolean =>
  editable.has("proxy_admin") || !PROXY_ADMIN_AUTH_TYPES.has(authType);

export const canDecideSubmission = (
  { approval_status, submitted_by }: Pick<MCPServer, "approval_status" | "submitted_by">,
  { isAdmin, canDecideSubmissions }: Pick<McpPageAccess, "isAdmin" | "canDecideSubmissions">,
  userId: string | null,
): boolean =>
  isAdmin ||
  (canDecideSubmissions && approval_status === "pending_review" && !!submitted_by && submitted_by !== userId);

const GROUP_FIELDS: Readonly<Record<Exclude<EditGroup, "connection">, readonly string[]>> = {
  limits: ["rpm", "max_concurrent_requests"],
  metadata: ["description", "tool_name_to_description"],
  proxy_admin: [
    "spec_path",
    "command",
    "args",
    "env",
    "env_json",
    "stdio_config",
    "token_validation",
    "token_validation_json",
    "token_storage_ttl_seconds",
    "token_exchange_endpoint",
    "token_exchange_profile",
    "subject_token_type",
  ],
};

const FIELD_GROUP: ReadonlyMap<string, EditGroup> = new Map([
  ...GROUP_FIELDS.limits.map((field) => [field, "limits"] as const),
  ...GROUP_FIELDS.metadata.map((field) => [field, "metadata"] as const),
  ...GROUP_FIELDS.proxy_admin.map((field) => [field, "proxy_admin"] as const),
]);

const INFO_GROUP: ReadonlyMap<string, EditGroup> = new Map([
  ["server_name", "metadata"],
  ["description", "metadata"],
  ["logo_url", "metadata"],
  ["mcp_server_cost_info", "proxy_admin"],
]);

export const groupOfField = (name: string): EditGroup => FIELD_GROUP.get(name.split(".")[0]) ?? "connection";

export const groupOfInfo = (key: string): EditGroup => INFO_GROUP.get(key) ?? "connection";

export const editableGroups = (managesEverything: boolean, permissions: Permissions): ReadonlySet<EditGroup> =>
  managesEverything
    ? EVERY_GROUP
    : new Set(
        GROUP_PERMISSIONS.filter(([, names]) => names.every((name) => hasPermission(permissions, name))).map(
          ([group]) => group,
        ),
      );

export const mcpPageAccess = (role: string | null, permissions: Permissions) => {
  const userRole = role ?? "";
  const isAdmin = isAdminRole(userRole);
  return {
    isAdmin,
    canViewLiveConnections: isProxyAdminTierRole(userRole),
    canReadServers: isAdmin || hasPermission(permissions, "mcp.server.read"),
    canAddServer: isAdmin || hasPermission(permissions, "mcp.server.create"),
    canReadSubmissions: isAdmin || hasPermission(permissions, "mcp.submission.read"),
    canDecideSubmissions: isAdmin || hasPermission(permissions, "mcp.submission.decide"),
    canWriteToolsets: isProxyAdminRole(userRole) || hasPermission(permissions, "mcp.toolset.write"),
    canViewActivity: isProxyAdminTierRole(userRole) || hasPermission(permissions, "mcp.logs.read"),
  } as const;
};

export type McpPageAccess = ReturnType<typeof mcpPageAccess>;

// A submission keeps every choice, since a proxy admin reviews it.
export const groupsForNewServer = ({
  isAdmin,
  canAddServer,
}: Pick<McpPageAccess, "isAdmin" | "canAddServer">): ReadonlySet<EditGroup> =>
  canAddServer && !isAdmin ? ROLE_GROUPS : EVERY_GROUP;
