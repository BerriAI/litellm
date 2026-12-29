import { AUTH_TYPE, MCP_OAUTH2_FLOW_M2M, TRANSPORT, type MCPServer } from "@/components/mcp_tools/types";
import { hasPermission, type PermissionName, type Permissions } from "@/utils/permissions";
import { isAdminRole, isProxyAdminRole, isProxyAdminTierRole } from "@/utils/roles";

export type EditGroup = "limits" | "metadata" | "connection" | "at_creation" | "proxy_admin";

export const EVERY_GROUP: ReadonlySet<EditGroup> = new Set([
  "limits",
  "metadata",
  "connection",
  "at_creation",
  "proxy_admin",
]);

const GROUP_PERMISSIONS: readonly (readonly [EditGroup, readonly PermissionName[]])[] = [
  ["limits", ["mcp.server.limits.update", "mcp.server.read"]],
  ["metadata", ["mcp.server.metadata.update", "mcp.server.read"]],
  ["connection", ["mcp.server.connection.update", "mcp.server.read"]],
];

const NEW_SERVER_GROUPS: ReadonlySet<EditGroup> = new Set([
  ...GROUP_PERMISSIONS.map(([group]) => group),
  "at_creation",
]);

/** Transports that run a program or read a file on the gateway, which no role may choose. */
export const PROXY_ADMIN_TRANSPORTS: ReadonlySet<string> = new Set([TRANSPORT.STDIO, TRANSPORT.OPENAPI]);

/** Sign-in methods that act with the gateway's own identity or trade a caller's, which no role may set. */
const PROXY_ADMIN_AUTH_TYPES: ReadonlySet<string> = new Set([
  AUTH_TYPE.OAUTH2_TOKEN_EXCHANGE,
  AUTH_TYPE.OAUTH2_ID_JAG,
  AUTH_TYPE.AWS_SIGV4,
]);

const CALLER_TOKEN_AUTH_TYPES: ReadonlySet<string> = new Set([AUTH_TYPE.TRUE_PASSTHROUGH, AUTH_TYPE.OAUTH_DELEGATE]);

export const canChooseAuthType = (authType: string, editable: ReadonlySet<EditGroup>): boolean =>
  editable.has("proxy_admin") || !(PROXY_ADMIN_AUTH_TYPES.has(authType) || CALLER_TOKEN_AUTH_TYPES.has(authType));

export const canDecideSubmission = (
  { approval_status, submitted_by }: Pick<MCPServer, "approval_status" | "submitted_by">,
  { isFullAdmin, canDecideSubmissions }: Pick<McpPageAccess, "isFullAdmin" | "canDecideSubmissions">,
  userId: string | null,
): boolean => {
  if (isFullAdmin) return true;
  const submittedByAnotherUser = !!submitted_by && userId !== null && submitted_by !== userId;
  return canDecideSubmissions && approval_status === "pending_review" && submittedByAnotherUser;
};

// Mirrors the server's role_write_rules.py: a name that is not listed here needs a proxy admin.
const GROUP_FIELDS: Readonly<Record<Exclude<EditGroup, "proxy_admin">, readonly string[]>> = {
  limits: ["rpm", "max_concurrent_requests"],
  metadata: ["description", "tool_name_to_description"],
  connection: [
    ...["allowed_tools", "instructions", "timeout", "forward_client_meta", "events", "source_url"],
    ...["byok_description", "byok_api_key_help_url"],
  ],
  at_creation: [
    ...["server_name", "alias", "url", "transport", "auth_type", "credentials", "static_headers", "env_vars"],
    ...["available_on_public_internet", "issuer", "authorization_url", "token_url", "registration_url", "audience"],
    ...["oauth2_flow", "oauth_flow_type"], // the second is the forms' name for the first
    ...["dcr_bridge", "per_server_oauth_discovery", "is_byok"],
    "preserve_explicit_oauth_settings",
  ],
};

const FIELD_GROUP: ReadonlyMap<string, EditGroup> = new Map([
  ...GROUP_FIELDS.limits.map((field) => [field, "limits"] as const),
  ...GROUP_FIELDS.metadata.map((field) => [field, "metadata"] as const),
  ...GROUP_FIELDS.at_creation.map((field) => [field, "at_creation"] as const),
  ...GROUP_FIELDS.connection.map((field) => [field, "connection"] as const),
]);

const INFO_GROUP: ReadonlyMap<string, EditGroup> = new Map([
  ["server_name", "metadata"],
  ["description", "metadata"],
  ["logo_url", "metadata"],
  ["protocol_version", "connection"],
  ["tool_allowlist_enforced", "connection"],
]);

export const groupOfField = (name: string): EditGroup => FIELD_GROUP.get(name.split(".")[0]) ?? "proxy_admin";

export const groupOfInfo = (key: string): EditGroup => INFO_GROUP.get(key) ?? "proxy_admin";

type ServerSettings = Partial<Pick<MCPServer, "transport" | "auth_type" | "oauth2_flow" | "spec_path">>;

// Mirrors the server's rule: such a server acts with the gateway's own power, so only a proxy admin edits its connection.
const actsAsGateway = (settings: ServerSettings): boolean =>
  [
    PROXY_ADMIN_TRANSPORTS.has(settings.transport ?? ""),
    PROXY_ADMIN_AUTH_TYPES.has(settings.auth_type ?? ""),
    settings.oauth2_flow === MCP_OAUTH2_FLOW_M2M || !!settings.spec_path,
  ].includes(true);

export const canDeleteServer = (server: ServerSettings, permissions: Permissions): boolean =>
  hasPermission(permissions, "mcp.server.delete") && !actsAsGateway(server);

export const editableGroups = (
  managesEverything: boolean,
  permissions: Permissions,
  server: ServerSettings,
): ReadonlySet<EditGroup> =>
  managesEverything
    ? EVERY_GROUP
    : new Set(
        GROUP_PERMISSIONS.filter(
          ([group, names]) =>
            names.every((name) => hasPermission(permissions, name)) &&
            !(group === "connection" && actsAsGateway(server)),
        ).map(([group]) => group),
      );

/** No role approves a server that acts as the gateway or passes on a caller's token. */
export const roleMayApprove = (server: ServerSettings): boolean =>
  !actsAsGateway(server) && !CALLER_TOKEN_AUTH_TYPES.has(server.auth_type ?? "");

/** A role can list a server that the holder's own access cannot check, and the health check then answers without it. */
export const canTestConnection = (
  serverId: string,
  permissions: Permissions,
  checked: readonly { readonly server_id: string }[] = [],
): boolean =>
  !hasPermission(permissions, "mcp.server.read") ||
  hasPermission(permissions, "mcp.server.health.run") ||
  checked.some((check) => check.server_id === serverId);

export const mcpPageAccess = (
  role: string | null,
  permissions: Permissions,
  { isViewOnly = false, rolesEnabled = false } = {},
) => {
  const sessionRole = role ?? "";
  const userRole = isViewOnly && isProxyAdminRole(sessionRole) ? "Admin Viewer" : sessionRole;
  const isAdmin = isAdminRole(userRole);
  const isFullAdmin = isProxyAdminRole(userRole);
  return {
    isAdmin,
    isFullAdmin,
    canViewLiveConnections: isProxyAdminTierRole(userRole),
    canReadServers: isAdmin || hasPermission(permissions, "mcp.server.read"),
    canAddServer: rolesEnabled ? isFullAdmin || hasPermission(permissions, "mcp.server.create") : isAdmin,
    canReadSubmissions: isAdmin || hasPermission(permissions, "mcp.submission.read"),
    canDecideSubmissions: isFullAdmin || hasPermission(permissions, "mcp.submission.approve"),
    canCreateToolsets: isFullAdmin || hasPermission(permissions, "mcp.toolset.create"),
    canUpdateToolsets: isFullAdmin || hasPermission(permissions, "mcp.toolset.update"),
    canDeleteToolsets: isFullAdmin || hasPermission(permissions, "mcp.toolset.delete"),
    canViewActivity: isProxyAdminTierRole(userRole) || hasPermission(permissions, "mcp.logs.read"),
  } as const;
};

export type McpPageAccess = ReturnType<typeof mcpPageAccess>;

// A submission keeps every choice, since a proxy admin reviews it.
export const groupsForNewServer = ({
  isFullAdmin,
  canAddServer,
}: Pick<McpPageAccess, "isFullAdmin" | "canAddServer">): ReadonlySet<EditGroup> =>
  canAddServer && !isFullAdmin ? NEW_SERVER_GROUPS : EVERY_GROUP;
