export type EditGroup = "limits" | "metadata" | "connection" | "proxy_admin";

export const EVERY_GROUP: ReadonlySet<EditGroup> = new Set(["limits", "metadata", "connection", "proxy_admin"]);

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

export const groupOfField = (name: string): EditGroup => FIELD_GROUP.get(name.split(".")[0]) ?? "connection";

export const groupOfInfo = (key: string): EditGroup => {
  if (key === "mcp_server_cost_info") return "proxy_admin";
  return ["server_name", "description", "logo_url"].includes(key) ? "metadata" : "connection";
};
