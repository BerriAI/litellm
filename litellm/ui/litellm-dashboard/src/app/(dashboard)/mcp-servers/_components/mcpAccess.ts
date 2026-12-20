export type EditGroup = "limits" | "metadata" | "connection" | "proxy_admin";
export const EVERY_GROUP: ReadonlySet<EditGroup> = new Set(["limits", "metadata", "connection", "proxy_admin"]);

const FIELD_GROUP: ReadonlyMap<string, EditGroup> = new Map<string, EditGroup>([
  ["rpm", "limits"],
  ["max_concurrent_requests", "limits"],
  ["description", "metadata"],
  ["tool_name_to_description", "metadata"],
  ...[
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
  ].map((field) => [field, "proxy_admin"] as const),
]);

export const groupOfField = (name: string): EditGroup => FIELD_GROUP.get(name.split(".")[0]) ?? "connection";
export const groupOfInfo = (key: string): EditGroup => {
  if (key === "mcp_server_cost_info") return "proxy_admin";
  return ["server_name", "description", "logo_url"].includes(key) ? "metadata" : "connection";
};
