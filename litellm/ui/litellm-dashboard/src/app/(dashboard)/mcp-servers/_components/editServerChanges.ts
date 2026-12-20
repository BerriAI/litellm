import type { MCPServer } from "@/components/mcp_tools/types";

import type { EditServerPayload } from "./editServerPayload";
import { groupOfField, groupOfInfo, type EditGroup } from "./mcpAccess";

export interface EditServerChanges {
  readonly server_id: string;
  readonly [field: string]: unknown;
}

// The server derives, checks or clears one of these because of the other.
const SENT_TOGETHER: readonly (readonly [string, readonly string[]])[] = [
  ["server_name", ["alias"]],
  ["alias", ["server_name"]],
  ["auth_type", ["credentials"]],
  ["transport", ["url", "spec_path", "command", "args"]],
  ["command", ["transport", "args"]],
  ["args", ["transport", "command"]],
];

// The form clears these for a transport without sign-in, which a comparison of two payloads cannot see.
const CLEARED_BY_TRANSPORT: readonly string[] = [
  "delegate_auth_to_upstream",
  "oauth_passthrough",
  "dcr_bridge",
  "issuer",
  "authorization_url",
  "token_url",
  "registration_url",
  "token_exchange_endpoint",
  "audience",
  "subject_token_type",
  "token_exchange_profile",
];

/** A payload leaves out a flag its sign-in type does not use, so the stored flags come from the server itself. */
export const withStoredFlags = (
  payload: EditServerPayload,
  stored: Pick<MCPServer, "delegate_auth_to_upstream" | "oauth_passthrough" | "dcr_bridge">,
): EditServerPayload => ({
  ...payload,
  delegate_auth_to_upstream: Boolean(stored.delegate_auth_to_upstream),
  oauth_passthrough: Boolean(stored.oauth_passthrough),
  dcr_bridge: Boolean(stored.dcr_bridge),
});

const changedKeys = (next: Readonly<Record<string, unknown>>, saved: Readonly<Record<string, unknown>>) =>
  [...new Set([...Object.keys(next), ...Object.keys(saved)])].filter(
    (key) => JSON.stringify(next[key]) !== JSON.stringify(saved[key]),
  );

const pick = (source: Readonly<Record<string, unknown>>, keys: readonly string[]) =>
  Object.fromEntries(keys.filter((key) => key in source).map((key) => [key, source[key]]));

// The server merges a role's keys into the stored ones, but replaces the whole object for a proxy admin.
const infoChanges = (
  next: EditServerPayload,
  saved: EditServerPayload,
  editable: ReadonlySet<EditGroup>,
  latest: MCPServer["mcp_info"],
) => {
  const allowlistChanged = changedKeys(next, saved).includes("allowed_tools");
  // Without the flag, the server reads an empty allowlist as "every tool".
  const flag = allowlistChanged ? ["tool_allowlist_enforced"] : [];
  const changed = [...new Set([...changedKeys({ ...next.mcp_info }, { ...saved.mcp_info }), ...flag])];
  if (changed.length === 0) return {};
  const info: Readonly<Record<string, unknown>> = { ...next.mcp_info };
  if (editable.has("proxy_admin")) {
    const current = latest ?? { server_name: next.mcp_info.server_name };
    return { mcp_info: { ...current, ...pick(info, changed) } };
  }
  const sent = changed.filter((key) => editable.has(groupOfInfo(key))).map((key) => [key, info[key] ?? null]);
  return sent.length > 0 ? { mcp_info: Object.fromEntries(sent) } : {};
};

export const changesToSend = (
  next: EditServerPayload,
  saved: EditServerPayload,
  editable: ReadonlySet<EditGroup>,
  latest: Pick<MCPServer, "mcp_info"> = next,
): EditServerChanges | null => {
  const changed = changedKeys(next, saved).filter((key) => key !== "mcp_info" && editable.has(groupOfField(key)));
  // A role sees a shortened URL, so sending an unedited one back would cut the saved address.
  const companions = SENT_TOGETHER.filter(([field]) => changed.includes(field))
    .flatMap(([, others]) => others)
    .filter((key) => editable.has("proxy_admin") || (key !== "url" && editable.has(groupOfField(key))));
  const cleared = editable.has("proxy_admin") && changed.includes("transport") ? CLEARED_BY_TRANSPORT : [];
  const keys = [...new Set([...changed, ...companions, ...cleared])];
  const fields = { ...pick(next, keys), ...infoChanges(next, saved, editable, latest.mcp_info) };
  return Object.keys(fields).length > 0 ? { ...fields, server_id: next.server_id } : null;
};
