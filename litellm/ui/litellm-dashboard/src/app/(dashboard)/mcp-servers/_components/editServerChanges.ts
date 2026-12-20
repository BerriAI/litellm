import type { MCPServer } from "@/components/mcp_tools/types";

import type { EditServerPayload as Payload } from "./editServerPayload";
import { groupOfField, groupOfInfo, type EditGroup } from "./mcpAccess";

export type SavedEdit = { form: Payload; server: MCPServer; source: MCPServer };
export type EditServerChanges = Readonly<Record<string, unknown>> & { readonly server_id: string };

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
  payload: Payload,
  stored: Pick<MCPServer, "delegate_auth_to_upstream" | "oauth_passthrough" | "dcr_bridge">,
): Payload => ({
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
type Refresh = { opened: Partial<MCPServer> | Payload; latest: Partial<MCPServer> };
const infoChanges = (next: Payload, saved: Payload, editable: ReadonlySet<EditGroup>, refresh?: Refresh) => {
  // Without the flag, the server reads an empty allowlist as "every tool".
  const flag = changedKeys(next, saved).includes("allowed_tools") ? ["tool_allowlist_enforced"] : [];
  const changed = [...new Set([...changedKeys({ ...next.mcp_info }, { ...saved.mcp_info }), ...flag])];
  if (changed.length === 0) return {};
  const latest = refresh ? refresh.latest.mcp_info : next.mcp_info;
  const newer = refresh ? changedKeys({ ...latest }, { ...refresh.opened.mcp_info }) : [];
  if (newer.some((key) => changed.includes(key) && editable.has(groupOfInfo(key)))) return null;
  const info: Readonly<Record<string, unknown>> = { ...next.mcp_info };
  if (editable.has("proxy_admin")) {
    const current = latest ?? { server_name: next.mcp_info.server_name };
    return { mcp_info: { ...current, ...pick(info, changed) } };
  }
  const sent = changed.filter((key) => editable.has(groupOfInfo(key))).map((key) => [key, info[key] ?? null]);
  return sent.length > 0 ? { mcp_info: Object.fromEntries(sent) } : {};
};

export const changesToSend = (
  next: Payload,
  saved: Payload,
  editable: ReadonlySet<EditGroup>,
  refresh?: Refresh,
): EditServerChanges | "conflict" | null => {
  const changed = changedKeys(next, saved).filter((key) => key !== "mcp_info" && editable.has(groupOfField(key)));
  // A role sees a shortened URL, so sending an unedited one back would cut the saved address.
  const companions = SENT_TOGETHER.filter(([field]) => changed.includes(field))
    .flatMap(([, others]) => others)
    .filter((key) => editable.has("proxy_admin") || (key !== "url" && editable.has(groupOfField(key))));
  const cleared = editable.has("proxy_admin") && changed.includes("transport") ? CLEARED_BY_TRANSPORT : [];
  const keys = [...new Set([...changed, ...companions, ...cleared])];
  const info = infoChanges(next, saved, editable, refresh);
  const newer = refresh ? changedKeys({ ...refresh.latest }, { ...refresh.opened }) : [];
  if (info === null || newer.some((key) => keys.includes(key))) return "conflict";
  const fields = { ...pick(next, keys), ...info };
  return Object.keys(fields).length > 0 ? { ...fields, server_id: next.server_id } : null;
};
