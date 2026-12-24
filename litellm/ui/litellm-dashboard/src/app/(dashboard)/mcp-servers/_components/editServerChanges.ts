import type { MCPServer } from "@/components/mcp_tools/types";

import {
  buildEditServerPayload,
  type BuildEditPayloadResult,
  type EditServerFormValues,
  type EditServerPayload,
  type EditServerUiState,
} from "./editServerPayload";
import { normalizeToolOverrideMap } from "./utils";

type EnvVars = EditServerPayload["env_vars"];

export interface EditServerChanges {
  readonly server_id: string;
  readonly [field: string]: unknown;
}

export type PartialViewResult =
  | Exclude<BuildEditPayloadResult, { kind: "ok" }>
  | { readonly kind: "ok"; readonly payload: EditServerChanges }
  | { readonly kind: "unchanged" }
  | { readonly kind: "conflict" }
  | { readonly kind: "hidden_value"; readonly names: string };

// The server shows this in place of a value it hides.
const HIDDEN = "[hidden]";

// The server derives or clears the second field because of the first. Addresses are left out: the view may show only
// their host, and saving that would cut the stored one.
const SENT_TOGETHER: Readonly<Record<string, readonly string[]>> = {
  server_name: ["alias"],
  alias: ["server_name"],
  auth_type: ["credentials"],
};

// A client is registered for one address, so a new client must not land on an address someone else just changed.
const COMPARED_WITH: Readonly<Record<string, readonly string[]>> = { credentials: ["url"] };

const PROGRAM_FIELDS = ["transport", "command", "args", "env_json", "stdio_config"];

const differs = (left: unknown, right: unknown) => JSON.stringify(left) !== JSON.stringify(right);

const entries = (source?: object | null) => new Map<string, unknown>(Object.entries(source ?? {}));

const changedKeys = (next?: object | null, saved?: object | null): readonly string[] => {
  const [after, before] = [entries(next), entries(saved)];
  return [...new Set([...before.keys(), ...after.keys()])].filter((key) => differs(after.get(key), before.get(key)));
};

/** The entries that were edited. The server keeps the ones it is not sent, so a removed one is sent as null. */
const editedEntries = (next?: object | null, saved?: object | null) =>
  Object.fromEntries(changedKeys(next, saved).map((key) => [key, entries(next).get(key) ?? null]));

const editedEnvVars = (next: EnvVars, saved: EnvVars) => {
  const isKept = (old: EnvVars[number]) => next.some(({ name, scope }) => name === old.name && scope === old.scope);
  return [
    ...next.filter((variable) => !saved.some((old) => !differs(old, variable))),
    ...saved.filter((old) => !isKept(old)).map((old) => ({ ...old, value: null })),
  ];
};

const asOpened = (ui: EditServerUiState): EditServerUiState => ({
  ...ui,
  dcrClient: null,
  logoUrl: ui.mcpServer.mcp_info?.logo_url || undefined,
  costConfig: ui.mcpServer.mcp_info?.mcp_server_cost_info ?? {},
  allowedTools: ui.mcpServer.allowed_tools ?? [],
  hasToolAllowlistInteraction: false,
  toolNameToDisplayName: normalizeToolOverrideMap(ui.mcpServer.tool_name_to_display_name),
  toolNameToDescription: normalizeToolOverrideMap(ui.mcpServer.tool_name_to_description),
  removeStoredApp: false,
});

/**
 * The save for someone who sees only part of a server: just the fields they edited, so nothing hidden or shortened is
 * written back. `ui.mcpServer` is the server the form was opened with and `latest` is the server list's current one.
 */
export const buildPartialViewPayload = (
  values: EditServerFormValues,
  openedValues: EditServerFormValues,
  ui: EditServerUiState,
  latest: MCPServer,
): PartialViewResult => {
  const opened = ui.mcpServer;
  const before = asOpened(ui);
  // The view leaves out a stdio server's program, which would fail the check of a complete one.
  const program = PROGRAM_FIELDS.some((key) => differs(values[key], openedValues[key])) ? {} : { transport: undefined };
  // Loading the tool list drops tools the server no longer serves. That alone is not an edit.
  const allowedTools = ui.hasToolAllowlistInteraction ? ui.allowedTools : before.allowedTools;
  const next = buildEditServerPayload({ ...values, ...program }, { ...ui, allowedTools });
  if (next.kind !== "ok") return next;
  // The view shows no stdio command. Without a stand-in, the request to compare a typed one with cannot be built.
  const command = openedValues.command || HIDDEN;
  const saved = buildEditServerPayload({ ...openedValues, command, ...program }, before);
  if (saved.kind !== "ok") return saved;

  const edited = changedKeys(next.payload, saved.payload);
  if (edited.length === 0) return { kind: "unchanged" };
  const together = (table: typeof SENT_TOGETHER) => edited.flatMap((key) => table[key] ?? []);
  const sent = [...edited, ...together(SENT_TOGETHER)];

  const editedInfo = editedEntries(next.payload.mcp_info, saved.payload.mcp_info);
  // With the name cleared, the builder names the server after its URL, which here may be only the host.
  const namedAfterUrl = !values.server_name && opened.url && editedInfo.server_name === opened.url;
  const info = namedAfterUrl ? { ...editedInfo, server_name: null } : editedInfo;
  const newer = changedKeys(latest, opened).filter((key) => key !== "mcp_info");
  const newerInfo = changedKeys(latest.mcp_info, opened.mcp_info);
  const compared = [...sent, ...together(COMPARED_WITH)];
  if (newer.some((key) => compared.includes(key)) || newerInfo.some((key) => key in info)) return { kind: "conflict" };

  const { static_headers, env_vars } = next.payload;
  const headers = editedEntries(static_headers, saved.payload.static_headers);
  const variables = editedEnvVars(env_vars, saved.payload.env_vars);
  const entriesSent = [
    ...Object.entries(info),
    ...Object.entries(headers),
    ...variables.map(({ name, value }) => [name, value]),
  ];
  const hidden = entriesSent.filter(([, value]) => value === HIDDEN).map(([name]) => name);
  if (hidden.length > 0) return { kind: "hidden_value", names: hidden.join(", ") };

  const partly: Readonly<Record<string, unknown>> = { mcp_info: info, static_headers: headers, env_vars: variables };
  const fields = sent.filter((key) => key in next.payload).map((key) => [key, partly[key] ?? next.payload[key]]);
  return { kind: "ok", payload: { ...Object.fromEntries(fields), server_id: opened.server_id } };
};
