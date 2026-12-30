import type { MCPServer } from "@/components/mcp_tools/types";

import {
  buildEditServerPayload,
  type BuildEditPayloadResult,
  type EditServerFormValues,
  type EditServerUiState,
} from "./editServerPayload";
import { groupOfField, groupOfInfo, type EditGroup } from "./mcpAccess";
import { normalizeToolOverrideMap } from "./utils";

export interface EditServerChanges {
  readonly server_id: string;
  readonly [field: string]: unknown;
}

export type PartialViewResult =
  | Exclude<BuildEditPayloadResult, { kind: "ok" }>
  | { readonly kind: "ok"; readonly payload: EditServerChanges }
  | { readonly kind: "unchanged" }
  | { readonly kind: "conflict" };

const differs = (left: unknown, right: unknown) => JSON.stringify(left) !== JSON.stringify(right);

const entries = (source?: object | null) => new Map<string, unknown>(Object.entries(source ?? {}));

const changedKeys = (next?: object | null, saved?: object | null): readonly string[] => {
  const [after, before] = [entries(next), entries(saved)];
  return [...new Set([...before.keys(), ...after.keys()])].filter((key) => differs(after.get(key), before.get(key)));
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
  { latest, editable }: { readonly latest: MCPServer; readonly editable: ReadonlySet<EditGroup> },
): PartialViewResult => {
  const opened = ui.mcpServer;
  const before = asOpened(ui);
  // A role changes no transport, and without one the builder asks for no stdio program, which the view does not show.
  const program = { transport: undefined };
  const next = buildEditServerPayload({ ...values, ...program }, ui);
  if (next.kind !== "ok") return next;
  const saved = buildEditServerPayload({ ...openedValues, ...program }, before);
  if (saved.kind !== "ok") return saved;

  const fields = changedKeys(next.payload, saved.payload).filter(
    (key) => key !== "mcp_info" && editable.has(groupOfField(key)),
  );
  const info = changedKeys(next.payload.mcp_info, saved.payload.mcp_info).filter((key) =>
    editable.has(groupOfInfo(key)),
  );
  if (fields.length === 0 && info.length === 0) return { kind: "unchanged" };
  const newer = changedKeys(latest, opened);
  const newerInfo = changedKeys(latest.mcp_info, opened.mcp_info);
  if (fields.some((key) => newer.includes(key)) || info.some((key) => newerInfo.includes(key))) {
    return { kind: "conflict" };
  }

  const [sent, sentInfo] = [entries(next.payload), entries(next.payload.mcp_info)];
  // An empty tool list with no flag means every tool, so a changed list is always saved as enforced.
  const enforced = fields.includes("allowed_tools") ? ["tool_allowlist_enforced"] : [];
  const mcpInfo = Object.fromEntries([...info, ...enforced].map((key) => [key, sentInfo.get(key) ?? null]));
  const payload = {
    ...Object.fromEntries(fields.map((key) => [key, sent.get(key)])),
    ...(info.length + enforced.length > 0 && { mcp_info: mcpInfo }),
    server_id: opened.server_id,
  };
  return { kind: "ok", payload };
};
