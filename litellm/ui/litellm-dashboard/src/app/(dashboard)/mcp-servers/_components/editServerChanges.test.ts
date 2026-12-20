import { describe, expect, it } from "vitest";

import { changesToSend, withStoredFlags } from "./editServerChanges";
import type { EditServerPayload } from "./editServerPayload";
import { EVERY_GROUP, type EditGroup } from "./mcpAccess";

const SAVED = {
  server_id: "srv",
  server_name: "Search",
  alias: "search",
  url: "https://mcp.example.com",
  transport: "http",
  auth_type: "oauth_delegate",
  dcr_bridge: false,
  rpm: 10,
  description: "finds things",
  mcp_info: { server_name: "Search", logo_url: "/logo.png", mcp_server_cost_info: null },
} as unknown as EditServerPayload;

const edited = (changes: Record<string, unknown>) => ({ ...SAVED, ...changes }) as EditServerPayload;
const groups = (...names: EditGroup[]) => new Set(names);

describe("changesToSend", () => {
  it("sends nothing when nothing was edited", () => {
    expect(changesToSend(SAVED, SAVED, EVERY_GROUP)).toBeNull();
  });

  it("sends the edited setting and the server it belongs to", () => {
    expect(changesToSend(edited({ rpm: 60 }), SAVED, EVERY_GROUP)).toEqual({ server_id: "srv", rpm: 60 });
  });

  it("clears a stored flag the sign-in type no longer uses, so it cannot come back with a later one", () => {
    const built = edited({ rpm: 60, delegate_auth_to_upstream: false, oauth_passthrough: false });
    const before = withStoredFlags({ ...built, rpm: 10 } as EditServerPayload, { delegate_auth_to_upstream: true });
    const expected = { server_id: "srv", rpm: 60, delegate_auth_to_upstream: false };
    expect(changesToSend(built, before, EVERY_GROUP)).toEqual(expected);
  });

  it("leaves the sign-in type out of a bridge change, so a stale tab cannot restore an old one", () => {
    expect(changesToSend(edited({ dcr_bridge: true }), SAVED, EVERY_GROUP)).toEqual({
      server_id: "srv",
      dcr_bridge: true,
    });
  });

  it("sends a setting cleared to null", () => {
    expect(changesToSend(edited({ rpm: null }), SAVED, EVERY_GROUP)).toEqual({ server_id: "srv", rpm: null });
  });

  it("leaves out a change the person may not make", () => {
    const next = edited({ rpm: 60, url: "https://other.example.com" });
    expect(changesToSend(next, SAVED, groups("limits"))).toEqual({ server_id: "srv", rpm: 60 });
    expect(changesToSend(next, SAVED, groups("metadata"))).toBeNull();
  });

  it("sends the alias with a renamed server, since the server derives one from the other", () => {
    expect(changesToSend(edited({ server_name: "Find" }), SAVED, EVERY_GROUP)).toEqual({
      server_id: "srv",
      server_name: "Find",
      alias: "search",
    });
  });

  it("sends the server name with a cleared alias, since the server derives one from the other", () => {
    expect(changesToSend(edited({ alias: "" }), SAVED, EVERY_GROUP)).toMatchObject({
      alias: "",
      server_name: "Search",
    });
  });

  it("sends the credentials with a new sign-in type, since the server clears the ones it is not sent", () => {
    const credentials = { scopes: ["read"] };
    const saved = edited({ credentials });
    const next = edited({ credentials, auth_type: "oauth2" });
    expect(changesToSend(next, saved, EVERY_GROUP)).toEqual({ server_id: "srv", auth_type: "oauth2", credentials });
  });

  it("sends the address with a new transport only for someone who sees the whole address", () => {
    const next = edited({ transport: "sse" });
    expect(changesToSend(next, SAVED, EVERY_GROUP)).toMatchObject({ transport: "sse", url: "https://mcp.example.com" });
    expect(changesToSend(next, SAVED, groups("connection"))).toEqual({ server_id: "srv", transport: "sse" });
  });

  it("clears a proxy admin's sign-in settings with a new transport, since both payloads already leave them out", () => {
    const cleared = { delegate_auth_to_upstream: false, issuer: null, token_url: null };
    const saved = edited(cleared);
    const next = edited({ ...cleared, transport: "stdio" });
    expect(changesToSend(next, saved, EVERY_GROUP)).toMatchObject({ transport: "stdio", ...cleared });
    expect(changesToSend(next, saved, groups("connection"))).toEqual({ server_id: "srv", transport: "stdio" });
  });

  it.each([
    ["command", "uvx"],
    ["args", ["-y", "other"]],
  ])("sends what the server checks with a new %s", (field, value) => {
    const program = { transport: "stdio", command: "npx", args: ["-y", "pkg"] };
    const next = edited({ ...program, [field]: value });
    const expected = { server_id: "srv", ...program, [field]: value };
    expect(changesToSend(next, edited(program), EVERY_GROUP)).toEqual(expected);
  });

  it("says the allowlist is on when it is emptied, since an empty one alone opens every tool", () => {
    const mcp_info = { ...SAVED.mcp_info, tool_allowlist_enforced: true };
    const saved = edited({ mcp_info, allowed_tools: ["alpha"] });
    const next = edited({ mcp_info, allowed_tools: [] });
    expect(changesToSend(next, saved, EVERY_GROUP)).toEqual({ server_id: "srv", allowed_tools: [], mcp_info });
    expect(changesToSend(next, saved, groups("connection"))).toEqual({
      server_id: "srv",
      allowed_tools: [],
      mcp_info: { tool_allowlist_enforced: true },
    });
  });

  it("sends a role's changed info keys alone, and a removed one as null", () => {
    const next = edited({ mcp_info: { ...SAVED.mcp_info, logo_url: undefined } });
    expect(changesToSend(next, SAVED, groups("metadata"))).toEqual({ server_id: "srv", mcp_info: { logo_url: null } });
  });

  it("does not recreate a removed cost or lose an explicit logo clear on refresh", () => {
    const next = edited({ mcp_info: { ...SAVED.mcp_info, logo_url: undefined } });
    const current = {
      opened: { mcp_info: SAVED.mcp_info },
      latest: { mcp_info: { server_name: "Search", logo_url: "/logo.png" } },
    };
    const sent = changesToSend(next, SAVED, EVERY_GROUP, current);
    expect(JSON.parse(JSON.stringify(sent))).toEqual({ server_id: "srv", mcp_info: { server_name: "Search" } });
    expect(changesToSend(next, SAVED, groups("metadata"), current)).toEqual({
      server_id: "srv",
      mcp_info: { logo_url: null },
    });
    expect(changesToSend(SAVED, SAVED, EVERY_GROUP, current)).toBeNull();
  });

  it("ignores a cost conflict outside the metadata editor's permissions", () => {
    const opened = { mcp_info: SAVED.mcp_info };
    const latest = { mcp_info: { server_name: "Search", mcp_server_cost_info: { default_cost_per_query: 2 } } };
    const next = edited({ mcp_info: { ...SAVED.mcp_info, description: "edited", mcp_server_cost_info: {} } });
    expect(changesToSend(next, SAVED, groups("metadata"), { opened, latest })).toEqual({
      server_id: "srv",
      mcp_info: { description: "edited" },
    });
  });

  it("checks a token retry against the submitted form even if the server returned newer tool prices", () => {
    const prices = (alpha: number, base: number) => ({
      server_name: "Search",
      mcp_server_cost_info: { default_cost_per_query: base, tool_name_to_cost_per_query: { alpha } },
    });
    const form = edited({ mcp_info: prices(3, 1), rpm: 7 });
    const latest = { mcp_info: prices(4, 1), rpm: 7 };
    const next = edited({ mcp_info: prices(3, 2), rpm: 7 });
    expect(changesToSend(next, form, EVERY_GROUP, { opened: form, latest })).toBe("conflict");
  });

  it.each([0, null, 3])("stops a stale default cost edit of %s from replacing a refreshed tool rate", (rate) => {
    const prices = (alpha: number, base: number | null) => ({
      server_name: "Search",
      mcp_server_cost_info: { default_cost_per_query: base, tool_name_to_cost_per_query: { alpha } },
    });
    const opened = { mcp_info: prices(4, 1) };
    const latest = { mcp_info: prices(5, 1) };
    const next = edited({ mcp_info: prices(4, rate) });
    expect(changesToSend(next, edited(opened), EVERY_GROUP, { opened, latest })).toBe("conflict");
    expect(changesToSend(next, edited(opened), EVERY_GROUP, { opened, latest: opened })).toMatchObject({
      mcp_info: prices(4, rate),
    });
  });

  it.each(["tool_name_to_description", "tool_name_to_display_name"])("protects refreshed keys in %s", (field) => {
    const opened = { [field]: { a: "old" } };
    const latest = { [field]: { a: "old", b: "new" } };
    const next = edited({ [field]: null });
    expect(changesToSend(next, edited(opened), EVERY_GROUP, { opened, latest })).toBe("conflict");
  });

  it("does not undo a fresh tool selection when the editor empties an older list", () => {
    const opened = { allowed_tools: ["a"] };
    const latest = { allowed_tools: ["a", "b"] };
    const next = edited({ allowed_tools: [] });
    expect(changesToSend(next, edited(opened), EVERY_GROUP, { opened, latest })).toBe("conflict");
  });

  it("sends a proxy admin's info whole, because theirs replaces what is stored", () => {
    const mcp_info = { ...SAVED.mcp_info, logo_url: "/new.png" };
    expect(changesToSend(edited({ mcp_info }), SAVED, EVERY_GROUP)).toEqual({ server_id: "srv", mcp_info });
  });
});
