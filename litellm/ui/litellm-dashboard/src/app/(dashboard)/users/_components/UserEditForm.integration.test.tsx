import { fireEvent, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import React from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import * as networking from "@/components/networking";
import type { UserInfoV2Response } from "@/components/networking";

import { renderWithProviders, testQueryClient } from "../../../../../tests/test-utils";
import { UserEditForm } from "./UserEditForm";
import type { UserPatch } from "./userForm";

vi.mock("@/components/networking");

const TOOLS = [
  { name: "list_issues", description: "List issues" },
  { name: "delete_issue", description: "Delete an issue" },
];

const stored = {
  user_id: "user-1",
  user_email: "a@example.com",
  user_alias: "Alias",
  user_role: "internal_user_viewer",
  spend: 1,
  max_budget: 100.5,
  rollover_max_budget: null,
  tpm_limit: 1000,
  rpm_limit: null,
  max_parallel_requests: null,
  models: ["model-a"],
  budget_duration: "30d",
  budget_reset_at: null,
  budget_limits: [{ budget_duration: "24h", max_budget: 20, reset_at: "2026-12-12T00:00:00Z" }],
  metadata: { team: "x", written_by_api: { nested: [1] } },
  created_at: null,
  updated_at: null,
  sso_user_id: null,
  teams: [],
  model_max_budget: { "model-a": { max_budget: 5, budget_duration: "30d", tpm_limit: 9 } },
  object_permission: {
    object_permission_id: "op-1",
    vector_stores: ["vs-1"],
    mcp_servers: ["open", "limited"],
    mcp_access_groups: [],
    mcp_toolsets: [],
    mcp_tool_permissions: { limited: ["list_issues"], ghost: ["kept"] },
  },
} as unknown as UserInfoV2Response;

const fakeServer = (row: UserInfoV2Response) => {
  const requests: UserPatch[] = [];
  const db = { row };
  const save = async (patch: UserPatch) => {
    requests.push(structuredClone(patch));
    const { object_permission, ...columns } = patch;
    const nullable = [
      "max_budget",
      "budget_duration",
      "tpm_limit",
      "rpm_limit",
      "max_parallel_requests",
      "budget_limits",
      "rollover_max_budget",
      "model_max_budget",
    ];
    const empty = (v: unknown) => !v || (typeof v === "object" && Object.keys(v).length === 0);
    const kept = Object.fromEntries(
      Object.entries(columns).filter(([key, value]) => nullable.includes(key) || !empty(value)),
    );
    const roleDefault =
      patch.user_role === "internal_user" && db.row.user_role !== "internal_user" && !("max_budget" in patch)
        ? { max_budget: 1 }
        : {};
    db.row = {
      ...db.row,
      ...kept,
      ...roleDefault,
      object_permission: { ...db.row.object_permission, ...object_permission },
    } as UserInfoV2Response;
    return structuredClone(db.row);
  };
  return { requests, save, db };
};

const open = (
  over: Partial<UserInfoV2Response> = {},
  session: Partial<React.ComponentProps<typeof UserEditForm>> = {},
) => {
  const server = fakeServer({ ...stored, ...over });
  const onSaved = vi.fn();
  const props = {
    onSaved,
    onCancel: vi.fn(),
    accessToken: "t",
    userRole: "proxy_admin",
    userModels: ["model-a", "model-b"],
    premiumUser: true,
    ...session,
  };
  const roles = {
    internal_user: { ui_label: "Internal", description: "" },
    internal_user_viewer: { ui_label: "Viewer", description: "" },
  };
  const Page = () => {
    const [user, setUser] = React.useState(server.db.row);
    const save = async (patch: UserPatch) => {
      const row = await server.save(patch);
      setUser(row);
      return row;
    };
    return <UserEditForm {...props} save={save} user={user} possibleUIRoles={roles} />;
  };
  renderWithProviders(<Page />);
  const submit = () => fireEvent.submit(screen.getByRole<HTMLButtonElement>("button", { name: /save changes/i }).form!);
  const savedOnce = async () => {
    submit();
    await waitFor(() => expect(onSaved).toHaveBeenCalledTimes(1));
    expect(server.requests).toHaveLength(1);
    return server.requests[0];
  };
  return { ...server, onSaved, submit, savedOnce };
};
const settle = () => new Promise((resolve) => setTimeout(resolve, 80));
const toolsLoaded = async () => {
  await screen.findAllByText("list_issues");
  await settle();
};
const pickServer = async (name: string) => {
  const user = userEvent.setup();
  await user.click(screen.getByRole("combobox", { name: /select mcp/i }));
  await user.click(await screen.findByRole("option", { name: new RegExp(name) }));
  await user.keyboard("{Escape}");
};

beforeEach(() => {
  vi.clearAllMocks();
  testQueryClient.clear();
  vi.mocked(networking.fetchMCPServers).mockResolvedValue(
    ["open", "limited", "fresh"].map((id) => ({ server_id: id, server_name: `srv ${id}`, alias: id })) as never,
  );
  vi.mocked(networking.fetchMCPAccessGroups).mockResolvedValue([]);
  vi.mocked(networking.fetchMCPToolsets).mockResolvedValue([]);
  vi.mocked(networking.getClaudeCodePluginsList).mockResolvedValue({ plugins: [] } as never);
  vi.mocked(networking.listMCPTools).mockResolvedValue({ tools: TOOLS, error: false } as never);
});

describe("UserEditForm on a fake /user/update", () => {
  it("sends nothing for an untouched save, also after the MCP tools have loaded", async () => {
    const form = open();
    await toolsLoaded();
    expect(screen.getByRole("button", { name: /save changes/i })).toBeDisabled();
    form.submit();
    await settle();
    expect(form.requests).toEqual([]);
  });

  it.each([
    ["User Alias", "New", { user_alias: "New" }],
    ["Email", "b@example.com", { user_email: "b@example.com" }],
    [/tpm limit/i, "", { tpm_limit: null }],
    [/rpm limit/i, "0", { rpm_limit: 0 }],
    [/max parallel requests/i, "1e3", { max_parallel_requests: 1000 }],
    [/rollover/i, "7.5", { rollover_max_budget: 7.5 }],
  ])("sends only %s", async (label, typed, body) => {
    const form = open();
    await toolsLoaded();
    fireEvent.change(screen.getByLabelText(label), { target: { value: typed } });
    expect(await form.savedOnce()).toStrictEqual(body);
  });

  it("sends Unlimited budget, and unticking it again asks for an amount", async () => {
    const form = open();
    const box = screen.getByRole("checkbox", { name: "Unlimited Budget" });
    await userEvent.click(box);
    await userEvent.click(box);
    form.submit();
    expect(await screen.findByText(/enter a budget/i)).toBeInTheDocument();
    expect(form.requests).toEqual([]);
    await userEvent.click(box);
    expect((await form.savedOnce()).max_budget).toBeNull();
    expect(form.db.row.max_budget).toBeNull();
  });

  it("keeps the shown budget when only the role changes to internal_user", async () => {
    const form = open();
    await userEvent.click(screen.getByRole("combobox", { name: /global proxy role/i }));
    await userEvent.click(await screen.findByRole("option", { name: "Internal User" }));
    const body = await form.savedOnce();
    expect(body).toStrictEqual({ user_role: "internal_user", max_budget: 100.5, budget_duration: "30d" });
    expect(form.db.row.max_budget).toBe(100.5);
  });

  it("sends an edited budget window alone, and [] when the last one is removed", async () => {
    const form = open();
    const [cap] = screen.getAllByPlaceholderText("Max Budget");
    fireEvent.change(cap, { target: { value: "35" } });
    expect(await form.savedOnce()).toStrictEqual({ budget_limits: [{ budget_duration: "24h", max_budget: 35 }] });
    await userEvent.click(screen.getByRole("button", { name: "✕" }));
    form.submit();
    await waitFor(() => expect(form.requests).toHaveLength(2));
    expect(form.requests[1]).toStrictEqual({ budget_limits: [] });
  });

  it("sends an edited model budget alone, with the unknown key of the row", async () => {
    const form = open();
    fireEvent.change(screen.getAllByPlaceholderText("Max Budget")[1], { target: { value: "6" } });
    expect(await form.savedOnce()).toStrictEqual({
      model_max_budget: { "model-a": { budget_limit: 6, time_period: "30d", tpm_limit: 9 } },
    });
  });

  it("sends {} when the last model budget is removed", async () => {
    const form = open();
    await userEvent.click(screen.getByRole("button", { name: /remove model budget/i }));
    expect(await form.savedOnce()).toStrictEqual({ model_max_budget: {} });
  });

  it("shows a stored model limit without a budget, and can remove it", async () => {
    const form = open({ budget_limits: [], model_max_budget: { "model-b": { tpm_limit: 9 } } as never });
    expect(await screen.findByPlaceholderText("Max Budget")).toHaveValue(null);
    await userEvent.click(screen.getByRole("button", { name: /remove model budget/i }));
    expect(await form.savedOnce()).toStrictEqual({ model_max_budget: {} });
  });

  it("adds a metadata key and keeps the one written by the API", async () => {
    const form = open();
    fireEvent.change(screen.getByLabelText("TTL in seconds"), { target: { value: "37" } });
    expect(await form.savedOnce()).toStrictEqual({ metadata: { ...stored.metadata, cache_params: { ttl: 37 } } });
  });

  it("says so when the server ignores a cleared metadata", async () => {
    const form = open();
    fireEvent.change(screen.getByLabelText("Metadata"), { target: { value: "" } });
    form.submit();
    expect(await screen.findByText("The server did not store this change.")).toBeInTheDocument();
    expect(form.onSaved).not.toHaveBeenCalled();
  });

  it("sends a ticked MCP tool with the rest of the MCP group, and keeps unknown keys and other grants", async () => {
    const form = open();
    await toolsLoaded();
    const [, selectAllOfLimited] = screen.getAllByRole("button", { name: "Select All" });
    await userEvent.click(selectAllOfLimited);
    const body = await form.savedOnce();
    expect(body).toStrictEqual({
      object_permission: {
        mcp_servers: ["open", "limited"],
        mcp_access_groups: [],
        mcp_toolsets: [],
        mcp_tool_permissions: { limited: ["*"], ghost: ["kept"] },
      },
    });
    expect(form.db.row.object_permission?.vector_stores).toEqual(["vs-1"]);
  });

  it("blocks delete tools on an added server and leaves the stored unrestricted one unrestricted", async () => {
    const form = open();
    await toolsLoaded();
    await pickServer("srv fresh");
    await settle();
    expect((await form.savedOnce()).object_permission).toMatchObject({
      mcp_servers: ["open", "limited", "fresh"],
      mcp_tool_permissions: { limited: ["list_issues"], ghost: ["kept"], fresh: ["list_issues"] },
    });
  });

  it("drops the allowlist of a removed server only", async () => {
    const form = open();
    await toolsLoaded();
    await pickServer("srv limited");
    const { object_permission } = await form.savedOnce();
    expect(object_permission?.mcp_servers).toEqual(["open"]);
    expect(object_permission?.mcp_tool_permissions).toEqual({ ghost: ["kept"] });
  });

  it("keeps the allowlist already stored for a server that is added", async () => {
    const ghost = { server_id: "ghost", server_name: "srv ghost", alias: "ghost" };
    vi.mocked(networking.fetchMCPServers).mockResolvedValue([ghost] as never);
    const form = open();
    await pickServer("srv ghost");
    await toolsLoaded();
    expect((await form.savedOnce()).object_permission?.mcp_tool_permissions).toMatchObject({ ghost: ["kept"] });
  });

  it("does not leave a restricted server unrestricted when it is removed and added back", async () => {
    const form = open();
    await toolsLoaded();
    await pickServer("srv limited");
    await pickServer("srv limited");
    await settle();
    fireEvent.change(screen.getByLabelText("User Alias"), { target: { value: "New" } });
    expect(
      (await form.savedOnce()).object_permission?.mcp_tool_permissions ?? { limited: ["list_issues"] },
    ).toMatchObject({ limited: ["list_issues"] });
  });

  it("sends one field, not two, when a value is typed and typed back", async () => {
    const form = open();
    const alias = screen.getByLabelText("User Alias");
    fireEvent.change(alias, { target: { value: "x" } });
    fireEvent.change(alias, { target: { value: "Alias" } });
    fireEvent.change(screen.getByLabelText("Email"), { target: { value: "c@example.com" } });
    expect(await form.savedOnce()).toStrictEqual({ user_email: "c@example.com" });
  });

  it.each([
    [/tpm limit/i, "1.5"],
    [/rpm limit/i, "-1"],
    [/max parallel requests/i, "2147483648"],
    ["Metadata", "[1]"],
  ])("refuses to save %s as %s", async (label, typed) => {
    const form = open();
    fireEvent.change(screen.getByLabelText(label), { target: { value: typed } });
    form.submit();
    await waitFor(() => expect(screen.getByLabelText(label)).toHaveAttribute("aria-invalid", "true"));
    expect(form.requests).toEqual([]);
  });

  it("refuses to save while one of two budget windows has no amount", async () => {
    const windows = ["24h", "30d"].map((budget_duration) => ({ budget_duration, max_budget: 20 }));
    const form = open({ budget_limits: windows });
    fireEvent.change(screen.getAllByPlaceholderText("Max Budget")[0], { target: { value: "" } });
    form.submit();
    await settle();
    expect(form.requests).toEqual([]);
  });

  it("clears a semantic cache setting that was the only metadata", async () => {
    const form = open({ metadata: { cache_params: { enabled: false } } });
    fireEvent.change(screen.getByLabelText("Cache mode"), { target: { value: "" } });
    expect(await form.savedOnce()).toStrictEqual({ metadata: { cache_params: null } });
  });

  it("shows translated role names", async () => {
    open();
    await userEvent.click(screen.getByRole("combobox", { name: /global proxy role/i }));
    expect(await screen.findByRole("option", { name: "Internal User Viewer" })).toBeInTheDocument();
  });

  it("does not let a non-admin pick models or grants", () => {
    open({}, { userRole: "Internal User" });
    expect(screen.getByRole("combobox", { name: /select models/i })).toBeDisabled();
    expect(screen.queryByRole("combobox", { name: /select mcp/i })).not.toBeInTheDocument();
  });

  it("locks model budgets without a license", async () => {
    open({ budget_limits: [] }, { premiumUser: false });
    expect(await screen.findByPlaceholderText("Max Budget")).toBeDisabled();
  });

  it("asks for the MCP servers of the edited user", async () => {
    open();
    await waitFor(() =>
      expect(networking.fetchMCPServers).toHaveBeenCalledWith(expect.anything(), undefined, undefined, "user-1"),
    );
  });

  it("shows the tools of a server reached only through an access group", async () => {
    const grouped = {
      server_id: "grouped",
      server_name: "srv grouped",
      alias: "grouped",
      mcp_access_groups: ["group-a"],
    };
    vi.mocked(networking.fetchMCPServers).mockResolvedValue([grouped] as never);
    open({ object_permission: { mcp_servers: [], mcp_access_groups: ["group-a"] } as never });
    expect(await screen.findByText("Via access group: group-a")).toBeInTheDocument();
    expect(networking.listMCPTools).toHaveBeenCalledWith("t", "grouped");
  });
});
