import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { fireEvent, renderWithProviders, testQueryClient } from "../../../../../../tests/test-utils";

import { toast } from "@/lib/toast";

import { RolesTab } from "./RolesTab";

const PERMISSIONS = [
  { name: "mcp.server.read", description: "See every MCP server", trusted: false },
  { name: "mcp.server.connection.update", description: "Change where a server connects", trusted: true },
];

const VIEWER = {
  role_id: "mcp-viewer",
  name: "MCP Viewer",
  description: "Sees servers",
  permissions: ["mcp.server.read"],
  unknown_permissions: [],
  built_in: true,
  version: null,
};

const CUSTOM = {
  ...VIEWER,
  role_id: "r1",
  name: "Night shift",
  unknown_permissions: ["mcp.from.a.newer.release"],
  built_in: false,
  version: 3,
};

const problem = (status: number, slug: string, detail: string) => {
  const body = { type: `https://docs.litellm.ai/problems/${slug}`, title: "x", status, detail };
  return Response.json(body, { status });
};

const answerWrite = vi.fn<(request: Request) => Promise<Response>>();
const stored = vi.fn(() => [VIEWER, CUSTOM]);

const openEditor = async () => {
  await userEvent.click(await screen.findByRole("button", { name: "Edit Night shift" }));
  return screen.findByRole("dialog", { name: "Edit role" });
};

const save = () => userEvent.click(screen.getByRole("button", { name: "Save" }));

describe("RolesTab", () => {
  beforeEach(() => {
    testQueryClient.clear();
    stored.mockReset().mockReturnValue([VIEWER, CUSTOM]);
    answerWrite.mockReset().mockResolvedValue(Response.json(CUSTOM));
    vi.stubGlobal("fetch", async (request: Request) =>
      request.method === "GET" ? Response.json({ roles: stored(), permissions: PERMISSIONS }) : answerWrite(request),
    );
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("lists the roles, and lets only custom ones be changed", async () => {
    renderWithProviders(<RolesTab />);

    expect(await screen.findByRole("row", { name: /MCP Viewer\s*Built in/ })).toBeInTheDocument();
    expect(screen.getByRole("row", { name: /Night shift/ })).toHaveTextContent("mcp.from.a.newer.release");
    expect(screen.queryByRole("button", { name: "Edit MCP Viewer" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Delete MCP Viewer" })).not.toBeInTheDocument();
  });

  it("creates a role from the chosen permissions and marks the trusted one", async () => {
    renderWithProviders(<RolesTab />);
    await userEvent.click(await screen.findByRole("button", { name: "Create role" }));
    const picker = await screen.findByRole("group", { name: "Permissions" });
    expect(within(picker).getAllByText("Trusted")).toHaveLength(1);

    fireEvent.change(screen.getByRole("textbox", { name: "Name" }), { target: { value: " Connectors " } });
    await userEvent.click(within(picker).getByRole("checkbox", { name: "mcp.server.connection.update" }));
    await save();

    await waitFor(() => expect(answerWrite).toHaveBeenCalledTimes(1));
    const request = answerWrite.mock.calls[0][0];
    expect(request.method).toBe("POST");
    expect(await request.json()).toEqual({
      name: "Connectors",
      description: "",
      permissions: ["mcp.server.connection.update"],
    });
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
  });

  it("stays open until a save is answered, so a failure is always seen", async () => {
    const answer = Promise.withResolvers<Response>();
    answerWrite.mockReturnValueOnce(answer.promise);
    renderWithProviders(<RolesTab />);
    await openEditor();
    await save();

    await waitFor(() => expect(screen.getByRole("button", { name: "Cancel" })).toBeDisabled());
    await userEvent.keyboard("{Escape}");
    answer.resolve(problem(409, "role-name-taken", "A role named 'Night shift' already exists."));
    expect(await screen.findByText("A role named 'Night shift' already exists.")).toBeInTheDocument();
  });

  it("asks for a name and a permission before saving", async () => {
    renderWithProviders(<RolesTab />);
    await userEvent.click(await screen.findByRole("button", { name: "Create role" }));
    await save();

    expect(await screen.findByText("Enter a name")).toBeInTheDocument();
    expect(screen.getByText("Choose at least one permission")).toBeInTheDocument();
    expect(answerWrite).not.toHaveBeenCalled();
  });

  it("saves an edit with the version it was loaded at and keeps permissions it does not know", async () => {
    renderWithProviders(<RolesTab />);
    await openEditor();
    fireEvent.change(screen.getByRole("textbox", { name: "Description" }), { target: { value: "after hours" } });
    await save();

    await waitFor(() => expect(answerWrite).toHaveBeenCalledTimes(1));
    const request = answerWrite.mock.calls[0][0];
    expect([request.method, new URL(request.url).pathname]).toEqual(["PUT", "/management/v1/roles/r1"]);
    const saved = {
      name: "Night shift",
      description: "after hours",
      permissions: ["mcp.server.read", "mcp.from.a.newer.release"],
      version: 3,
    };
    expect(await request.json()).toEqual(saved);
  });

  it("renames a role that holds only permissions it does not know", async () => {
    stored.mockReturnValue([VIEWER, { ...CUSTOM, permissions: [] }]);
    renderWithProviders(<RolesTab />);
    await openEditor();
    fireEvent.change(screen.getByRole("textbox", { name: "Name" }), { target: { value: "Late shift" } });
    await save();

    await waitFor(() => expect(answerWrite).toHaveBeenCalledTimes(1));
    const sent = await answerWrite.mock.calls[0][0].json();
    expect(sent).toMatchObject({ name: "Late shift", permissions: ["mcp.from.a.newer.release"] });
  });

  it("keeps what was typed when the role cannot be reloaded", async () => {
    const fromError = vi.spyOn(toast, "fromError");
    answerWrite.mockResolvedValueOnce(problem(409, "role-changed", "This role changed while you were editing it."));
    renderWithProviders(<RolesTab />);
    await openEditor();
    const name = screen.getByRole("textbox", { name: "Name" });
    fireEvent.change(name, { target: { value: "My edit" } });
    await save();

    stored.mockImplementation(() => {
      throw new Error("network down");
    });
    await userEvent.click(await screen.findByRole("button", { name: "Reload role" }));

    await waitFor(() => expect(fromError).toHaveBeenCalledTimes(1));
    expect(name).toHaveValue("My edit");
    expect(screen.getByRole("button", { name: "Reload role" })).toBeInTheDocument();
  });

  it("keeps the form when someone else changed the role, and reloads it on request", async () => {
    answerWrite.mockResolvedValueOnce(problem(409, "role-changed", "This role changed while you were editing it."));
    renderWithProviders(<RolesTab />);
    const dialog = await openEditor();
    const name = screen.getByRole("textbox", { name: "Name" });
    fireEvent.change(name, { target: { value: "My edit" } });
    await save();

    expect(await within(dialog).findByText("This role changed while you were editing it.")).toBeInTheDocument();
    expect(name).toHaveValue("My edit");
    expect(screen.getByRole("button", { name: "Save" })).toBeDisabled();

    stored.mockReturnValue([VIEWER, { ...CUSTOM, name: "Their edit", version: 4 }]);
    await userEvent.click(screen.getByRole("button", { name: "Reload role" }));
    await waitFor(() => expect(name).toHaveValue("Their edit"));
    await save();

    await waitFor(() => expect(answerWrite).toHaveBeenCalledTimes(2));
    expect(await answerWrite.mock.calls[1][0].json()).toMatchObject({ name: "Their edit", version: 4 });
  });

  it("offers no reload when the name is taken, since reloading would not help", async () => {
    answerWrite.mockResolvedValueOnce(problem(409, "role-name-taken", "A role named 'Night shift' already exists."));
    renderWithProviders(<RolesTab />);
    await openEditor();
    await save();

    expect(await screen.findByText("A role named 'Night shift' already exists.")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Reload role" })).not.toBeInTheDocument();
  });

  it("deletes a role after a confirmation", async () => {
    answerWrite.mockResolvedValueOnce(new Response(null, { status: 204 }));
    renderWithProviders(<RolesTab />);
    await userEvent.click(await screen.findByRole("button", { name: "Delete Night shift" }));
    expect(answerWrite).not.toHaveBeenCalled();
    await userEvent.click(within(await screen.findByRole("dialog")).getByRole("button", { name: "Delete" }));

    await waitFor(() => expect(answerWrite).toHaveBeenCalledTimes(1));
    expect(answerWrite.mock.calls[0][0].method).toBe("DELETE");
  });
});
