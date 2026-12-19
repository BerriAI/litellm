import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { fireEvent, renderWithProviders, testQueryClient } from "../../../../../../tests/test-utils";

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

const answerWrite = vi.fn<(request: Request) => Promise<Response>>();
const stored = vi.fn(() => [VIEWER, CUSTOM]);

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
