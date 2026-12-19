import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { renderWithProviders, testQueryClient } from "../../../../../../tests/test-utils";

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
