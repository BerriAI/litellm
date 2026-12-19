import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { renderWithProviders, testQueryClient } from "../../../../../../tests/test-utils";

import { toast } from "@/lib/toast";

import { UserRolesCard } from "./UserRolesCard";

const role = (role_id: string, name: string) => ({
  role_id,
  name,
  description: `About ${name}`,
  permissions: [],
  unknown_permissions: [],
  built_in: true,
});

const assignment = (role_id: string, name: string | null) => ({
  role_id,
  name,
  known: name !== null,
  assigned_by: "root",
  created_at: "2026-12-18T10:00:00Z",
});

const held = vi.fn(() => [assignment("mcp-viewer", "MCP Viewer"), assignment("gone", null)]);
const listRoles = vi.fn(() =>
  Response.json({ roles: [role("mcp-viewer", "MCP Viewer"), role("mcp-auditor", "MCP Auditor")], permissions: [] }),
);
const writes = vi.fn<(request: string) => void>();
const refusal = vi.fn<() => Response | undefined>();

describe("UserRolesCard", () => {
  beforeEach(() => {
    testQueryClient.clear();
    writes.mockReset();
    refusal.mockReset();
    held.mockReset().mockReturnValue([assignment("mcp-viewer", "MCP Viewer"), assignment("gone", null)]);
    vi.stubGlobal("fetch", async (request: Request) => {
      const { pathname } = new URL(request.url);
      if (request.method !== "GET") {
        writes(`${request.method} ${pathname}`);
        return refusal() ?? new Response(null, { status: 204 });
      }
      return pathname.endsWith("/management/v1/roles") ? listRoles() : Response.json({ roles: held() });
    });
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("adds a role the user does not hold yet and shows it", async () => {
    const user = userEvent.setup();
    renderWithProviders(<UserRolesCard userId="ann" />);
    expect(await screen.findByText("MCP Viewer")).toBeInTheDocument();
    held.mockReturnValue([assignment("mcp-auditor", "MCP Auditor")]);

    await user.click(screen.getByRole("combobox", { name: "Add a role" }));
    expect(await screen.findByRole("option", { name: /MCP Auditor/ })).toBeInTheDocument();
    expect(screen.queryByRole("option", { name: /MCP Viewer/ })).not.toBeInTheDocument();
    await user.click(screen.getByRole("option", { name: /MCP Auditor/ }));

    await waitFor(() => expect(writes).toHaveBeenCalledWith("PUT /management/v1/users/ann/roles/mcp-auditor"));
    expect(await screen.findByRole("button", { name: "Remove MCP Auditor" })).toBeInTheDocument();
  });

  it("shows why a role could not be added", async () => {
    const fromError = vi.spyOn(toast, "fromError");
    refusal.mockReturnValue(Response.json({ detail: { error: "Roles need a license." } }, { status: 403 }));
    const user = userEvent.setup();
    renderWithProviders(<UserRolesCard userId="ann" />);
    await user.click(await screen.findByRole("combobox", { name: "Add a role" }));
    await user.click(await screen.findByRole("option", { name: /MCP Auditor/ }));

    await waitFor(() => expect(fromError).toHaveBeenCalledTimes(1));
    expect(String(fromError.mock.calls[0][0])).toContain("Roles need a license.");
  });

  it("says why there are no roles to choose from and tries again", async () => {
    listRoles.mockReturnValueOnce(Response.json({ detail: { error: "Roles are down." } }, { status: 503 }));
    renderWithProviders(<UserRolesCard userId="ann" />);

    expect(await screen.findByRole("alert")).toHaveTextContent("Roles are down.");
    expect(screen.getByRole("button", { name: "Remove MCP Viewer" })).toBeEnabled();
    await userEvent.click(screen.getByRole("button", { name: "Retry" }));

    await waitFor(() => expect(screen.getByRole("combobox", { name: "Add a role" })).toBeEnabled());
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("can remove a role that no longer exists", async () => {
    renderWithProviders(<UserRolesCard userId="ann" />);
    expect(await screen.findByText("Not available")).toBeInTheDocument();

    await userEvent.click(screen.getByRole("button", { name: "Remove gone" }));

    await waitFor(() => expect(writes).toHaveBeenCalledWith("DELETE /management/v1/users/ann/roles/gone"));
  });
});
