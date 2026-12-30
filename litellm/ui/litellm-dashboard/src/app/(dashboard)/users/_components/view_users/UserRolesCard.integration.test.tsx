import { act, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { renderWithProviders, testQueryClient } from "../../../../../../tests/test-utils";

import { toast } from "@/lib/toast";

import { UserRolesCard } from "./UserRolesCard";

const license = vi.hoisted(() => ({ premiumUser: true }));

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: () => ({ accessToken: "123", userId: "admin", userRole: "Admin", premiumUser: license.premiumUser }),
}));

const role = (role_id: string, name: string) => ({
  role_id,
  name,
  description: `About ${name}`,
  permissions: [],
  version: 1,
});

const assignment = (role_id: string, name: string | null) => ({
  role_id,
  name,
  known: name !== null,
  assigned_by: "root",
  created_at: "2026-12-18T10:00:00Z",
});

const problem = (status: number, detail: string, slug = "other") =>
  Response.json({ type: `urn:litellm:error:${slug}`, status, detail }, { status });

const held = vi.fn<() => Response>();
const listRoles = vi.fn<() => Response>();
const writes = vi.fn<(request: string) => void>();
const refusal = vi.fn<() => Response | undefined>();

const holding = (...roles: ReturnType<typeof assignment>[]) => Response.json({ roles });
const available = () =>
  Response.json({ roles: [role("mcp-viewer", "MCP Viewer"), role("mcp-auditor", "MCP Auditor")], permissions: [] });

describe("UserRolesCard", () => {
  beforeEach(() => {
    testQueryClient.clear();
    license.premiumUser = true;
    writes.mockReset();
    refusal.mockReset();
    held
      .mockReset()
      .mockImplementation(() => holding(assignment("mcp-viewer", "MCP Viewer"), assignment("gone", null)));
    listRoles.mockReset().mockImplementation(available);
    vi.stubGlobal("fetch", async (request: Request) => {
      const { pathname } = new URL(request.url);
      if (request.method !== "GET") {
        writes(`${request.method} ${pathname}`);
        return refusal() ?? new Response(null, { status: 204 });
      }
      return pathname.endsWith("/management/v1/roles") ? listRoles() : held();
    });
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("shows that it is loading and then that the user has no roles", async () => {
    held.mockImplementation(() => holding());
    renderWithProviders(<UserRolesCard userId="ann" />);
    expect(screen.getByRole("status", { name: "Loading roles" })).toBeInTheDocument();
    expect(screen.queryByText("No roles assigned")).not.toBeInTheDocument();

    expect(await screen.findByText("No roles assigned")).toBeInTheDocument();
    await waitFor(() => expect(screen.getByRole("button", { name: "Add Role" })).toBeEnabled());
    expect(screen.queryByText(/No roles exist yet/)).not.toBeInTheDocument();
  });

  it("points to where roles are made when none exist", async () => {
    held.mockImplementation(() => holding());
    listRoles.mockImplementation(() => Response.json({ roles: [], templates: [], permissions: [] }));
    renderWithProviders(<UserRolesCard userId="ann" />);

    expect(await screen.findByText(/Create one in the Roles tab under Internal Users/)).toBeInTheDocument();
    expect(screen.queryByText("No roles assigned")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Add Role" })).toBeDisabled();
  });

  it("still shows a held role for removal when no roles exist", async () => {
    held.mockImplementation(() => holding(assignment("gone", null)));
    listRoles.mockImplementation(() => Response.json({ roles: [], templates: [], permissions: [] }));
    renderWithProviders(<UserRolesCard userId="ann" />);

    expect(await screen.findByRole("button", { name: "Remove gone" })).toBeInTheDocument();
    await waitFor(() => expect(listRoles).toHaveBeenCalled());
    await act(async () => {});
    expect(screen.queryByText(/No roles exist yet/)).not.toBeInTheDocument();
  });

  it("says why it may not show the roles and offers to try again", async () => {
    held.mockReturnValueOnce(problem(403, "Only proxy admins can manage roles."));
    renderWithProviders(<UserRolesCard userId="ann" />);

    expect(await screen.findByRole("alert")).toHaveTextContent("Only proxy admins can manage roles.");
    expect(screen.getByRole("button", { name: "Add Role" })).toBeDisabled();
    await userEvent.click(screen.getByRole("button", { name: "Retry" }));

    expect(await screen.findByRole("button", { name: "Remove MCP Viewer" })).toBeInTheDocument();
  });

  it("adds a role the user does not hold yet, from the keyboard, and shows it", async () => {
    const user = userEvent.setup();
    renderWithProviders(<UserRolesCard userId="ann" />);
    expect(await screen.findByText("MCP Viewer")).toBeInTheDocument();
    held.mockImplementation(() => holding(assignment("mcp-auditor", "MCP Auditor")));

    screen.getByRole("button", { name: "Add Role" }).focus();
    await user.keyboard("{Enter}");
    expect(await screen.findByRole("menuitem", { name: /MCP Auditor/ })).toBeInTheDocument();
    expect(screen.queryByRole("menuitem", { name: /MCP Viewer/ })).not.toBeInTheDocument();
    await user.click(screen.getByRole("menuitem", { name: /MCP Auditor/ }));

    await waitFor(() => expect(writes).toHaveBeenCalledWith("PUT /management/v1/users/ann/roles/mcp-auditor"));
    expect(await screen.findByRole("button", { name: "Remove MCP Auditor" })).toBeInTheDocument();
  });

  it("gives nothing for a letter typed on the closed picker", async () => {
    const user = userEvent.setup();
    renderWithProviders(<UserRolesCard userId="ann" />);
    await screen.findByRole("button", { name: "Remove MCP Viewer" });
    const add = screen.getByRole("button", { name: "Add Role" });
    await waitFor(() => expect(add).toBeEnabled());
    add.focus();
    await user.keyboard("m");
    await act(async () => {});

    expect(writes).not.toHaveBeenCalled();
  });

  it("shows why a role could not be added", async () => {
    const fromError = vi.spyOn(toast, "fromError");
    refusal.mockReturnValue(problem(503, "LiteLLM could not reach the stored roles. Try again."));
    const user = userEvent.setup();
    renderWithProviders(<UserRolesCard userId="ann" />);
    await user.click(await screen.findByRole("button", { name: "Add Role" }));
    await user.click(await screen.findByRole("menuitem", { name: /MCP Auditor/ }));

    await waitFor(() => expect(fromError).toHaveBeenCalledTimes(1));
    expect(String(fromError.mock.calls[0][0])).toContain("could not reach the stored roles");
  });

  it("says once that access was lost, above the list it can no longer read again", async () => {
    refusal.mockImplementation(() => {
      held.mockImplementation(() => problem(403, "Only proxy admins can manage roles."));
      listRoles.mockImplementation(() => problem(403, "Only proxy admins can manage roles."));
      return problem(403, "Only proxy admins can manage roles.");
    });
    renderWithProviders(<UserRolesCard userId="ann" />);
    await userEvent.click(await screen.findByRole("button", { name: "Remove MCP Viewer" }));

    await waitFor(() => expect(screen.getByRole("button", { name: "Remove MCP Viewer" })).toBeEnabled());
    expect(screen.getAllByRole("alert").filter((alert) => alert.textContent?.includes("Failed to load"))).toHaveLength(
      1,
    );
  });

  it("stops offering a role that turns out to be deleted", async () => {
    const fromError = vi.spyOn(toast, "fromError");
    refusal.mockReturnValue(problem(404, "No role has the id 'mcp-auditor'.", "role-not-found"));
    const user = userEvent.setup();
    renderWithProviders(<UserRolesCard userId="ann" />);
    await user.click(await screen.findByRole("button", { name: "Add Role" }));
    const offered = await screen.findByRole("menuitem", { name: /MCP Auditor/ });
    listRoles.mockImplementation(() => Response.json({ roles: [role("mcp-viewer", "MCP Viewer")], permissions: [] }));
    await user.click(offered);

    await waitFor(() => expect(screen.getByRole("button", { name: "Add Role" })).toBeDisabled());
    expect(fromError).toHaveBeenCalledWith(new Error("This role no longer exists."));
  });

  it("says why there are no roles to choose from and tries again", async () => {
    listRoles.mockReturnValueOnce(problem(503, "Roles are down."));
    renderWithProviders(<UserRolesCard userId="ann" />);

    expect(await screen.findByRole("alert")).toHaveTextContent("Roles are down.");
    expect(screen.getByRole("button", { name: "Remove MCP Viewer" })).toBeEnabled();
    await userEvent.click(screen.getByRole("button", { name: "Retry" }));

    await waitFor(() => expect(screen.getByRole("button", { name: "Add Role" })).toBeEnabled());
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("without a license says why no role can be added and still removes one", async () => {
    license.premiumUser = false;
    renderWithProviders(<UserRolesCard userId="ann" />);

    const add = await screen.findByRole("button", { name: "Add Role" });
    expect(add).toBeDisabled();
    expect(add).toHaveAccessibleDescription("Adding a role needs an enterprise license.");
    await userEvent.click(await screen.findByRole("button", { name: "Remove MCP Viewer" }));

    await waitFor(() => expect(writes).toHaveBeenCalledWith("DELETE /management/v1/users/ann/roles/mcp-viewer"));
  });

  it("can remove a role that no longer exists", async () => {
    renderWithProviders(<UserRolesCard userId="ann" />);
    expect(await screen.findByText("Not available")).toBeInTheDocument();

    await userEvent.click(screen.getByRole("button", { name: "Remove gone" }));

    await waitFor(() => expect(writes).toHaveBeenCalledWith("DELETE /management/v1/users/ann/roles/gone"));
  });

  it.each([".", ".."])("does not treat a route segment %s as an assignment list", async (userId) => {
    renderWithProviders(<UserRolesCard userId={userId} />);
    expect(await screen.findByRole("alert")).toHaveTextContent("Roles cannot be managed for this user ID.");
    expect(screen.queryByRole("button", { name: /Remove/ })).not.toBeInTheDocument();
    expect(writes).not.toHaveBeenCalled();
  });
});
