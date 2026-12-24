import { act, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { renderWithProviders, testQueryClient } from "../../../../../../tests/test-utils";

import { shouldRetry } from "@/contexts/ReactQueryProvider";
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
  permissions: ["mcp.server.connection.update"],
  unknown_permissions: ["mcp.from.a.newer.release"],
  built_in: false,
  version: 3,
};

const problem = (status: number, detail: string, slug = "other") => {
  const body = { type: `urn:litellm:error:${slug}`, title: "x", status, detail };
  return Response.json(body, { status });
};

const answerWrite = vi.fn<(request: Request) => Response | Promise<Response>>();
const stored = vi.fn(() => [VIEWER, CUSTOM]);

const openMenu = async (name: string) =>
  userEvent.click(await screen.findByRole("button", { name: `Open actions for ${name}` }));

const choose = async (action: string, name = "Night shift") => {
  await openMenu(name);
  await userEvent.click(await screen.findByRole("menuitem", { name: action }));
};

const confirmDelete = async () => {
  await choose("Delete");
  expect(answerWrite).not.toHaveBeenCalled();
  await userEvent.click(within(await screen.findByRole("dialog")).getByRole("button", { name: "Delete" }));
};

describe("RolesTab", () => {
  beforeEach(() => {
    testQueryClient.clear();
    stored.mockReset().mockReturnValue([VIEWER, CUSTOM]);
    answerWrite.mockReset().mockImplementation(() => new Response(null, { status: 204 }));
    vi.stubGlobal(
      "fetch",
      vi.fn(async (request: Request) =>
        request.method === "GET" ? Response.json({ roles: stored(), permissions: PERMISSIONS }) : answerWrite(request),
      ),
    );
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("lists every role with its type and a count of permissions by area", async () => {
    renderWithProviders(<RolesTab />);

    expect(await screen.findByRole("row", { name: /MCP Viewer.*Built in MCP servers \(1\)/ })).toBeInTheDocument();
    expect(screen.getByRole("row", { name: /Night shift.*Custom MCP servers \(1\), Other \(1\)/ })).toBeInTheDocument();
  });

  it("offers only View on a built-in role", async () => {
    renderWithProviders(<RolesTab />);
    await openMenu("MCP Viewer");

    expect((await screen.findAllByRole("menuitem")).map((item) => item.textContent)).toEqual(["View"]);
  });

  it("keeps an open role in step with the list, and closes it once the role is gone", async () => {
    renderWithProviders(<RolesTab />);
    await userEvent.click(await screen.findByRole("button", { name: /^Night shift/ }));
    const view = within(await screen.findByRole("dialog", { name: "Night shift" }));

    stored.mockReturnValue([VIEWER, { ...CUSTOM, permissions: ["mcp.server.read"], unknown_permissions: [] }]);
    await act(() => testQueryClient.refetchQueries());
    expect(await view.findByText("mcp.server.read")).toBeInTheDocument();
    expect(view.queryByText("mcp.server.connection.update")).not.toBeInTheDocument();

    stored.mockReturnValue([VIEWER]);
    await act(() => testQueryClient.refetchQueries());
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
  });

  it("opens a role from its name, saying what each permission allows", async () => {
    renderWithProviders(<RolesTab />);
    await userEvent.click(await screen.findByRole("button", { name: /^Night shift/ }));

    const view = within(await screen.findByRole("dialog", { name: "Night shift" }));
    expect(view.getAllByRole("heading", { level: 4 }).map((area) => area.textContent)).toEqual([
      "MCP servers",
      "Other",
    ]);
    expect(view.getAllByRole("listitem").map((item) => item.textContent)).toEqual([
      "Change where a server connects Trustedmcp.server.connection.update",
      "Added by a newer LiteLLM versionmcp.from.a.newer.release",
    ]);
  });

  it("lists a role's permissions in the server's order and explains Trusted only when one is", async () => {
    stored.mockReturnValue([{ ...CUSTOM, permissions: ["mcp.server.connection.update", "mcp.server.read"] }, VIEWER]);
    renderWithProviders(<RolesTab />);
    await userEvent.click(await screen.findByRole("button", { name: /^Night shift/ }));

    const view = within(await screen.findByRole("dialog", { name: "Night shift" }));
    expect(view.getByText(/^Trusted permissions give/)).toBeInTheDocument();
    expect(view.getAllByRole("listitem")[0]).toHaveTextContent("mcp.server.read");
    await userEvent.click(view.getByRole("button", { name: "Close" }));
    await userEvent.click(await screen.findByRole("button", { name: /^MCP Viewer/ }));

    const viewer = within(await screen.findByRole("dialog", { name: "MCP Viewer" }));
    expect(viewer.queryByText(/^Trusted permissions give/)).not.toBeInTheDocument();
  });

  it("names the role and what it is for before deleting it", async () => {
    renderWithProviders(<RolesTab />);
    await choose("Delete");

    const shown = within(await screen.findByRole("dialog")).getAllByRole("definition");
    expect(shown.map((value) => value.textContent)).toEqual(["Night shift", "Sees servers"]);
  });

  it("deletes a role after a confirmation and drops its row", async () => {
    renderWithProviders(<RolesTab />);
    await screen.findByRole("row", { name: /Night shift/ });
    stored.mockReturnValue([VIEWER]);
    await confirmDelete();

    await waitFor(() => expect(screen.queryByRole("row", { name: /Night shift/ })).not.toBeInTheDocument());
    expect(answerWrite).toHaveBeenCalledOnce();
    const request = answerWrite.mock.calls[0][0];
    expect([request.method, new URL(request.url).pathname]).toEqual(["DELETE", "/management/v1/roles/r1"]);
  });

  it("says when the list on screen could not be read again, and tries again", async () => {
    renderWithProviders(<RolesTab />);
    await screen.findByRole("row", { name: /Night shift/ });
    vi.mocked(fetch).mockResolvedValueOnce(problem(403, "Only proxy admins can manage roles."));
    await act(() => testQueryClient.refetchQueries());

    expect(await screen.findByRole("alert")).toHaveTextContent("Only proxy admins can manage roles.");
    await userEvent.click(screen.getByRole("button", { name: "Retry" }));
    await waitFor(() => expect(screen.queryByRole("alert")).not.toBeInTheDocument());
    expect(screen.getByRole("row", { name: /Night shift/ })).toBeInTheDocument();
  });

  describe("with the retries the dashboard runs with", () => {
    const defaults = testQueryClient.getDefaultOptions();
    const rolesGoDown = () => {
      stored.mockImplementation(() => {
        throw new TypeError("Failed to fetch");
      });
      return problem(503, "Roles are down.");
    };

    beforeEach(() => {
      testQueryClient.setDefaultOptions({ ...defaults, queries: { ...defaults.queries, retry: shouldRetry } });
    });

    afterEach(() => {
      testQueryClient.setDefaultOptions(defaults);
    });

    it("closes the delete dialog on a failure without waiting for the list to be read again", async () => {
      answerWrite.mockImplementation(rolesGoDown);
      renderWithProviders(<RolesTab />);
      await confirmDelete();

      await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    });
  });

  it("keeps a role someone still holds and says why", async () => {
    const error = vi.spyOn(toast, "error").mockClear();
    const held = "Users still hold this role. Remove it from them first.";
    answerWrite.mockReturnValue(problem(409, held, "role-in-use"));
    renderWithProviders(<RolesTab />);
    await confirmDelete();

    await waitFor(() => expect(error).toHaveBeenCalledWith("Role not deleted", { description: held }));
    expect(screen.getByRole("row", { name: /Night shift/ })).toBeInTheDocument();
  });

  it("drops a role that was already deleted, as after a lost reply", async () => {
    const fromError = vi.spyOn(toast, "fromError");
    answerWrite.mockReturnValue(problem(404, "No role has the id 'r1'.", "role-not-found"));
    renderWithProviders(<RolesTab />);
    await screen.findByRole("row", { name: /Night shift/ });
    stored.mockReturnValue([VIEWER]);
    await confirmDelete();

    await waitFor(() => expect(screen.queryByRole("row", { name: /Night shift/ })).not.toBeInTheDocument());
    expect(fromError).toHaveBeenCalledWith(new Error("This role no longer exists."));
  });
});
