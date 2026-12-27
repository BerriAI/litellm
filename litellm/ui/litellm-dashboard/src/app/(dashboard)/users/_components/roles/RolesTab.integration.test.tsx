import { act, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { fireEvent, renderWithProviders, testQueryClient } from "../../../../../../tests/test-utils";

import { shouldRetry } from "@/contexts/ReactQueryProvider";
import { toast } from "@/lib/toast";

import { RolesTab } from "./RolesTab";

const license = vi.hoisted(() => ({ premiumUser: true }));

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: () => ({ accessToken: "123", userId: "admin", userRole: "Admin", premiumUser: license.premiumUser }),
}));

const PERMISSIONS = [
  { name: "mcp.server.read", description: "See every MCP server", trusted: false },
  { name: "mcp.server.connection.update", description: "Change where a server connects", trusted: true },
];

const VIEWER = {
  role_id: "r0",
  name: "MCP Viewer",
  description: "Sees servers",
  permissions: ["mcp.server.read"],
  unknown_permissions: [],
  version: 1,
};

const CUSTOM = {
  ...VIEWER,
  role_id: "r1",
  name: "Night shift",
  permissions: ["mcp.server.connection.update"],
  unknown_permissions: ["mcp.from.a.newer.release"],
  version: 3,
};

const TEMPLATES = [
  { name: "MCP Viewer", description: "Sees every server", permissions: ["mcp.server.read"] },
  { name: "MCP Admin", description: "Changes servers", permissions: ["mcp.server.connection.update"] },
];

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

const openEditor = async () => {
  await choose("Edit");
  return screen.findByRole("dialog", { name: "Edit Role" });
};

const save = () => userEvent.click(screen.getByRole("button", { name: "Save" }));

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
        request.method === "GET"
          ? Response.json({ roles: stored(), templates: TEMPLATES, permissions: PERMISSIONS })
          : answerWrite(request),
      ),
    );
    license.premiumUser = true;
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("lists every role with a count of permissions by area", async () => {
    renderWithProviders(<RolesTab />);

    expect(await screen.findByRole("row", { name: /MCP Viewer.*MCP servers \(1\)/ })).toBeInTheDocument();
    expect(screen.getByRole("row", { name: /Night shift.*MCP servers \(1\), Other \(1\)/ })).toBeInTheDocument();
  });

  it("says what a role is on an empty list, with the one Create Role button", async () => {
    stored.mockReturnValue([]);
    renderWithProviders(<RolesTab />);

    expect(await screen.findByText(/^A role is a set of permissions/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Create Role" }));
    expect(await screen.findByRole("dialog", { name: "Create Role" })).toBeInTheDocument();
  });

  it("fills a new role from the chosen template, refills it on another choice and saves what is shown", async () => {
    stored.mockReturnValue([]);
    renderWithProviders(<RolesTab />);
    await screen.findByText("No roles yet");
    await userEvent.click(screen.getByRole("button", { name: "Create Role" }));
    const startFrom = await screen.findByRole("combobox", { name: "Start from" });
    expect(startFrom).toHaveTextContent("Blank");
    const pick = async (option: string) => {
      await userEvent.click(startFrom);
      await userEvent.click(await screen.findByRole("option", { name: option }));
    };
    const name = screen.getByRole("textbox", { name: "Name" });
    const description = screen.getByRole("textbox", { name: "Description" });
    const read = () => screen.getByRole("checkbox", { name: "See every MCP server" });
    const change = () => screen.getByRole("checkbox", { name: "Change where a server connects" });

    await pick("MCP Viewer");
    expect([name, description].map((field) => (field as HTMLInputElement).value)).toEqual([
      "MCP Viewer",
      "Sees every server",
    ]);
    expect(read()).toBeChecked();
    fireEvent.change(name, { target: { value: "Typed over" } });
    await userEvent.click(read());
    await pick("MCP Viewer");
    expect(name).toHaveValue("Typed over");
    expect(read()).not.toBeChecked();
    await pick("MCP Admin");
    expect(name).toHaveValue("MCP Admin");
    expect(read()).not.toBeChecked();
    expect(change()).toBeChecked();
    await pick("Blank");
    expect(name).toHaveValue("");
    expect(change()).not.toBeChecked();

    await pick("MCP Viewer");
    fireEvent.change(name, { target: { value: "My viewers" } });
    await save();
    await waitFor(() => expect(answerWrite).toHaveBeenCalledOnce());
    expect(await answerWrite.mock.calls[0][0].json()).toEqual({
      name: "My viewers",
      description: "Sees every server",
      permissions: ["mcp.server.read"],
    });
  });

  it("offers no template when editing a saved role", async () => {
    renderWithProviders(<RolesTab />);
    await openEditor();

    expect(screen.queryByRole("combobox", { name: "Start from" })).not.toBeInTheDocument();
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

  it("keeps a pending save visible until it completes", async () => {
    const pending = Promise.withResolvers<Response>();
    answerWrite.mockReturnValueOnce(pending.promise);
    renderWithProviders(<RolesTab />);
    await openEditor();
    await save();
    expect(screen.getByRole("button", { name: "Cancel" })).toBeDisabled();
    await userEvent.keyboard("{Escape}");
    expect(screen.getByRole("dialog")).toBeInTheDocument();
    pending.resolve(problem(409, "Reload this version.", "role-changed"));
    expect(
      await screen.findByText(
        "This role changed while you were editing it. Reloading replaces what you typed with the saved version.",
      ),
    ).toBeInTheDocument();
  });

  it("locks Start from while a new role is being saved", async () => {
    const pending = Promise.withResolvers<Response>();
    answerWrite.mockReturnValueOnce(pending.promise);
    stored.mockReturnValue([]);
    renderWithProviders(<RolesTab />);
    await screen.findByText("No roles yet");
    await userEvent.click(screen.getByRole("button", { name: "Create Role" }));
    const startFrom = await screen.findByRole("combobox", { name: "Start from" });
    await userEvent.click(startFrom);
    await userEvent.click(await screen.findByRole("option", { name: "MCP Viewer" }));
    await save();

    await waitFor(() => expect(startFrom).toBeDisabled());
    pending.resolve(new Response(null, { status: 204 }));
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
  });

  it("sends one write for two clicks that land before the button is disabled", async () => {
    const clickTwice = (button: HTMLElement) =>
      act(async () => {
        button.click();
        button.click();
      });
    renderWithProviders(<RolesTab />);
    await openEditor();
    await clickTwice(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());

    await choose("Delete");
    await clickTwice(within(await screen.findByRole("dialog")).getByRole("button", { name: "Delete" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());

    expect(answerWrite.mock.calls.map(([request]) => request.method)).toEqual(["PUT", "DELETE"]);
  });

  it("creates a role from the chosen permissions and marks the trusted one", async () => {
    renderWithProviders(<RolesTab />);
    await userEvent.click(await screen.findByRole("button", { name: "Create Role" }));
    const picker = await screen.findByRole("group", { name: "Permissions" });
    expect(within(picker).getAllByText("Trusted")).toHaveLength(1);

    fireEvent.change(screen.getByRole("textbox", { name: "Name" }), { target: { value: " Connectors " } });
    await userEvent.click(within(picker).getByRole("checkbox", { name: "Change where a server connects" }));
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

  it("asks for a name and a permission before saving", async () => {
    renderWithProviders(<RolesTab />);
    await userEvent.click(await screen.findByRole("button", { name: "Create Role" }));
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
      permissions: ["mcp.server.connection.update", "mcp.from.a.newer.release"],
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

  it("saves the version it was loaded at after a refresh brings a newer one", async () => {
    renderWithProviders(<RolesTab />);
    await openEditor();
    stored.mockReturnValue([VIEWER, { ...CUSTOM, name: "Their edit", version: 4 }]);
    await act(() => testQueryClient.refetchQueries());
    expect(await screen.findByRole("row", { name: /Their edit/, hidden: true })).toBeInTheDocument();
    fireEvent.change(screen.getByRole("textbox", { name: "Name" }), { target: { value: "Late shift" } });
    await save();

    await waitFor(() => expect(answerWrite).toHaveBeenCalledOnce());
    expect(await answerWrite.mock.calls[0][0].json()).toMatchObject({ name: "Late shift", version: 3 });
  });

  it("ignores a missing role from a dismissed editor's reload after another dialog opens", async () => {
    answerWrite.mockResolvedValueOnce(problem(409, "Reload this version.", "role-changed"));
    renderWithProviders(<RolesTab />);
    await openEditor();
    await save();

    const reload = Promise.withResolvers<Response>();
    vi.mocked(fetch).mockReturnValueOnce(reload.promise);
    await userEvent.click(await screen.findByRole("button", { name: "Reload Role" }));
    expect(screen.getByRole("button", { name: "Save" })).toBeDisabled();
    await userEvent.click(screen.getByRole("button", { name: "Cancel" }));
    await userEvent.click(screen.getByRole("button", { name: "Create Role" }));
    const name = screen.getByRole("textbox", { name: "Name" });
    fireEvent.change(name, { target: { value: "New role" } });

    reload.resolve(Response.json({ roles: [VIEWER], permissions: PERMISSIONS }));
    await waitFor(() => expect(screen.queryByText("Night shift")).not.toBeInTheDocument());
    expect(screen.getByRole("textbox", { name: "Name" })).toHaveValue("New role");
  });

  it("keeps what was typed when the role cannot be reloaded", async () => {
    const fromError = vi.spyOn(toast, "fromError");
    answerWrite.mockResolvedValueOnce(problem(409, "This role changed while you were editing it.", "role-changed"));
    renderWithProviders(<RolesTab />);
    await openEditor();
    const name = screen.getByRole("textbox", { name: "Name" });
    fireEvent.change(name, { target: { value: "My edit" } });
    await save();

    stored.mockImplementation(() => {
      throw new Error("network down");
    });
    await userEvent.click(await screen.findByRole("button", { name: "Reload Role" }));

    await waitFor(() => expect(fromError).toHaveBeenCalledTimes(1));
    expect(name).toHaveValue("My edit");
    expect(screen.getByRole("button", { name: "Reload Role" })).toBeInTheDocument();
  });

  it("keeps the form when someone else changed the role, and reloads it on request", async () => {
    answerWrite.mockResolvedValueOnce(problem(409, "This role changed while you were editing it.", "role-changed"));
    renderWithProviders(<RolesTab />);
    const dialog = await openEditor();
    const name = screen.getByRole("textbox", { name: "Name" });
    fireEvent.change(name, { target: { value: "My edit" } });
    await save();

    expect(
      await within(dialog).findByText(
        "This role changed while you were editing it. Reloading replaces what you typed with the saved version.",
      ),
    ).toBeInTheDocument();
    expect(name).toHaveValue("My edit");

    stored.mockReturnValue([VIEWER, { ...CUSTOM, name: "Their edit", version: 4 }]);
    await userEvent.click(screen.getByRole("button", { name: "Reload Role" }));
    await waitFor(() => expect(name).toHaveValue("Their edit"));
    await save();

    await waitFor(() => expect(answerWrite).toHaveBeenCalledTimes(2));
    expect(await answerWrite.mock.calls[1][0].json()).toMatchObject({ name: "Their edit", version: 4 });
  });

  it("says a role someone else deleted is gone when it is saved, and lists the roles again", async () => {
    answerWrite.mockImplementationOnce(() => {
      stored.mockReturnValue([VIEWER]);
      return problem(404, "No role has the id 'r1'.", "role-not-found");
    });
    renderWithProviders(<RolesTab />);
    const dialog = await openEditor();
    await save();

    expect(await within(dialog).findByText("This role no longer exists.")).toBeInTheDocument();
    await waitFor(() =>
      expect(screen.queryByRole("row", { name: /Night shift/, hidden: true })).not.toBeInTheDocument(),
    );
    expect(screen.queryByRole("button", { name: "Reload Role" })).not.toBeInTheDocument();
  });

  it("offers no reload when the name is taken, since reloading would not help", async () => {
    answerWrite.mockResolvedValueOnce(problem(409, "A role named 'Night shift' already exists.", "role-name-taken"));
    renderWithProviders(<RolesTab />);
    await openEditor();
    await save();

    expect(await screen.findByText("A role named 'Night shift' already exists.")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Reload Role" })).not.toBeInTheDocument();
  });

  it("shows the role after a create whose reply was lost", async () => {
    answerWrite.mockImplementationOnce(() => {
      stored.mockReturnValue([VIEWER, CUSTOM, { ...CUSTOM, role_id: "r2", name: "Connectors" }]);
      throw new TypeError("Failed to fetch");
    });
    renderWithProviders(<RolesTab />);
    await userEvent.click(await screen.findByRole("button", { name: "Create Role" }));
    fireEvent.change(screen.getByRole("textbox", { name: "Name" }), { target: { value: "Connectors" } });
    await userEvent.click(screen.getByRole("checkbox", { name: "See every MCP server" }));
    await save();

    await userEvent.click(within(screen.getByRole("dialog")).getByRole("button", { name: "Cancel" }));
    expect(await screen.findByRole("row", { name: /Connectors/ })).toBeInTheDocument();
  });

  it("without a license says why Create is disabled and leaves Edit and Delete enabled", async () => {
    license.premiumUser = false;
    renderWithProviders(<RolesTab />);

    const create = await screen.findByRole("button", { name: "Create Role" });
    expect(create).toBeDisabled();
    expect(create).toHaveAccessibleDescription("Creating a role needs an enterprise license.");
    await openMenu("Night shift");
    expect(await screen.findByRole("menuitem", { name: "Edit" })).not.toHaveAttribute("aria-disabled", "true");
    expect(screen.getByRole("menuitem", { name: "Delete" })).not.toHaveAttribute("aria-disabled", "true");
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

    it("says why a save failed without waiting for the list to be read again", async () => {
      answerWrite.mockImplementation(rolesGoDown);
      renderWithProviders(<RolesTab />);
      await openEditor();
      await save();

      expect(await within(screen.getByRole("dialog")).findByText("Roles are down.")).toBeInTheDocument();
      expect(screen.getByRole("button", { name: "Cancel" })).toBeEnabled();
    });

    it("closes the delete dialog on a failure without waiting for the list to be read again", async () => {
      answerWrite.mockImplementation(rolesGoDown);
      renderWithProviders(<RolesTab />);
      await confirmDelete();

      await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    });
  });

  it("moves to the permissions when they are all that is missing", async () => {
    renderWithProviders(<RolesTab />);
    await userEvent.click(await screen.findByRole("button", { name: "Create Role" }));
    fireEvent.change(screen.getByRole("textbox", { name: "Name" }), { target: { value: "Connectors" } });
    await save();

    await waitFor(() => expect(screen.getByRole("group", { name: "Permissions" })).toHaveFocus());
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
