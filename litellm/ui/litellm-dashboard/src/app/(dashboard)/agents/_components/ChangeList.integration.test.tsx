import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { fireEvent, renderWithProviders, screen, testQueryClient, waitFor } from "@/../tests/test-utils";
import { ChangeList } from "./ChangeList";

const network = vi.fn<typeof fetch>();
const row = (id: string, extra: object = {}) => ({
  id,
  resource_id: "agent-1",
  agent_name: "Invoice reader",
  team_id: "team-1",
  kind: "proposal_edit",
  made_from: 2,
  version: null,
  restored_from: null,
  status: "proposed",
  created_by: "sam",
  created_at: "2026-09-01T12:00:00Z",
  decided_by: null,
  ...extra,
});
const page = (items: object[], next: string | null = null) => Response.json({ items, next_cursor: next });
const asked = () => network.mock.calls.map(([url]) => new URL(String(url), "http://localhost"));

beforeEach(() => {
  network.mockReset();
  vi.stubGlobal("fetch", network);
});

afterEach(() => {
  testQueryClient.clear();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("ChangeList", () => {
  it("names the agent, never by its ID, says who asked and opens the chosen change", async () => {
    const created = row("p2", { resource_id: "new-id", agent_name: null, kind: "proposal_create" });
    const deleted = row("p3", { resource_id: "gone-id", agent_name: null });
    network.mockResolvedValue(page([row("p1"), created, deleted]));
    const onSelect = vi.fn();
    renderWithProviders(<ChangeList admin={false} userId="alex" status="proposed" onSelect={onSelect} />);

    expect(screen.getByRole("status")).toHaveTextContent("Loading…");
    const first = await screen.findByRole("button", { name: /Invoice reader.*Edit/ });
    expect(screen.getByRole("row", { name: /Invoice reader/ })).toHaveTextContent(/Waiting for review.*sam/);
    expect(first).toHaveTextContent(/sam.*Sep 1, 2026/);
    expect(screen.getByRole("row", { name: /Invoice reader/ })).toHaveTextContent(/Waiting for review.*Sep 1, 2026$/);
    expect(screen.getByRole("button", { name: /^New agent/ })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /^Deleted agent.*Edit/ })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /new-id|gone-id/ })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Change|Date|By/ })).not.toBeInTheDocument();
    expect(asked()[0].pathname).toBe("/v1/change_requests");
    expect(Object.fromEntries(asked()[0].searchParams)).toEqual({ status: "proposed" });

    first.focus();
    await userEvent.setup().keyboard("{Enter}");
    expect(onSelect).toHaveBeenCalledExactlyOnceWith("p1", null);
  });

  const users = [
    { user_id: "sam", user_email: "sam@example.com" },
    { user_id: "sam-old", user_email: "old@example.com" },
    { user_id: "kim", user_email: null },
  ];
  const lookups = () => asked().filter((url) => url.pathname === "/user/list");
  const answering = (people: () => Response) =>
    network.mockImplementation(async (input) => {
      const url = new URL(String(input), "http://localhost");
      if (url.pathname === "/user/list") return people();
      return url.searchParams.has("cursor")
        ? page([row("p4", { created_by: "lee" })])
        : page([row("p1"), row("p2"), row("p3", { created_by: "kim" })], "next");
    });
  const authors = () => screen.getAllByRole("row", { name: /Invoice reader/ }).map((item) => item.textContent);

  it("shows an admin emails, asked once per page, and the ID of someone without one", async () => {
    answering(() => Response.json({ users }));
    renderWithProviders(<ChangeList admin userId="alex" onSelect={vi.fn()} />);

    await waitFor(() => expect(authors()[0]).toContain("sam@example.com"));
    expect(authors()[2]).toContain("kim");
    expect(lookups().map((url) => url.searchParams.get("user_ids"))).toEqual(["kim,sam"]);

    await userEvent.setup().click(screen.getByRole("button", { name: "Show more" }));
    await waitFor(() => expect(lookups().map((url) => url.searchParams.get("user_ids"))).toEqual(["kim,sam", "lee"]));
  });

  it("wraps a long author email inside a width limit, so it cannot push the date out of view", async () => {
    const email = "maximilian.alexander.featherstonehaugh+agent-change-requests@engineering.subsidiary.example.com";
    answering(() => Response.json({ users: [{ user_id: "sam", user_email: email }] }));
    renderWithProviders(<ChangeList admin userId="alex" onSelect={vi.fn()} />);

    const [stacked, column] = await screen.findAllByText(email);
    // Stacked under the title until the dialog is at its full width, where the column takes over.
    expect(stacked).toHaveClass("md:hidden");
    const cell = screen.getAllByRole("cell").find((item) => item.textContent === email);
    expect(cell).toHaveClass("hidden", "md:table-cell");
    expect(column).toHaveClass("max-w-44", "whitespace-normal", "wrap-anywhere");
  });

  it("shows IDs when the people cannot be looked up", async () => {
    answering(() => Response.json({ detail: "no" }, { status: 403 }));
    renderWithProviders(<ChangeList admin userId="alex" onSelect={vi.fn()} />);

    await screen.findAllByRole("button", { name: /Invoice reader/ });
    await waitFor(() => expect(testQueryClient.isFetching()).toBe(0));
    expect(authors()[0]).toContain("sam");
  });

  it("tells a member which requests are theirs and looks nobody up", async () => {
    answering(() => Response.json({ users }));
    renderWithProviders(<ChangeList admin={false} userId="sam" onSelect={vi.fn()} />);

    await screen.findAllByRole("button", { name: /Invoice reader/ });
    expect(authors()[0]).toContain("You");
    expect(lookups()).toEqual([]);
  });

  it("lists an agent's versions and hands over the newest one", async () => {
    const version = (id: string, number: number) =>
      row(id, { status: "deployed", kind: "admin_edit", version: number });
    network.mockResolvedValue(page([version("v3", 3), version("v2", 2)]));
    const onSelect = vi.fn();
    renderWithProviders(
      <ChangeList admin={false} userId="alex" status="deployed" resourceId="agent-1" onSelect={onSelect} />,
    );

    await userEvent.setup().click(await screen.findByRole("button", { name: /Version 2.*Edited by an admin/ }));

    expect(onSelect).toHaveBeenCalledExactlyOnceWith("v2", 3);
    expect(Object.fromEntries(asked()[0].searchParams)).toEqual({ status: "deployed", resource_id: "agent-1" });
  });

  it("opens a change once from any part of its row, and not while text is selected", async () => {
    network.mockResolvedValue(page([row("p1")]));
    const onSelect = vi.fn();
    renderWithProviders(<ChangeList admin={false} userId="alex" onSelect={onSelect} />);
    const user = userEvent.setup();
    const state = await screen.findByRole("cell", { name: "Waiting for review" });

    await user.click(state);
    expect(onSelect).toHaveBeenCalledExactlyOnceWith("p1", null);
    await user.click(screen.getByText("Invoice reader"));
    expect(onSelect).toHaveBeenCalledTimes(2);

    vi.spyOn(window, "getSelection").mockReturnValue({ isCollapsed: false } as Selection);
    fireEvent.click(state);
    expect(onSelect).toHaveBeenCalledTimes(2);
  });

  it("adds the next page under the first", async () => {
    network.mockResolvedValueOnce(page([row("p1")], "after-p1")).mockResolvedValueOnce(page([row("p2")]));
    const onSelect = vi.fn();
    renderWithProviders(<ChangeList admin={false} userId="alex" onSelect={onSelect} />);

    await userEvent.setup().click(await screen.findByRole("button", { name: "Show more" }));

    expect(await screen.findAllByRole("button", { name: /Invoice reader/ })).toHaveLength(2);
    expect(asked()[1].searchParams.get("cursor")).toBe("after-p1");
    expect(screen.queryByRole("button", { name: "Show more" })).not.toBeInTheDocument();
    expect(onSelect).not.toHaveBeenCalled();
  });

  it("says when there is nothing", async () => {
    network.mockResolvedValue(page([]));
    renderWithProviders(<ChangeList admin={false} userId="alex" status="proposed" onSelect={vi.fn()} />);

    expect(await screen.findByText("No changes here.")).toHaveAttribute("role", "status");
  });

  it("starts the list over after a refused page", async () => {
    const refused = { detail: { code: "invalid_page", message: "Reload the list to start again." } };
    network.mockResolvedValueOnce(Response.json(refused, { status: 400 })).mockResolvedValueOnce(page([row("p1")]));
    renderWithProviders(<ChangeList admin={false} userId="alex" onSelect={vi.fn()} />);

    expect(await screen.findByRole("alert")).toHaveTextContent("This list moved on. Reload it.");
    await userEvent.setup().click(screen.getByRole("button", { name: "Reload" }));

    expect(await screen.findByRole("button", { name: /Invoice reader/ })).toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it.each([
    ["no answer", () => Response.error()],
    ["a lost database", () => Response.json({ detail: { code: "store_unavailable" } }, { status: 503 })],
  ])("does not speak of saving when a read fails with %s", async (_, answer) => {
    network.mockImplementation(async () => answer());
    renderWithProviders(<ChangeList admin={false} userId="alex" onSelect={vi.fn()} />);

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("This could not be loaded. Try again.");
    expect(alert).not.toHaveTextContent("saved");
  });
});
