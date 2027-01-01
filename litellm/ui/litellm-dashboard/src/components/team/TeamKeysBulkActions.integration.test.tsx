import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { KeyResponse } from "../key_team_helpers/key_list";
import { chooseSelectOption, renderWithProviders, testQueryClient } from "../../../tests/test-utils";
import { TeamVirtualKeysTable } from "./TeamVirtualKeysTable";

vi.unmock("@/app/(dashboard)/hooks/useAuthorized");
vi.mock("next/navigation", () => ({
  usePathname: () => "/ui/teams/",
  useRouter: () => ({ push: vi.fn() }),
}));

const PAGE_SIZE = 50;
const makeKeys = (count: number) =>
  Array.from({ length: count }, (_, index) => ({
    token: `hashed-token-${index}`,
    key_alias: `student-${index}`,
    user_id: `user-${index}`,
    team_id: "course-1",
    models: [],
    spend: 0,
    max_budget: 100,
  })) satisfies Partial<KeyResponse>[];

const installApi = (rows: readonly Partial<KeyResponse>[] = makeKeys(3)) => {
  const posts = vi.fn<(path: string, body: unknown) => Response>(() => Response.json({}));
  const responses: Record<string, unknown> = {
    "/ui/litellm-runtime-config.json": {},
    "/litellm/.well-known/litellm-ui-config": {
      server_root_path: "/",
      proxy_base_url: null,
      gateway_base_url: null,
      admin_ui_disabled: false,
    },
    "/management/v1/users/me": { user_id: "admin-1", user_email: "admin@example.com", user_role: "internal_user" },
    "/get/ui_settings": { values: {} },
  };
  const fetch: typeof globalThis.fetch = async (input, init) => {
    const request =
      input instanceof Request ? input : new Request(new URL(String(input), window.location.origin), init);
    const url = new URL(request.url);
    if (url.pathname === "/key/list") {
      const page = Number(url.searchParams.get("page") ?? "1");
      const keys = rows.slice((page - 1) * PAGE_SIZE, page * PAGE_SIZE);
      const total_pages = Math.ceil(rows.length / PAGE_SIZE);
      const keyPage = { keys, total_count: rows.length, current_page: page, total_pages };
      return Response.json(keyPage);
    }
    if (request.method === "POST") return posts(url.pathname, await request.json());
    return Response.json(responses[url.pathname] ?? {});
  };
  vi.stubGlobal("fetch", fetch);
  return { posts };
};

const renderTable = (canManageKeys = true) =>
  renderWithProviders(
    <TeamVirtualKeysTable teamId="course-1" teamAlias="Course 1" organization={null} canManageKeys={canManageKeys} />,
  );

const rowCheckbox = (alias: string) =>
  within(screen.getByRole("row", { name: new RegExp(`${alias}\\b`) })).getByRole("checkbox");

const selectKeys = async (...aliases: string[]) => {
  await screen.findByRole("row", { name: /student-0\b/ }, { timeout: 5000 });
  fireEvent.click(await screen.findByRole("button", { name: "Select keys", exact: true }));
  await waitFor(() => expect(rowCheckbox(aliases[0])).not.toHaveAttribute("aria-disabled", "true"));
  aliases.forEach((alias) => fireEvent.click(rowCheckbox(alias)));
};

const openAction = async (user: ReturnType<typeof userEvent.setup>, option: string) => {
  await chooseSelectOption(user, screen.getByRole("button", { name: "Actions", exact: true }), option, "menuitem");
  return screen.findByRole("dialog");
};

beforeEach(() => {
  testQueryClient.clear();
  const token = `${btoa("{}")}.${btoa(JSON.stringify({ key: "test-token", premium_user: true }))}.test`;
  document.cookie = `token=${token}; path=/`;
});

afterEach(() => {
  testQueryClient.clear();
  document.cookie = "token=; Max-Age=0; path=/";
  vi.unstubAllGlobals();
});

describe("Team keys bulk actions", () => {
  it("offers no selection to someone who cannot edit the team", async () => {
    installApi();
    renderTable(false);

    await screen.findByRole("row", { name: /student-0\b/ }, { timeout: 5000 });

    expect(screen.queryByRole("button", { name: "Select keys", exact: true })).not.toBeInTheDocument();
    expect(screen.queryByRole("checkbox")).not.toBeInTheDocument();
  });

  it("sends the new expiry for only the selected keys of this team in one request", async () => {
    const api = installApi();
    api.posts.mockReturnValue(
      Response.json({
        total_requested: 2,
        successful_updates: [
          { key: "hashed-token-0", key_info: {} },
          { key: "hashed-token-1", key_info: {} },
        ],
        failed_updates: [],
      }),
    );
    const user = userEvent.setup();
    renderTable();
    await selectKeys("student-0", "student-1");

    const dialog = await openAction(user, "Change expiry");
    expect(within(dialog).getByRole("heading", { name: "Change expiry on 2 keys" })).toBeInTheDocument();
    const apply = within(dialog).getByRole("button", { name: "Apply to 2 keys" });
    expect(apply).toBeEnabled();
    await user.click(apply);
    expect(
      await within(dialog).findByText("Enter a duration such as 30s, 15m, 12h, 14d, 2w or 1mo."),
    ).toBeInTheDocument();
    expect(api.posts).not.toHaveBeenCalled();

    fireEvent.change(within(dialog).getByRole("textbox", { name: "Expires in" }), { target: { value: "14d" } });
    await user.click(apply);

    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    expect(api.posts.mock.calls).toEqual([
      [
        "/team/key/bulk_update",
        {
          team_id: "course-1",
          key_ids: ["hashed-token-0", "hashed-token-1"],
          update_fields: { duration: "14d" },
        },
      ],
    ]);
    expect(screen.getByRole("status")).toHaveTextContent("0 keys selected");
  });

  it("keeps the keys the server refused selected and shows the reason for each", async () => {
    const api = installApi();
    api.posts.mockReturnValue(
      Response.json({
        total_requested: 2,
        successful_updates: [{ key: "hashed-token-0", key_info: {} }],
        failed_updates: [{ key: "hashed-token-1", failed_reason: "Budget is above the team budget" }],
      }),
    );
    const user = userEvent.setup();
    renderTable();
    await selectKeys("student-0", "student-1");

    const dialog = await openAction(user, "Set budget");
    fireEvent.change(within(dialog).getByRole("spinbutton", { name: "Budget per key (USD)" }), {
      target: { value: "25" },
    });
    await user.click(within(dialog).getByRole("button", { name: "Apply to 2 keys" }));

    expect(await within(dialog).findByText("Budget is above the team budget")).toBeInTheDocument();
    expect(within(dialog).getByRole("heading", { name: "Set budget on 1 key" })).toBeInTheDocument();
    expect(api.posts.mock.calls[0][1]).toMatchObject({ update_fields: { max_budget: 25 } });
    expect(screen.getByText("1 key selected")).toBeInTheDocument();

    fireEvent.change(within(dialog).getByRole("spinbutton", { name: "Budget per key (USD)" }), {
      target: { value: "10" },
    });
    await user.click(await within(dialog).findByRole("button", { name: "Apply to 1 key" }));

    await waitFor(() => expect(api.posts).toHaveBeenCalledTimes(2));
    expect(api.posts.mock.calls[1][1]).toEqual({
      team_id: "course-1",
      key_ids: ["hashed-token-1"],
      update_fields: { max_budget: 10 },
    });
  });

  it("blocks each selected key with its own request and reports the one that failed", async () => {
    const api = installApi();
    api.posts.mockImplementation((_path, body) =>
      (body as { key: string }).key === "hashed-token-1"
        ? Response.json({ error: { message: "Only team admins can block keys" } }, { status: 403 })
        : Response.json({ blocked: true }),
    );
    const user = userEvent.setup();
    renderTable();
    await selectKeys("student-0", "student-1", "student-2");

    const dialog = await openAction(user, "Block");
    await user.click(within(dialog).getByRole("button", { name: "Apply to 3 keys" }));

    expect(await within(dialog).findByRole("heading", { name: "Block 1 key" })).toBeInTheDocument();
    expect(within(dialog).getByRole("alert")).toHaveTextContent("student-1");
    expect(api.posts.mock.calls).toEqual([
      ["/key/block", { key: "hashed-token-0" }],
      ["/key/block", { key: "hashed-token-1" }],
      ["/key/block", { key: "hashed-token-2" }],
    ]);
  });

  it("unblocks through the unblock route", async () => {
    const api = installApi();
    const user = userEvent.setup();
    renderTable();
    await selectKeys("student-2");

    const dialog = await openAction(user, "Unblock");
    await user.click(within(dialog).getByRole("button", { name: "Apply to 1 key" }));

    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    expect(api.posts.mock.calls).toEqual([["/key/unblock", { key: "hashed-token-2" }]]);
  });

  it("deletes the selected keys only after the confirmation phrase is typed", async () => {
    const api = installApi();
    const user = userEvent.setup();
    renderTable();
    await selectKeys("student-0", "student-2");

    const dialog = await openAction(user, "Delete");
    expect(within(dialog).getByRole("heading", { name: "Delete 2 keys" })).toBeInTheDocument();
    const confirm = within(dialog).getByRole("button", { name: "Delete", exact: true });
    expect(confirm).toBeDisabled();
    fireEvent.change(within(dialog).getByRole("textbox"), { target: { value: "confirm delete" } });
    await user.click(confirm);

    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    expect(api.posts.mock.calls).toEqual([["/key/delete", { keys: ["hashed-token-0", "hashed-token-2"] }]]);
  });

  it("keeps a selection made on one page when moving to the next page", async () => {
    installApi(makeKeys(PAGE_SIZE + 1));
    const user = userEvent.setup();
    renderTable();
    await selectKeys("student-0");

    await user.click(screen.getByRole("button", { name: /next/i }));
    fireEvent.click(await screen.findByRole("checkbox", { name: `Select student-${PAGE_SIZE}` }, { timeout: 5000 }));

    expect(screen.getByRole("status")).toHaveTextContent("2 keys selected");
  });

  it("selects only the rows on the current page from the header checkbox", async () => {
    installApi(makeKeys(PAGE_SIZE + 1));
    renderTable();
    await selectKeys("student-0");

    fireEvent.click(screen.getByRole("checkbox", { name: "Select all rows" }));

    expect(screen.getByRole("status")).toHaveTextContent(`${PAGE_SIZE} keys selected`);
  });

  it("clears the selection when the search changes", async () => {
    installApi();
    renderTable();
    await selectKeys("student-0", "student-1");
    expect(screen.getByRole("status")).toHaveTextContent("2 keys selected");

    fireEvent.change(screen.getByPlaceholderText("Search by key alias or ID…"), { target: { value: "student-1" } });

    expect(screen.getByRole("status")).toHaveTextContent("0 keys selected");
  });

  it("clears the selection when a filter changes", async () => {
    installApi();
    const user = userEvent.setup();
    renderTable();
    await selectKeys("student-0", "student-1");

    await user.click(screen.getByRole("button", { name: /filters/i }));
    fireEvent.change(await screen.findByPlaceholderText("Filter by user ID…"), { target: { value: "user-1" } });
    await user.click(screen.getByRole("button", { name: /apply/i }));

    await waitFor(() => expect(screen.getByRole("status")).toHaveTextContent("0 keys selected"));
  });

  it("locks duplicate submissions, blocks Cancel while submitting, and shows server errors inline", async () => {
    const api = installApi();
    let resolvePost!: (response: Response) => void;
    api.posts.mockImplementation(
      () =>
        new Promise<Response>((resolve) => {
          resolvePost = resolve;
        }),
    );
    const user = userEvent.setup();
    renderTable();
    await selectKeys("student-0");

    const dialog = await openAction(user, "Set budget");
    fireEvent.change(within(dialog).getByLabelText("Budget per key (USD)"), { target: { value: "50" } });
    const apply = within(dialog).getByRole("button", { name: "Apply to 1 key" });
    fireEvent.click(apply);
    fireEvent.click(apply);

    await waitFor(() => expect(api.posts).toHaveBeenCalledTimes(1));
    expect(within(dialog).getByRole("button", { name: "Cancel" })).toBeDisabled();
    await user.keyboard("{Escape}");
    expect(screen.getByRole("dialog")).toBeInTheDocument();

    resolvePost(Response.json({ detail: "Team budget exceeded" }, { status: 400 }));

    expect(await within(dialog).findByRole("alert")).toHaveTextContent("Team budget exceeded");
    expect(within(dialog).getByLabelText("Budget per key (USD)")).toHaveValue(50);
    expect(within(dialog).getByRole("button", { name: "Apply to 1 key" })).toBeEnabled();
  });

  it("locks duplicate delete confirmations so rapid double-clicks send one /key/delete request", async () => {
    const api = installApi();
    let resolveDelete!: (response: Response) => void;
    api.posts.mockImplementation(
      () =>
        new Promise<Response>((resolve) => {
          resolveDelete = resolve;
        }),
    );
    const user = userEvent.setup();
    renderTable();
    await selectKeys("student-0");

    const dialog = await openAction(user, "Delete");
    fireEvent.change(within(dialog).getByRole("textbox"), { target: { value: "confirm delete" } });
    const confirmDeleteButton = within(dialog).getByRole("button", { name: "Delete" });
    fireEvent.click(confirmDeleteButton);
    fireEvent.click(confirmDeleteButton);

    await waitFor(() => expect(api.posts).toHaveBeenCalledTimes(1));
    expect(api.posts).toHaveBeenCalledWith("/key/delete", { keys: ["hashed-token-0"] });

    resolveDelete(Response.json({ deleted_keys: ["hashed-token-0"] }));
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
  });
});
