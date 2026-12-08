import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import Artifacts from "./page";
import { renderWithProviders, testQueryClient } from "../../../../tests/test-utils";

const { useAuthorizedMock } = vi.hoisted(() => ({ useAuthorizedMock: vi.fn() }));

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: useAuthorizedMock,
}));

vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
}));

const OWNED = {
  artifact_id: "art-1",
  title: "<img src=x onerror=alert(1)>",
  description: "Q4 churn by plan",
  tags: ["finance"],
  visibility: "private",
  shared_with: [{ user_id: "u-ana", user_email: "ana@example.com" }],
  owner_user_id: "u1",
  team_id: "team-a",
  updated_at: "2026-12-01T00:00:00+00:00",
  is_owner: true,
  can_edit: true,
};
const SHARED = {
  ...OWNED,
  artifact_id: "art-2",
  title: "Roadmap",
  owner_user_id: "u2",
  is_owner: false,
  can_edit: false,
  shared_with: [],
};
const OLDER = { ...SHARED, artifact_id: "art-3", title: "Older plan" };

interface RecordedRequest {
  method: string;
  path: string;
  body: unknown;
}

const USERS = [
  { user_id: "u-ana", user_email: "ana@example.com" },
  { user_id: "u-bo", user_email: "bo@example.com" },
  { user_id: "svc-1", user_email: null },
];

const recorded: RecordedRequest[] = [];
let pagedListing = false;
let userSearchRefusal: string | null = null;
const requests = () => recorded;
const userSearches = () =>
  recorded
    .filter((request) => request.path.startsWith("/user/filter/ui"))
    .map((request) => new URL(request.path, "http://gateway.test").searchParams.get("search"));
const json = (payload: unknown, status = 200) =>
  new Response(JSON.stringify(payload), { status, headers: { "content-type": "application/json" } });

const respond = async (request: Request): Promise<Response> => {
  const url = new URL(request.url);
  const text = await request.text();
  recorded.push({
    method: request.method,
    path: `${url.pathname}${url.search}`,
    body: text ? JSON.parse(text) : undefined,
  });
  if (url.pathname === "/user/filter/ui") {
    if (userSearchRefusal) return json({ detail: { error: userSearchRefusal } }, 403);
    const search = (url.searchParams.get("search") ?? "").toLowerCase();
    return json(USERS.filter((user) => `${user.user_id} ${user.user_email ?? ""}`.includes(search)));
  }
  const sharing = { allow_public_links: false, allow_sharing_with_everyone: true };
  if (request.method === "GET") {
    return json(
      url.searchParams.has("offset")
        ? { artifacts: [OLDER], has_more: false, ...sharing }
        : { artifacts: [OWNED, SHARED], has_more: pagedListing, ...sharing },
    );
  }
  const invited: string[] = text ? JSON.parse(text).share_with : [];
  return json({ ...OWNED, shared_with: USERS.filter((user) => invited.includes(user.user_id)) });
};

const invite = async (user: ReturnType<typeof userEvent.setup>, typed: string, picked: string) => {
  const input = await screen.findByLabelText("Invite people");
  await user.click(input);
  await user.type(input, typed);
  await waitFor(() => expect(userSearches()).toContain(typed), { timeout: 2000 });
  const list = await screen.findByTestId("paginated-multi-select-list");
  await user.click(await within(list).findByText(picked, undefined, { timeout: 2000 }));
};

const renderPage = (searchParams = "") => {
  useAuthorizedMock.mockReturnValue({ accessToken: "test-token", userId: "u1", userRole: "Internal User" });
  return renderWithProviders(<Artifacts />, { searchParams });
};

describe("Artifacts page", () => {
  beforeEach(() => {
    testQueryClient.clear();
    vi.clearAllMocks();
    recorded.length = 0;
    pagedListing = false;
    userSearchRefusal = null;
    vi.stubGlobal("fetch", vi.fn(respond));
  });

  it("lists artifacts with model-written titles as text, never as markup", async () => {
    renderPage();

    expect(await screen.findByRole("button", { name: "<img src=x onerror=alert(1)>" })).toBeInTheDocument();
    expect(screen.getByText("Roadmap")).toBeInTheDocument();
    expect(screen.queryByRole("img")).not.toBeInTheDocument();
  });

  it("sends the search, tag and visibility from the URL to the list request", async () => {
    renderPage("?search=churn&tag=finance&visibility=org");

    await waitFor(() =>
      expect(requests().map((request) => request.path)).toContain(
        "/artifact/list?search=churn&tag=finance&visibility=org",
      ),
    );
  });

  it("writes a typed tag filter to the URL", async () => {
    const onUrlUpdate = vi.fn();
    useAuthorizedMock.mockReturnValue({ accessToken: "test-token", userId: "u1", userRole: "Internal User" });
    renderWithProviders(<Artifacts />, { onUrlUpdate });

    fireEvent.change(await screen.findByLabelText("Filter by tag"), { target: { value: "finance" } });

    await waitFor(() => expect(onUrlUpdate.mock.lastCall?.[0].queryString).toBe("?tag=finance"));
  });

  it("offers share and delete only on artifacts the viewer can edit", async () => {
    const user = userEvent.setup();
    renderPage();

    await user.click(await screen.findByRole("button", { name: "Open actions for Roadmap" }));

    expect(await screen.findByRole("menuitem", { name: "View" })).toBeInTheDocument();
    expect(screen.queryByRole("menuitem", { name: "Share" })).not.toBeInTheDocument();
    expect(screen.queryByRole("menuitem", { name: "Delete" })).not.toBeInTheDocument();
  });

  it("saves the people picked in the share dialog as a PATCH with their user IDs", async () => {
    const user = userEvent.setup();
    renderPage();

    await user.click(await screen.findByRole("button", { name: "Open actions for <img src=x onerror=alert(1)>" }));
    await user.click(await screen.findByRole("menuitem", { name: "Share" }));
    await invite(user, "bo", "bo@example.com");
    await user.click(screen.getByRole("button", { name: "Save" }));

    await waitFor(() =>
      expect(requests().filter((request) => request.method === "PATCH")).toEqual([
        {
          method: "PATCH",
          path: "/artifact/art-1",
          body: { visibility: "private", share_with: ["u-ana", "u-bo"] },
        },
      ]),
    );
  });

  it("shows who is already invited and withdraws every invite when they are all removed", async () => {
    const user = userEvent.setup();
    renderPage();

    await user.click(await screen.findByRole("button", { name: "Open actions for <img src=x onerror=alert(1)>" }));
    await user.click(await screen.findByRole("menuitem", { name: "Share" }));
    expect(await screen.findByText("ana@example.com")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Remove all invites" }));
    await user.click(screen.getByRole("button", { name: "Save" }));

    await waitFor(() =>
      expect(
        requests()
          .filter((request) => request.method === "PATCH")
          .map((request) => request.body),
      ).toEqual([{ visibility: "private", share_with: [] }]),
    );
  });

  it("shows the saved invite list when sharing again from the open viewer", async () => {
    const user = userEvent.setup();
    renderPage();

    await user.click(await screen.findByRole("button", { name: "Open actions for <img src=x onerror=alert(1)>" }));
    await user.click(await screen.findByRole("menuitem", { name: "View" }));
    await user.click(await screen.findByRole("button", { name: "Share" }));
    await invite(user, "svc", "svc-1");
    await user.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(screen.queryByLabelText("Invite people")).not.toBeInTheDocument());

    await user.click(await screen.findByRole("button", { name: "Share" }));

    await screen.findByLabelText("Invite people");
    expect(screen.getByText("ana@example.com")).toBeInTheDocument();
    expect(screen.getByText("svc-1")).toBeInTheDocument();
  });

  it("says why nobody can be picked when the gateway does not let this user search for people", async () => {
    userSearchRefusal = "scope_user_search_to_org is enabled. Only admins can search users.";
    const user = userEvent.setup();
    renderPage();

    await user.click(await screen.findByRole("button", { name: "Open actions for <img src=x onerror=alert(1)>" }));
    await user.click(await screen.findByRole("menuitem", { name: "Share" }));

    expect(await screen.findByRole("alert")).toHaveTextContent(userSearchRefusal);
  });

  it("frames the gateway's wrapper page for an artifact and leaves the sandboxing to that page", async () => {
    const user = userEvent.setup();
    renderPage();

    await user.click(await screen.findByRole("button", { name: "Open actions for Roadmap" }));
    await user.click(await screen.findByRole("menuitem", { name: "View" }));

    const frames = (await screen.findAllByTitle("Roadmap")).filter((element) => element.tagName === "IFRAME");
    expect(frames.map((frame) => new URL(frame.getAttribute("src") ?? "", "http://gateway.test").pathname)).toEqual([
      "/artifacts/art-2",
    ]);
    expect(frames[0]).not.toHaveAttribute("sandbox");
  });

  it("loads the next page after the rows already shown", async () => {
    pagedListing = true;
    const user = userEvent.setup();
    renderPage();

    await user.click(await screen.findByRole("button", { name: "Load more" }));

    expect(await screen.findByText("Older plan")).toBeInTheDocument();
    expect(screen.getByText("Roadmap")).toBeInTheDocument();
    expect(requests().map((request) => request.path)).toEqual(["/artifact/list", "/artifact/list?offset=2"]);
    expect(screen.queryByRole("button", { name: "Load more" })).not.toBeInTheDocument();
  });
});
