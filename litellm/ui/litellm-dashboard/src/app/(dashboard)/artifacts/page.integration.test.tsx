import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import Explore from "./explore/page";
import Manage from "./manage/page";
import Artifacts from "./page";
import { renderWithProviders, testQueryClient } from "../../../../tests/test-utils";

const { useAuthorizedMock } = vi.hoisted(() => ({ useAuthorizedMock: vi.fn() }));

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: useAuthorizedMock,
}));

vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
}));

const HOSTILE_TITLE = "<img src=x onerror=alert(1)>";
const OWNED = {
  artifact_id: "art-1",
  title: HOSTILE_TITLE,
  visibility: "private",
  shared_with: [{ user_id: "u-ana", user_email: "ana@example.com" }],
  owner_user_id: "u1",
  owner_user_email: "owner@example.com",
  team_id: "team-a",
  updated_at: "2026-12-01T00:00:00+00:00",
  can_edit: true,
};
const SHARED = {
  ...OWNED,
  artifact_id: "art-2",
  title: "Roadmap",
  shared_via: { kind: "team", team_id: "design-team", team_alias: null },
  owner_user_id: "u2",
  owner_user_email: null,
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
];

const recorded: RecordedRequest[] = [];
let pagedListing = false;
let artifactsOff = false;
let userSearchRefusal: string | null = null;
let sharingTurnedOff = false;
const requests = (method: string) => recorded.filter((request) => request.method === method);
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
  if (request.method === "PATCH" && url.pathname === "/update/ui_settings") {
    artifactsOff = false;
    return json({ status: "success" });
  }
  if (artifactsOff) return json({ detail: "artifacts_disabled" }, 404);
  const sharing = { allow_public_links: false, allow_sharing_with_everyone: true };
  if (request.method === "GET") {
    const term = url.searchParams.get("search")?.toLowerCase() ?? "";
    const offset = Number(url.searchParams.get("offset") ?? 0);
    const owned = sharingTurnedOff ? { ...OWNED, max_audience: "none" } : OWNED;
    const matching = (pagedListing ? [owned, SHARED, OLDER] : [owned, SHARED]).filter((artifact) =>
      artifact.title.toLowerCase().includes(term),
    );
    return json({ artifacts: matching.slice(offset, offset + 2), has_more: matching.length > offset + 2, ...sharing });
  }
  const invited: string[] = text ? JSON.parse(text).share_with : [];
  return json({ ...OWNED, shared_with: USERS.filter((user) => invited.includes(user.user_id)) });
};

const openShareDialog = async (user: ReturnType<typeof userEvent.setup>) => {
  await user.click(await screen.findByRole("button", { name: `Open actions for ${HOSTILE_TITLE}` }));
  await user.click(await screen.findByRole("menuitem", { name: "Share" }));
};

const renderPage = () => renderWithProviders(<Artifacts />);

describe("Artifacts page", () => {
  beforeEach(() => {
    testQueryClient.clear();
    useAuthorizedMock.mockReturnValue({ accessToken: "test-token", userId: "u1", userRole: "Internal User" });
    vi.clearAllMocks();
    recorded.length = 0;
    pagedListing = false;
    artifactsOff = false;
    userSearchRefusal = null;
    sharingTurnedOff = false;
    vi.stubGlobal("fetch", vi.fn(respond));
    vi.stubGlobal(
      "IntersectionObserver",
      class {
        observe() {}
        disconnect() {}
      },
    );
  });

  it("lets a gateway admin enable a specific data origin without changing links or images", async () => {
    const user = userEvent.setup();
    useAuthorizedMock.mockReturnValue({ userId: "admin", userRole: "Admin", accessToken: "test" });
    const listing = {
      artifacts: [],
      has_more: false,
      managed_viewer_fields: [],
      viewer_policy: {
        allowed_link_domains: ["*"],
        allowed_image_domains: ["images.example.org"],
        allowed_data_origins: [],
      },
    };
    vi.stubGlobal(
      "fetch",
      vi.fn(async (request: Request) => (request.method === "GET" ? json(listing) : respond(request))),
    );
    renderPage();
    await user.click(await screen.findByRole("button", { name: "Artifact settings" }));
    const dialog = within(await screen.findByRole("dialog"));
    const control = dialog.getByRole("combobox", { name: "External data" });
    expect(control).toHaveTextContent("Off");
    await user.click(control);
    expect(screen.queryByRole("option", { name: "Any HTTPS destination" })).not.toBeInTheDocument();
    await user.click(await screen.findByRole("option", { name: "Specific HTTPS origins" }));
    const input = dialog.getByRole("textbox", { name: "Data origins" });
    const save = dialog.getByRole("button", { name: "Save changes" });
    fireEvent.change(input, { target: { value: "https://*.example.org" } });
    expect(save).toBeDisabled();
    fireEvent.change(input, { target: { value: "https://Data.example.org:443/\nhttps://data.example.org" } });
    await user.click(save);
    await waitFor(() =>
      expect(requests("PATCH")).toEqual([
        {
          method: "PATCH",
          path: "/update/ui_settings",
          body: { artifact_allowed_data_origins: ["https://data.example.org"] },
        },
      ]),
    );
  });

  it.each(["configured", "typed"])("restores %s image domains after turning them back on", async (source) => {
    const user = userEvent.setup();
    useAuthorizedMock.mockReturnValue({ userId: "admin", userRole: "Admin", accessToken: "test" });
    const listing = {
      artifacts: [],
      has_more: false,
      managed_viewer_fields: [],
      viewer_policy: {
        allowed_link_domains: [],
        allowed_image_domains: ["images.example.org", "cdn.example.org"],
        allowed_data_origins: [],
      },
    };
    vi.stubGlobal(
      "fetch",
      vi.fn(async (request: Request) => (request.method === "GET" ? json(listing) : respond(request))),
    );
    renderPage();
    await user.click(await screen.findByRole("button", { name: "Artifact settings" }));
    const dialog = within(await screen.findByRole("dialog"));
    const images = dialog.getByRole("combobox", { name: "External images" });
    const domains = { name: "Image domains" };
    const expected = source === "typed" ? "draft.example.org" : listing.viewer_policy.allowed_image_domains.join("\n");
    if (source === "typed") fireEvent.change(dialog.getByRole("textbox", domains), { target: { value: expected } });
    await user.click(images);
    await user.click(await screen.findByRole("option", { name: "Off" }));
    await user.click(images);
    await user.click(await screen.findByRole("option", { name: "Specific domains" }));
    expect(dialog.getByRole("textbox", domains)).toHaveValue(expected);
    const save = dialog.getByRole("button", { name: "Save changes" });
    if (source === "configured") {
      expect(save).toBeDisabled();
      return;
    }
    await user.click(save);
    await waitFor(() =>
      expect(requests("PATCH")).toEqual([
        { method: "PATCH", path: "/update/ui_settings", body: { artifact_allowed_image_domains: [expected] } },
      ]),
    );
  });

  it.each(["capacity", "links"] as const)("keeps saved %s during a refresh", async (first) => {
    const user = userEvent.setup();
    useAuthorizedMock.mockReturnValue({ userId: "admin", userRole: "Admin", accessToken: "test" });
    const listing = {
      artifacts: [],
      has_more: false,
      managed_viewer_fields: [],
      viewer_policy: { allowed_link_domains: ["*"], allowed_image_domains: [], allowed_data_origins: [] },
      artifact_capacity: { max_artifacts_per_user: 200, managed_by_config: false },
    };
    const refresh = Promise.withResolvers<void>();
    vi.stubGlobal(
      "fetch",
      vi.fn(async (request: Request) => {
        if (request.method !== "GET") return respond(request);
        if (!requests("PATCH").length) return json(listing);
        await refresh.promise;
        const refreshed = {
          ...listing,
          managed_viewer_fields: ["allowed_image_domains"],
          viewer_policy: { ...listing.viewer_policy, allowed_link_domains: first === "links" ? [] : ["*"] },
          artifact_capacity: { ...listing.artifact_capacity, max_artifacts_per_user: first === "capacity" ? 500 : 200 },
        };
        return json(refreshed);
      }),
    );
    const edit = async (field: "capacity" | "links") => {
      await user.click(await screen.findByRole("button", { name: "Artifact settings" }));
      const dialog = within(await screen.findByRole("dialog"));
      const save = dialog.getByRole("button", { name: "Save changes" });
      if (field === "capacity") {
        const capacity = dialog.getByRole("spinbutton", { name: "Maximum artifacts per user" });
        expect(capacity).toHaveValue(200);
        fireEvent.change(capacity, { target: { value: "0" } });
        expect(save).toBeDisabled();
        fireEvent.change(capacity, { target: { value: "500" } });
      } else {
        await user.click(dialog.getByRole("combobox", { name: "External links" }));
        await user.click(await screen.findByRole("option", { name: "Off" }));
      }
      return save;
    };
    renderPage();
    await user.click(await edit(first));
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    const second = first === "capacity" ? "links" : "capacity";
    const save = await edit(second);
    if (second === "links") {
      const capacity = screen.getByRole("spinbutton", { name: "Maximum artifacts per user" });
      fireEvent.change(capacity, { target: { value: "" } });
      expect(capacity).toHaveValue(null);
      expect(save).toBeDisabled();
      fireEvent.change(capacity, { target: { value: "201" } });
      fireEvent.change(capacity, { target: { value: "200" } });
    } else {
      const links = screen.getByRole("combobox", { name: "External links" });
      await user.click(links);
      await user.click(await screen.findByRole("option", { name: "Specific domains" }));
      fireEvent.change(screen.getByRole("textbox", { name: "Link domains" }), { target: { value: "example.org" } });
      await user.click(links);
      await user.click(await screen.findByRole("option", { name: "Any HTTPS destination" }));
    }
    refresh.resolve();
    await screen.findByText("Managed by config");
    await user.click(save);
    const updates = { capacity: { artifact_max_per_user: 500 }, links: { artifact_allowed_link_domains: [] } };
    await waitFor(() =>
      expect(requests("PATCH")).toEqual([
        { method: "PATCH", path: "/update/ui_settings", body: updates[first] },
        { method: "PATCH", path: "/update/ui_settings", body: updates[second] },
      ]),
    );
  });

  it.each([
    { value: { max_artifacts_per_user: 12, managed_by_config: true }, display: true },
    { value: undefined, display: false },
  ])("handles an artifact cap that cannot be edited ($display)", async ({ value, display }) => {
    const user = userEvent.setup();
    useAuthorizedMock.mockReturnValue({ userId: "admin", userRole: "Admin", accessToken: "test" });
    const listing = {
      artifacts: [],
      has_more: false,
      managed_viewer_fields: [],
      viewer_policy: { allowed_link_domains: [], allowed_image_domains: [], allowed_data_origins: [] },
      artifact_capacity: value,
    };
    vi.stubGlobal(
      "fetch",
      vi.fn(async (request: Request) => (request.method === "GET" ? json(listing) : respond(request))),
    );
    renderPage();
    await user.click(await screen.findByRole("button", { name: "Artifact settings" }));
    const dialog = within(await screen.findByRole("dialog"));
    const capacity = dialog.queryByRole("spinbutton", { name: "Maximum artifacts per user" });
    if (display) {
      expect(capacity).toBeDisabled();
      expect(capacity).toHaveValue(12);
      expect(dialog.getByText("Managed by config")).toBeInTheDocument();
    } else {
      expect(capacity).not.toBeInTheDocument();
    }
  });

  it("saves settings once when Save changes is clicked again right after the first click", async () => {
    const user = userEvent.setup();
    const listing = {
      artifacts: [],
      has_more: false,
      managed_viewer_fields: [],
      viewer_policy: { allowed_link_domains: [], allowed_image_domains: [], allowed_data_origins: [] },
    };
    vi.stubGlobal(
      "fetch",
      vi.fn(async (request: Request) => (request.method === "GET" ? json(listing) : respond(request))),
    );
    useAuthorizedMock.mockReturnValue({ userId: "admin", userRole: "Admin", accessToken: "test" });
    renderPage();
    await user.click(await screen.findByRole("button", { name: "Artifact settings" }));
    const dialog = within(await screen.findByRole("dialog"));
    await user.click(dialog.getByRole("combobox", { name: "External links" }));
    await user.click(await screen.findByRole("option", { name: "Any HTTPS destination" }));
    const save = dialog.getByRole("button", { name: "Save changes" });
    fireEvent.click(save);
    fireEvent.click(save);

    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    expect(requests("PATCH")).toHaveLength(1);
  });

  it("only lets admins edit the fields not managed by config and saves just the changed list", async () => {
    const user = userEvent.setup();
    const listing = {
      artifacts: [],
      has_more: false,
      managed_viewer_fields: ["allowed_link_domains", "allowed_data_origins"],
      viewer_policy: {
        allowed_link_domains: ["*"],
        allowed_image_domains: [],
        allowed_data_origins: ["https://data.example.org"],
      },
    };
    vi.stubGlobal(
      "fetch",
      vi.fn(async (request: Request) => (request.method === "GET" ? json(listing) : respond(request))),
    );
    const reader = renderPage();
    await screen.findByText("No artifacts yet");
    expect(screen.queryByRole("button", { name: "Artifact settings" })).not.toBeInTheDocument();
    reader.unmount();
    useAuthorizedMock.mockReturnValue({ userId: "admin", userRole: "Admin", accessToken: "test" });
    renderPage();
    await user.click(await screen.findByRole("button", { name: "Artifact settings" }));
    const dialog = within(await screen.findByRole("dialog"));
    expect(dialog.getAllByText("Managed by config")).toHaveLength(2);
    expect(dialog.getByRole("combobox", { name: "External data" })).toBeDisabled();
    expect(dialog.getByRole("textbox", { name: "Data origins" })).toBeDisabled();
    expect(dialog.getByRole("combobox", { name: "External links" })).toBeDisabled();
    await user.click(dialog.getByRole("combobox", { name: "External images" }));
    expect(screen.queryByRole("option", { name: "Any HTTPS destination" })).not.toBeInTheDocument();
    await user.click(await screen.findByRole("option", { name: "Specific domains" }));
    const images = dialog.getByRole("textbox", { name: "Image domains" });
    const save = dialog.getByRole("button", { name: "Save changes" });
    fireEvent.change(images, { target: { value: "*" } });
    expect(save).toBeDisabled();
    fireEvent.change(images, { target: { value: "*.Images.Example.org" } });
    await user.click(save);
    await waitFor(() =>
      expect(requests("PATCH")).toEqual([
        {
          method: "PATCH",
          path: "/update/ui_settings",
          body: { artifact_allowed_image_domains: ["*.images.example.org"] },
        },
      ]),
    );
  });

  it.each([
    ["Admin", true, true],
    ["Admin", false, false],
    ["Admin", undefined, false],
    ["Internal User", true, false],
  ] as const)(
    "shows storage setup for role %s and recommendation %s: %s",
    async (userRole, recommendation, visible) => {
      useAuthorizedMock.mockReturnValue({ accessToken: "test-token", userId: "u1", userRole });
      vi.stubGlobal(
        "fetch",
        vi.fn(async () => json({ artifacts: [], has_more: false, recommend_object_storage: recommendation })),
      );
      renderPage();

      await screen.findByText("No artifacts yet");
      const link = screen.queryByRole("link", { name: "Set up S3 or Azure Blob Storage" });
      if (visible) {
        expect(link).toHaveAttribute("href", "https://docs.litellm.ai/docs/mcp_artifacts#storage");
      } else {
        expect(link).not.toBeInTheDocument();
      }
    },
  );

  it("opens the Artifacts feedback discussion in a new tab without sending the gateway URL", async () => {
    renderPage();

    const feedback = await screen.findByRole("link", { name: "Share feedback" });
    expect(feedback).toHaveAttribute(
      "href",
      "https://github.com/BerriAI/litellm/discussions/58344#discussion-11540951",
    );
    expect(feedback).toHaveAttribute("target", "_blank");
    expect(feedback).toHaveAttribute("rel", "noreferrer");
  });

  it("lists artifacts as links to the viewer page, with model-written titles as text and never as markup", async () => {
    renderPage();

    const link = await screen.findByRole("link", { name: HOSTILE_TITLE });

    expect(new URL(link.getAttribute("href") ?? "", "http://gateway.test").search).toBe("?id=art-1");
    expect(link).toHaveAttribute("target", "_blank");
    expect(screen.getByRole("link", { name: "Roadmap" })).toBeInTheDocument();
    expect(screen.getByText("Via design-team")).toBeInTheDocument();
    expect(screen.queryByRole("img")).not.toBeInTheDocument();
  });

  it("shows the owner's email on the card and delete confirmation, falling back to user ID when no email is set", async () => {
    const user = userEvent.setup();
    renderPage();

    expect(await screen.findByRole("link", { name: "owner@example.com" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "u2" })).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: `Open actions for ${HOSTILE_TITLE}` }));
    await user.click(await screen.findByRole("menuitem", { name: "Delete" }));

    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByText("owner@example.com")).toBeInTheDocument();
  });

  it("says artifacts are off when the gateway has none configured, after asking once", async () => {
    artifactsOff = true;

    renderPage();

    expect(await screen.findByText("Artifacts are off on this gateway")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Enable Artifacts" })).not.toBeInTheDocument();
    expect(screen.queryByRole("table")).not.toBeInTheDocument();
    await new Promise((resolve) => setTimeout(resolve, 50));
    expect(requests("GET").map((request) => request.path)).toEqual(["/artifact/list?scope=library"]);
  });

  it("lets a proxy admin enable artifacts and enter the library in one click", async () => {
    artifactsOff = true;
    useAuthorizedMock.mockReturnValue({ accessToken: "test-token", userId: "u1", userRole: "Admin" });
    const user = userEvent.setup();
    renderPage();

    expect(await screen.findByText(/Anyone using a shared key/)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Enable Artifacts" }));
    expect(await screen.findByRole("link", { name: "Roadmap" })).toBeInTheDocument();
    expect(requests("PATCH")).toEqual([
      { method: "PATCH", path: "/update/ui_settings", body: { artifacts_enabled: true } },
    ]);
  });

  it("finds a title on an unloaded page without requiring Load more", async () => {
    pagedListing = true;
    renderPage();
    await screen.findByRole("link", { name: "Roadmap" });

    fireEvent.change(screen.getByRole("searchbox"), { target: { value: "OLDER" } });

    expect(await screen.findByRole("link", { name: "Older plan" })).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: "Roadmap" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Load more" })).not.toBeInTheDocument();
  });

  it("offers share and delete only on artifacts the viewer can edit", async () => {
    const user = userEvent.setup();
    renderPage();

    await user.click(await screen.findByRole("button", { name: "Open actions for Roadmap" }));

    expect(await screen.findByRole("menuitem", { name: "Open" })).toBeInTheDocument();
    expect(screen.queryByRole("menuitem", { name: "Share" })).not.toBeInTheDocument();
    expect(screen.queryByRole("menuitem", { name: "Delete" })).not.toBeInTheDocument();
  });

  it("clears the previous account's list and open sharing dialog when the account changes", async () => {
    const user = userEvent.setup();
    const page = renderPage();
    await openShareDialog(user);
    expect(await screen.findByLabelText("Invite people")).toBeInTheDocument();
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => json({ artifacts: [], has_more: false })),
    );
    useAuthorizedMock.mockReturnValue({ accessToken: "second-test-token", userId: "u2", userRole: "Internal User" });

    page.rerender(<Artifacts />);

    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(screen.queryByRole("link", { name: HOSTILE_TITLE })).not.toBeInTheDocument();
  });

  it("saves the people picked in the share dialog as a PATCH with their user IDs", async () => {
    const user = userEvent.setup();
    renderPage();

    await openShareDialog(user);
    const input = await screen.findByLabelText("Invite people");
    await user.click(input);
    await user.type(input, "bo");
    await waitFor(() => expect(userSearches()).toContain("bo"), { timeout: 2000 });
    const list = await screen.findByTestId("paginated-multi-select-list");
    await user.click(await within(list).findByText("bo@example.com", undefined, { timeout: 2000 }));
    await user.click(screen.getByRole("button", { name: "Save" }));

    await waitFor(() =>
      expect(requests("PATCH")).toEqual([
        {
          method: "PATCH",
          path: "/artifact/art-1",
          body: { expected_updated_at: OWNED.updated_at, visibility: "private", share_with: ["u-ana", "u-bo"] },
        },
      ]),
    );
  });

  it("saves sharing once when Save is clicked again right after the first click", async () => {
    const user = userEvent.setup();
    renderPage();

    await openShareDialog(user);
    const save = screen.getByRole("button", { name: "Save" });
    fireEvent.click(save);
    fireEvent.click(save);

    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    expect(requests("PATCH")).toHaveLength(1);
  });

  it("shows who is already invited and withdraws every invite when they are all removed", async () => {
    const user = userEvent.setup();
    renderPage();

    await openShareDialog(user);
    expect(await screen.findByText("ana@example.com")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Remove all invites" }));
    await user.click(screen.getByRole("button", { name: "Save" }));

    await waitFor(() =>
      expect(requests("PATCH").map((request) => request.body)).toEqual([
        { expected_updated_at: OWNED.updated_at, visibility: "private", share_with: [] },
      ]),
    );
  });

  it("offers only the people already invited once an admin turned sharing off", async () => {
    sharingTurnedOff = true;
    const user = userEvent.setup();
    renderPage();

    await openShareDialog(user);
    expect(await screen.findByText(/An admin has turned sharing off for this artifact/)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Remove all invites" }));
    const input = await screen.findByLabelText("Invite people");
    await user.click(input);
    await user.type(input, "o");
    const list = await screen.findByTestId("paginated-multi-select-list");
    expect(within(list).queryByText("bo@example.com")).not.toBeInTheDocument();
    expect(userSearches()).toEqual([]);
    await user.click(await within(list).findByText("ana@example.com"));
    await user.click(screen.getByRole("button", { name: "Save" }));

    await waitFor(() =>
      expect(requests("PATCH").map((request) => request.body)).toEqual([
        { expected_updated_at: OWNED.updated_at, visibility: "private", share_with: ["u-ana"] },
      ]),
    );
  });

  it("says why nobody can be picked when the gateway does not let this user search for people", async () => {
    userSearchRefusal = "scope_user_search_to_org is enabled. Only admins can search users.";
    const user = userEvent.setup();
    renderPage();

    await openShareDialog(user);

    expect(await screen.findByRole("alert")).toHaveTextContent(userSearchRefusal);
  });

  it("shows a pending confirmation until the artifact deletion completes", async () => {
    const deletion = Promise.withResolvers<void>();
    vi.stubGlobal(
      "fetch",
      vi.fn(async (request: Request) => {
        if (request.method === "DELETE") await deletion.promise;
        return respond(request);
      }),
    );
    const user = userEvent.setup();
    renderPage();

    await user.click(await screen.findByRole("button", { name: `Open actions for ${HOSTILE_TITLE}` }));
    await user.click(await screen.findByRole("menuitem", { name: "Delete" }));
    await user.click(await screen.findByRole("button", { name: "Delete" }));

    expect(await screen.findByRole("button", { name: "Deleting..." })).toBeDisabled();
    deletion.resolve();

    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    expect(requests("DELETE").map((request) => request.path)).toEqual(["/artifact/art-1"]);
  });

  it("lists only personal shares when Shared with me is selected", async () => {
    const user = userEvent.setup();
    renderPage();
    await screen.findByRole("link", { name: "Roadmap" });
    await user.click(screen.getByRole("tab", { name: "Shared with me" }));
    await waitFor(() => expect(requests("GET").at(-1)?.path).toBe("/artifact/list?scope=shared"));
    const explore = screen.getByRole("link", { name: "Explore Open gallery" });
    expect(explore).toHaveAccessibleDescription("Browse artifacts shared across your gateway.");
    expect(explore).toHaveAttribute("href", "/ui/artifacts/explore");
    await user.click(screen.getByRole("button", { name: "Library options" }));
    expect(await screen.findByRole("menuitem", { name: "Refresh" })).toBeInTheDocument();
    expect(screen.queryByRole("menuitem", { name: "Manage all artifacts" })).not.toBeInTheDocument();
  });

  it("links admins from library options to the gateway-wide table", async () => {
    useAuthorizedMock.mockReturnValue({ accessToken: "test-token", userId: "u1", userRole: "Admin" });
    const user = userEvent.setup();
    const page = renderPage();
    await user.click(await screen.findByRole("button", { name: "Library options" }));
    expect(await screen.findByRole("menuitem", { name: "Manage all artifacts" })).toHaveAttribute(
      "href",
      "/ui/artifacts/manage",
    );

    page.rerender(<Manage />);
    expect(await screen.findByRole("table")).toBeInTheDocument();
    await waitFor(() => expect(requests("GET").map((r) => r.path)).toContain("/artifact/list?scope=manage"));
  });

  it.each([
    { Page: Artifacts, collection: "a private library", inExplore: false },
    { Page: Explore, collection: "Explore", inExplore: true },
  ])("shows and reuses a visible preview in $collection", async ({ Page, inExplore }) => {
    const artifact = { ...SHARED, in_explore: inExplore };
    const download = vi.fn(() => json({ ...artifact, source: { format: "markdown", content: "Preview text" } }));
    vi.stubGlobal("fetch", (request: Request) =>
      new URL(request.url).pathname === "/artifact/art-2"
        ? download()
        : json({ artifacts: [artifact], has_more: false, allow_sharing_with_everyone: true }),
    );
    let setVisible: (visible: boolean) => void;
    vi.stubGlobal(
      "IntersectionObserver",
      class {
        constructor(notify: (entries: { isIntersecting: boolean }[]) => void) {
          setVisible = (visible) => notify([{ isIntersecting: visible }]);
        }
        observe() {}
        disconnect() {}
      },
    );
    const client = new QueryClient();
    const view = renderWithProviders(
      <QueryClientProvider client={client}>
        <Page />
      </QueryClientProvider>,
    );
    try {
      await screen.findByRole("link", { name: "Roadmap" });
      act(() => setVisible(true));
      expect(await screen.findByText("Preview text")).toBeInTheDocument();
      act(() => setVisible(false));
      expect(screen.queryByText("Preview text")).not.toBeInTheDocument();
      act(() => setVisible(true));
      expect(await screen.findByText("Preview text")).toBeInTheDocument();
      expect(download).toHaveBeenCalledTimes(1);
    } finally {
      view.unmount();
      client.clear();
      vi.unstubAllGlobals();
    }
  });

  it("retries a failed card preview when the library is refreshed", async () => {
    const user = userEvent.setup();
    const artifact = { ...SHARED, in_explore: false };
    let previewAvailable = false;
    vi.stubGlobal("fetch", (request: Request) => {
      if (new URL(request.url).pathname === "/artifact/list") return json({ artifacts: [artifact], has_more: false });
      return previewAvailable
        ? json({ ...artifact, source: { format: "markdown", content: "Recovered preview" } })
        : json({ detail: "Preview unavailable" }, 503);
    });
    vi.stubGlobal(
      "IntersectionObserver",
      class {
        constructor(private notify: (entries: { isIntersecting: boolean }[]) => void) {}
        observe() {
          this.notify([{ isIntersecting: true }]);
        }
        disconnect() {}
      },
    );
    renderPage();

    await screen.findByText("Preview unavailable");
    previewAvailable = true;
    await user.click(screen.getByRole("button", { name: "Library options" }));
    await user.click(await screen.findByRole("menuitem", { name: "Refresh" }));
    expect(await screen.findByText("Recovered preview")).toBeInTheDocument();
  });

  it("loads the next page after the rows already shown", async () => {
    pagedListing = true;
    const user = userEvent.setup();
    renderPage();

    await user.click(await screen.findByRole("button", { name: "Load more" }));

    expect(await screen.findByText("Older plan")).toBeInTheDocument();
    expect(screen.getByText("Roadmap")).toBeInTheDocument();
    expect(requests("GET").map((request) => request.path)).toEqual([
      "/artifact/list?scope=library",
      "/artifact/list?scope=library&offset=2",
    ]);
    expect(screen.queryByRole("button", { name: "Load more" })).not.toBeInTheDocument();
  });
});
