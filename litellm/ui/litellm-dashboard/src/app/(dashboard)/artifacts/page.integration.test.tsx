import { screen, waitFor, within } from "@testing-library/react";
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

const HOSTILE_TITLE = "<img src=x onerror=alert(1)>";
const OWNED = {
  artifact_id: "art-1",
  title: HOSTILE_TITLE,
  visibility: "private",
  shared_with: [{ user_id: "u-ana", user_email: "ana@example.com" }],
  owner_user_id: "u1",
  team_id: "team-a",
  updated_at: "2026-12-01T00:00:00+00:00",
  can_edit: true,
};
const SHARED = {
  ...OWNED,
  artifact_id: "art-2",
  title: "Roadmap",
  owner_user_id: "u2",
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
  if (url.pathname === "/.well-known/litellm-ui-config") return json({ artifacts_enabled: !artifactsOff });
  if (url.pathname === "/user/filter/ui") {
    if (userSearchRefusal) return json({ detail: { error: userSearchRefusal } }, 403);
    const search = (url.searchParams.get("search") ?? "").toLowerCase();
    return json(USERS.filter((user) => `${user.user_id} ${user.user_email ?? ""}`.includes(search)));
  }
  if (artifactsOff) return json({ detail: "Artifact not found" }, 404);
  const sharing = { allow_public_links: false, allow_sharing_with_everyone: true };
  if (request.method === "GET") {
    const term = url.searchParams.get("search")?.toLowerCase() ?? "";
    const offset = Number(url.searchParams.get("offset") ?? 0);
    const matching = (pagedListing ? [OWNED, SHARED, OLDER] : [OWNED, SHARED]).filter((artifact) =>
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

const renderPage = () => {
  useAuthorizedMock.mockReturnValue({ accessToken: "test-token", userId: "u1", userRole: "Internal User" });
  return renderWithProviders(<Artifacts />);
};

describe("Artifacts page", () => {
  beforeEach(() => {
    testQueryClient.clear();
    vi.clearAllMocks();
    recorded.length = 0;
    pagedListing = false;
    artifactsOff = false;
    userSearchRefusal = null;
    vi.stubGlobal("fetch", vi.fn(respond));
  });

  it("lists artifacts as links to the viewer page, with model-written titles as text and never as markup", async () => {
    renderPage();

    const link = await screen.findByRole("link", { name: HOSTILE_TITLE });

    expect(new URL(link.getAttribute("href") ?? "", "http://gateway.test").search).toBe("?id=art-1");
    expect(link).toHaveAttribute("target", "_blank");
    expect(screen.getByRole("link", { name: "Roadmap" })).toBeInTheDocument();
    expect(screen.queryByRole("img")).not.toBeInTheDocument();
  });

  it("shows the Artifacts MCP endpoint before a client is connected", async () => {
    const user = userEvent.setup();
    renderPage();
    await user.click(await screen.findByRole("button", { name: "Connect Artifacts MCP" }));
    const connection = within(screen.getByRole("dialog", { name: "Connect Artifacts MCP" }));
    expect(connection.getByText(`${window.location.origin}/mcp?tools=artifacts`)).toBeInTheDocument();
    expect(connection.getByText("litellm_publish_artifact")).toBeInTheDocument();
  });

  it("says artifacts are off when the gateway has none configured, after asking once", async () => {
    artifactsOff = true;

    renderPage();

    expect(await screen.findByText("Artifacts are off on this gateway")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Artifacts quick start" })).toHaveAttribute(
      "href",
      "https://docs.litellm.ai/docs/mcp_artifacts#quick-start",
    );
    expect(screen.queryByRole("table")).not.toBeInTheDocument();
    await new Promise((resolve) => setTimeout(resolve, 50));
    expect(requests("GET").filter((request) => request.path === "/artifact/list")).toHaveLength(1);
    expect(screen.queryByRole("button", { name: "Connect Artifacts MCP" })).not.toBeInTheDocument();
  });

  it("finds a title on an unloaded page without requiring Load more", async () => {
    pagedListing = true;
    const user = userEvent.setup();
    renderPage();
    await screen.findByRole("link", { name: "Roadmap" });

    await user.type(screen.getByPlaceholderText("Search titles…"), "OLDER");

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

  it("loads the next page after the rows already shown", async () => {
    pagedListing = true;
    const user = userEvent.setup();
    renderPage();

    await user.click(await screen.findByRole("button", { name: "Load more" }));

    expect(await screen.findByText("Older plan")).toBeInTheDocument();
    expect(screen.getByText("Roadmap")).toBeInTheDocument();
    expect(
      requests("GET")
        .map((request) => request.path)
        .filter((path) => path.startsWith("/artifact/list")),
    ).toEqual(["/artifact/list", "/artifact/list?offset=2"]);
    expect(screen.queryByRole("button", { name: "Load more" })).not.toBeInTheDocument();
  });
});
