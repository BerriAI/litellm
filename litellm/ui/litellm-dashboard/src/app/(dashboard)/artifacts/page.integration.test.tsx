import { fireEvent, screen, waitFor } from "@testing-library/react";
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
  shared_with: ["ana@example.com"],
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

const recorded: RecordedRequest[] = [];
let pagedListing = false;
const requests = () => recorded;

const respond = async (request: Request): Promise<Response> => {
  const url = new URL(request.url);
  const text = await request.text();
  recorded.push({
    method: request.method,
    path: `${url.pathname}${url.search}`,
    body: text ? JSON.parse(text) : undefined,
  });
  const listing = url.searchParams.has("offset")
    ? { artifacts: [OLDER], has_more: false, allow_public_links: false }
    : { artifacts: [OWNED, SHARED], has_more: pagedListing, allow_public_links: false };
  const payload =
    request.method === "GET"
      ? listing
      : { ...OWNED, shared_with: text ? JSON.parse(text).share_with : OWNED.shared_with };
  return new Response(JSON.stringify(payload), { status: 200, headers: { "content-type": "application/json" } });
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

  it("saves the invite list from the share dialog as a PATCH with normalized addresses", async () => {
    const user = userEvent.setup();
    renderPage();

    await user.click(await screen.findByRole("button", { name: "Open actions for <img src=x onerror=alert(1)>" }));
    await user.click(await screen.findByRole("menuitem", { name: "Share" }));
    fireEvent.change(await screen.findByLabelText("Invite people"), {
      target: { value: "Ana@Example.com, bo@example.com" },
    });
    await user.click(screen.getByRole("button", { name: "Save" }));

    await waitFor(() =>
      expect(requests().filter((request) => request.method === "PATCH")).toEqual([
        {
          method: "PATCH",
          path: "/artifact/art-1",
          body: { visibility: "private", share_with: ["ana@example.com", "bo@example.com"] },
        },
      ]),
    );
  });

  it("shows the saved invite list when sharing again from the open viewer", async () => {
    const user = userEvent.setup();
    renderPage();

    await user.click(await screen.findByRole("button", { name: "Open actions for <img src=x onerror=alert(1)>" }));
    await user.click(await screen.findByRole("menuitem", { name: "View" }));
    await user.click(await screen.findByRole("button", { name: "Share" }));
    fireEvent.change(await screen.findByLabelText("Invite people"), { target: { value: "bo@example.com" } });
    await user.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(screen.queryByLabelText("Invite people")).not.toBeInTheDocument());

    await user.click(await screen.findByRole("button", { name: "Share" }));

    expect(await screen.findByLabelText("Invite people")).toHaveValue("bo@example.com");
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
