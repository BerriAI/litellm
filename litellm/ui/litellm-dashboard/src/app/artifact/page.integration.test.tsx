import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import ArtifactPage from "./page";
import { artifactFrameDocument } from "@/app/(dashboard)/artifacts/utils";
import { renderWithProviders, testQueryClient } from "../../../tests/test-utils";

const { session, link, redirectToLoginMock, clearTokenCookiesMock } = vi.hoisted(() => ({
  session: { signedIn: true, loading: false },
  link: { search: "?id=art-1" },
  redirectToLoginMock: vi.fn(),
  clearTokenCookiesMock: vi.fn(),
}));

vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  useSearchParams: () => new URLSearchParams(link.search),
}));
vi.mock("@/contexts/AuthContext", () => ({
  useAuth: () => ({
    authLoading: session.loading,
    token: session.signedIn ? "session-token" : null,
    userID: session.signedIn ? "alice" : null,
    userRole: session.signedIn ? "Internal User" : "",
  }),
}));
vi.mock("@/app/(dashboard)/hooks/redirectToLogin", () => ({ redirectToLogin: redirectToLoginMock }));
vi.mock("@/utils/cookieUtils", () => ({ clearTokenCookies: clearTokenCookiesMock, getCookie: () => null }));

const PAGE = `<!doctype html><h1 id="q4">Q4</h1><script>document.title = "ran"</script>`;
const ARTIFACT = {
  artifact_id: "art-1",
  title: "Q4 report",
  visibility: "team",
  owner_user_id: "alice",
  owner_user_email: "alice@example.com",
  team_id: "team-a",
  shared_with: [],
  updated_at: "2026-12-01T00:00:00+00:00",
  can_edit: false,
  allow_public_links: false,
  allow_sharing_with_everyone: false,
  source: { format: "html", content: PAGE },
  content_hash: "b".repeat(64),
};

let answers: Record<string, { status: number; body: unknown }> = {};
const asked: string[] = [];
const patched: { path: string; body: unknown }[] = [];

const respond = async (request: Request): Promise<Response> => {
  const url = new URL(request.url);
  asked.push(`${url.pathname}${url.search}`);
  if (request.method === "PATCH") {
    const body = JSON.parse(await request.text());
    patched.push({ path: url.pathname, body });
  }
  const answer = answers[`${request.method} ${url.pathname}`] ??
    answers[url.pathname] ?? { status: 404, body: { detail: "Artifact not found" } };
  return new Response(JSON.stringify(answer.body), {
    status: answer.status,
    headers: { "content-type": "application/json" },
  });
};

describe("Artifact viewer page", () => {
  beforeEach(() => {
    testQueryClient.clear();
    vi.clearAllMocks();
    asked.length = 0;
    patched.length = 0;
    answers = {};
    session.signedIn = true;
    session.loading = false;
    link.search = "?id=art-1";
    vi.stubGlobal("fetch", vi.fn(respond));
  });

  it("shows a signed-in viewer the page inside a sandboxed frame, under a notice naming the owner's email", async () => {
    answers["/artifact/art-1"] = { status: 200, body: ARTIFACT };

    renderWithProviders(<ArtifactPage />);

    const frame = await screen.findByTitle("Artifact: Q4 report");
    expect(frame).toHaveAttribute("sandbox", "allow-scripts");
    expect(frame).toHaveAttribute("srcdoc", artifactFrameDocument(PAGE));
    expect(screen.getByRole("note")).toHaveTextContent("Published through this gateway by user alice@example.com");
    expect(screen.queryByRole("button", { name: "Share" })).not.toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: "Q4" })).not.toBeInTheDocument();
    await waitFor(() => expect(asked).toEqual(["/artifact/art-1", "/artifact/art-1/comments"]));
  });

  it("requires the active inner frame and pins the confirmed URL to the first allowed request", async () => {
    answers["/artifact/art-1"] = {
      status: 200,
      body: { ...ARTIFACT, viewer_policy: { allowed_link_domains: ["docs.example.org"], allowed_image_domains: [] } },
    };
    renderWithProviders(<ArtifactPage />);
    const outer = await screen.findByTitle<HTMLIFrameElement>("Artifact: Q4 report");
    const inner = document.createElement("iframe");
    outer.contentDocument?.body.append(inner);
    const activation = { isActive: false };
    Object.defineProperty(navigator, "userActivation", { configurable: true, value: activation });
    const send = (source: Window | null, href: string) => {
      fireEvent(window, new MessageEvent("message", { source, data: { type: "artifact-link", href } }));
    };
    const guide = "https://docs.example.org/start";
    try {
      send(inner.contentWindow, guide);
      activation.isActive = true;
      send(window, guide);
      send(outer.contentWindow, guide);
      send(inner.contentWindow, "https://example.org");
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
      send(inner.contentWindow, guide);
      send(inner.contentWindow, "https://docs.example.org/changed");
      expect(await screen.findByRole("link", { name: "Open link" })).toHaveAttribute("href", guide);
    } finally {
      Reflect.deleteProperty(navigator, "userActivation");
    }
  });

  it.each([true, false])("ignores policy for public artifacts with signedIn=%s", async (signedIn) => {
    session.signedIn = signedIn;
    answers[signedIn ? "/artifact/art-1" : "/public/artifact"] = {
      status: 200,
      body: {
        ...ARTIFACT,
        visibility: "public",
        viewer_policy: {
          allowed_link_domains: ["*"],
          allowed_image_domains: ["example.org"],
          allowed_data_origins: ["https://data.example.org"],
        },
      },
    };
    renderWithProviders(<ArtifactPage />);
    expect(await screen.findByTitle("Artifact: Q4 report")).toHaveAttribute("srcdoc", artifactFrameDocument(PAGE));
  });

  it("confirms a permitted Markdown link and isolates the approved image", async () => {
    const user = userEvent.setup();
    answers["/artifact/art-1"] = {
      status: 200,
      body: {
        ...ARTIFACT,
        viewer_policy: { allowed_link_domains: ["docs.example.org"], allowed_image_domains: ["*.images.example.org"] },
        source: {
          format: "markdown",
          content:
            "[Guide](https://docs.example.org/start) [Blocked](https://example.org) ![Chart](https://cdn.images.example.org/chart.png) ![Other](https://example.org/a.png)",
        },
      },
    };
    renderWithProviders(<ArtifactPage />);
    const chart = await screen.findByTitle("Chart");
    expect(chart).toHaveAttribute("sandbox", "");
    expect(chart).toHaveAttribute("srcdoc", expect.stringContaining("https://cdn.images.example.org/chart.png"));
    expect(screen.queryByTitle("Other")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Blocked" })).not.toBeInTheDocument();
    const guide = screen.getByRole("button", { name: "Guide" });
    await user.click(guide);
    const target = await screen.findByRole("link", { name: "Open link" });
    expect(target).toHaveAttribute("href", "https://docs.example.org/start");
    expect(target).toHaveAttribute("rel", "noopener noreferrer");
    expect(target).toHaveAttribute("target", "_blank");
    await user.click(screen.getByRole("button", { name: "Cancel" }));
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });

  it("opens a Markdown document with nested sections, distinct duplicate headings, and inert author content", async () => {
    const user = userEvent.setup();
    answers["/artifact/art-1"] = {
      status: 200,
      body: {
        ...ARTIFACT,
        content_hash: "a".repeat(64),
        source: {
          format: "markdown",
          content:
            "# Review\n\n## Results\n\n### Timing\n\nFirst sample.\n\n## Results\n\n![Chart](https://example.org/chart.png) [Source](https://example.org) <b>literal</b>",
        },
      },
    };
    renderWithProviders(<ArtifactPage />);
    expect(await screen.findByRole("heading", { name: "Review" })).toBeVisible();
    expect(screen.getByText(/<b>literal<\/b>/)).toBeVisible();
    expect(screen.queryByRole("img", { name: "Chart" })).not.toBeInTheDocument();
    expect(screen.queryByRole("link", { name: "Source" })).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Outline" }));
    const results = await screen.findAllByRole("link", { name: "Results" });
    expect(results.map((link) => link.getAttribute("href"))).toEqual(["#section-results", "#section-results-1"]);
    expect(screen.getByRole("link", { name: "Timing" })).toHaveAttribute("href", "#section-timing");
  });

  it("resolves links to the document title and headings inside quotes and lists", async () => {
    answers["/artifact/art-1"] = {
      status: 200,
      body: {
        ...ARTIFACT,
        content_hash: "a".repeat(64),
        source: {
          format: "markdown",
          content: [
            "# Report",
            "> ## Findings",
            "- ### Findings",
            "[Top](#report) [Quote](#findings) [List](#findings-1)",
          ].join("\n\n"),
        },
      },
    };
    renderWithProviders(<ArtifactPage />);
    const title = await screen.findByRole("heading", { name: "Report" });
    const [quote, list] = screen.getAllByRole("heading", { name: "Findings" });
    for (const [label, target] of [
      ["Top", title],
      ["Quote", quote],
      ["List", list],
    ] as const) {
      expect(target.id).not.toBe("");
      expect(screen.getByRole("link", { name: label })).toHaveAttribute("href", `#${target.id}`);
    }
    expect(screen.queryByRole("button", { name: "Outline" })).not.toBeInTheDocument();
  });

  it("links a footnote to its definition and back to each reference", async () => {
    answers["/artifact/art-1"] = {
      status: 200,
      body: {
        ...ARTIFACT,
        content_hash: "a".repeat(64),
        source: {
          format: "markdown",
          content: "First[^note] then again[^note].\n\n[^note]: Supporting evidence.",
        },
      },
    };
    renderWithProviders(<ArtifactPage />);
    const citations = await screen.findAllByRole("link", { name: "1" });
    const definition = screen.getByRole("listitem");
    const backLinks = screen.getAllByRole("link", { name: /back to reference/i });
    expect(definition).toHaveTextContent("Supporting evidence.");
    expect(backLinks).toHaveLength(2);
    expect(citations).toHaveLength(2);
    for (const [index, citation] of citations.entries()) {
      expect(citation).toHaveAccessibleDescription("Footnotes");
      expect(citation).toHaveAttribute("href", `#${definition.id}`);
      expect(citation.id).not.toBe("");
      expect(backLinks[index]).toHaveAttribute("href", `#${citation.id}`);
    }
  });

  it("falls back to the owner's user id in the notice when the owner has no email", async () => {
    answers["/artifact/art-1"] = { status: 200, body: { ...ARTIFACT, owner_user_email: null } };

    renderWithProviders(<ArtifactPage />);

    expect(await screen.findByTitle("Artifact: Q4 report")).toBeInTheDocument();
    expect(screen.getByRole("note")).toHaveTextContent("Published through this gateway by user alice");
  });

  it("lets an editor open the Share dialog from the banner and save updated sharing settings", async () => {
    const user = userEvent.setup();
    const editable = {
      ...ARTIFACT,
      can_edit: true,
      allow_public_links: true,
      allow_sharing_with_everyone: true,
    };
    answers["GET /artifact/art-1"] = { status: 200, body: editable };
    answers["GET /user/filter/ui"] = {
      status: 200,
      body: [{ user_id: "bob", user_email: "bob@example.com" }],
    };
    answers["PATCH /artifact/art-1"] = {
      status: 200,
      body: {
        ...editable,
        visibility: "everyone",
        updated_at: "2026-12-01T00:01:00+00:00",
      },
    };

    renderWithProviders(<ArtifactPage />);

    await user.click(await screen.findByRole("button", { name: "Share" }));
    expect(await screen.findByRole("dialog")).toHaveTextContent("Share Q4 report");

    await user.click(screen.getByRole("combobox", { name: "Visibility" }));
    await user.click(await screen.findByRole("option", { name: "Everyone on this gateway" }));
    await user.click(screen.getByRole("button", { name: "Save" }));

    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    expect(patched).toEqual([
      {
        path: "/artifact/art-1",
        body: {
          visibility: "everyone",
          share_with: [],
          expected_updated_at: "2026-12-01T00:00:00+00:00",
        },
      },
    ]);
  });

  it("stops showing a page once the gateway refuses it on a later fetch", async () => {
    answers["/artifact/art-1"] = { status: 200, body: ARTIFACT };
    renderWithProviders(<ArtifactPage />);
    expect(await screen.findByTitle("Artifact: Q4 report")).toBeInTheDocument();

    answers["/artifact/art-1"] = { status: 404, body: { detail: "Artifact not found" } };
    await testQueryClient.refetchQueries();

    expect(await screen.findByText("This artifact cannot be opened")).toBeInTheDocument();
    expect(screen.queryByTitle("Artifact: Q4 report")).not.toBeInTheDocument();
  });

  it("asks for the artifact only once the session and the gateway's address are known", async () => {
    answers["/artifact/art-1"] = { status: 200, body: ARTIFACT };
    session.loading = true;

    const { rerender } = renderWithProviders(<ArtifactPage />);
    expect(await screen.findByText("Loading artifact…")).toBeInTheDocument();
    const askedWhileLoading = [...asked];
    session.loading = false;
    rerender(<ArtifactPage />);

    expect(await screen.findByTitle("Artifact: Q4 report")).toBeInTheDocument();
    expect(askedWhileLoading).toEqual([]);
    await waitFor(() => expect(asked).toEqual(["/artifact/art-1", "/artifact/art-1/comments"]));
  });

  it("opens a public artifact for a visitor who is not signed in, through the public route", async () => {
    session.signedIn = false;
    answers["/public/artifact"] = { status: 200, body: { ...ARTIFACT, visibility: "public" } };

    renderWithProviders(<ArtifactPage />);

    expect(await screen.findByTitle("Artifact: Q4 report")).toBeInTheDocument();
    expect(asked).toEqual(["/public/artifact?artifact_id=art-1"]);
    expect(redirectToLoginMock).not.toHaveBeenCalled();
  });

  it("sends a visitor who is not signed in to sign in when the artifact is not public", async () => {
    session.signedIn = false;

    renderWithProviders(<ArtifactPage />);

    await waitFor(() => expect(redirectToLoginMock).toHaveBeenCalledTimes(1));
    expect(screen.queryByText("This artifact cannot be opened")).not.toBeInTheDocument();
  });

  it("sends a viewer whose session the gateway no longer accepts back to sign in, without the old cookie", async () => {
    answers["/artifact/art-1"] = { status: 401, body: { detail: "Authentication Error" } };

    renderWithProviders(<ArtifactPage />);

    await waitFor(() => expect(redirectToLoginMock).toHaveBeenCalledTimes(1));
    expect(clearTokenCookiesMock).toHaveBeenCalledTimes(1);
    expect(screen.queryByText("This artifact cannot be opened")).not.toBeInTheDocument();
  });

  it("tells a signed-in viewer the artifact cannot be opened, without saying whether it exists", async () => {
    renderWithProviders(<ArtifactPage />);

    expect(await screen.findByText("This artifact cannot be opened")).toBeInTheDocument();
    expect(screen.getByText("It does not exist, or it has not been shared with you.")).toBeInTheDocument();
    expect(redirectToLoginMock).not.toHaveBeenCalled();
    expect(clearTokenCookiesMock).not.toHaveBeenCalled();
  });

  it("asks the gateway for nothing when the link names no artifact", async () => {
    link.search = "";

    renderWithProviders(<ArtifactPage />);

    expect(await screen.findByText("This link has no artifact in it.")).toBeInTheDocument();
    expect(asked).toEqual([]);
  });
  it("lets a signed-in viewer read a teammate's thread, comment on the page, and resolve the thread", async () => {
    const thread = {
      comment_id: "c-1",
      artifact_id: "art-1",
      parent_id: null,
      author_user_id: "bob",
      author_email: "bob@example.com",
      body: "Use the Q3 baseline",
      anchor: null,
      resolved: false,
      resolved_by: null,
      created_at: "2026-12-01T00:00:00+00:00",
      can_delete: false,
    };
    answers["/artifact/art-1"] = { status: 200, body: ARTIFACT };
    answers["GET /artifact/art-1/comments"] = { status: 200, body: { comments: [thread] } };
    answers["POST /artifact/art-1/comments"] = { status: 200, body: { ...thread, comment_id: "c-2" } };
    answers["PATCH /artifact/art-1/comments/c-1"] = { status: 200, body: { ...thread, resolved: true } };
    const posted: unknown[] = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (request: Request) => {
        if (request.method === "POST") posted.push(JSON.parse(await request.clone().text()));
        return respond(request);
      }),
    );
    const user = userEvent.setup();

    renderWithProviders(<ArtifactPage />);
    await user.click(await screen.findByRole("button", { name: "1 open comment" }));

    const panel = screen.getByRole("complementary", { name: "Comments" });
    expect(await within(panel).findByRole("listitem", { name: "Comment by bob@example.com" })).toHaveTextContent(
      "Use the Q3 baseline",
    );
    fireEvent.change(within(panel).getByRole("textbox", { name: /whole page/ }), {
      target: { value: "Shorten the summary" },
    });
    await user.click(within(panel).getByRole("button", { name: "Comment" }));
    await waitFor(() => expect(posted).toEqual([{ body: "Shorten the summary", anchor: null }]));

    await user.click(within(panel).getByRole("button", { name: "Resolve" }));
    await waitFor(() => expect(patched).toEqual([{ path: "/artifact/art-1/comments/c-1", body: { resolved: true } }]));
  });

  it("opens comments even when browser storage throws and blocks overlong comments before sending", async () => {
    const setItemSpy = vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new Error("QuotaExceededError");
    });
    answers["/artifact/art-1"] = { status: 200, body: ARTIFACT };
    answers["GET /artifact/art-1/comments"] = { status: 200, body: { comments: [] } };
    const user = userEvent.setup();

    try {
      renderWithProviders(<ArtifactPage />);
      await user.click(await screen.findByRole("button", { name: "Comment" }));

      const panel = screen.getByRole("complementary", { name: "Comments" });
      fireEvent.change(within(panel).getByRole("textbox", { name: /whole page/ }), {
        target: { value: "x".repeat(4001) },
      });

      expect(within(panel).getByRole("alert")).toHaveTextContent("Comments can be at most 4000 characters");
      expect(within(panel).getByRole("button", { name: "Comment" })).toBeDisabled();
    } finally {
      setItemSpy.mockRestore();
    }
  });

  it("ignores duplicate Ctrl+Enter submits while a save is pending and keeps the draft when a save fails", async () => {
    answers["/artifact/art-1"] = { status: 200, body: ARTIFACT };
    answers["GET /artifact/art-1/comments"] = { status: 200, body: { comments: [] } };
    let finishPost: ((response: Response) => void) | undefined;
    let postCount = 0;
    vi.stubGlobal(
      "fetch",
      vi.fn((request: Request) => {
        if (request.method === "POST") {
          postCount += 1;
          return new Promise<Response>((resolve) => {
            finishPost = resolve;
          });
        }
        return respond(request);
      }),
    );
    const user = userEvent.setup();

    renderWithProviders(<ArtifactPage />);
    await user.click(await screen.findByRole("button", { name: "Comment" }));

    const panel = screen.getByRole("complementary", { name: "Comments" });
    const input = within(panel).getByRole("textbox", { name: /whole page/ });
    fireEvent.change(input, { target: { value: "Keep this draft" } });
    fireEvent.keyDown(input, { key: "Enter", ctrlKey: true });
    await waitFor(() => expect(postCount).toBe(1));
    fireEvent.keyDown(input, { key: "Enter", ctrlKey: true });
    expect(postCount).toBe(1);

    finishPost?.(
      new Response(JSON.stringify({ detail: "Temporary failure" }), {
        status: 500,
        headers: { "content-type": "application/json" },
      }),
    );
    await waitFor(() => expect(within(panel).getByRole("button", { name: "Comment" })).toBeEnabled());
    expect(input).toHaveValue("Keep this draft");
  });

  it("shows a load error instead of an empty state when the initial comments request fails", async () => {
    answers["/artifact/art-1"] = { status: 200, body: ARTIFACT };
    answers["GET /artifact/art-1/comments"] = { status: 500, body: { detail: "Backend unavailable" } };
    const user = userEvent.setup();

    renderWithProviders(<ArtifactPage />);
    await user.click(await screen.findByRole("button", { name: "Comment" }));

    const panel = screen.getByRole("complementary", { name: "Comments" });
    expect(await within(panel).findByRole("alert")).toHaveTextContent(
      "Could not load comments. Retrying automatically.",
    );
    expect(within(panel).queryByText(/No open comments/)).not.toBeInTheDocument();
  });
});
