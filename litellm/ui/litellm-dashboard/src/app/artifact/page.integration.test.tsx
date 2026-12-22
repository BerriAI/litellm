import { fireEvent, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { Comments } from "./Comments";
import ArtifactPage from "./page";
import { artifactFrameDocument } from "@/app/(dashboard)/artifacts/utils";
import { toast } from "@/lib/toast";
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
    expect(asked).toEqual(["/artifact/art-1", "/artifact/art-1/comments"]);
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
    expect(asked).toEqual(["/artifact/art-1", "/artifact/art-1/comments"]);
  });

  it("keeps a draft across close and reopens with working controls after a pending save", async () => {
    const user = userEvent.setup();
    localStorage.removeItem("artifact-comments-tip-dismissed");
    answers["/artifact/art-1"] = { status: 200, body: ARTIFACT };
    answers["/artifact/art-1/comments"] = { status: 200, body: { threads: [] } };
    renderWithProviders(<ArtifactPage />);
    await user.click(await screen.findByRole("button", { name: "Add a comment" }));
    fireEvent.change(await screen.findByRole("textbox"), { target: { value: "Check the numbers" } });
    await user.click(screen.getByRole("button", { name: "Close comments" }));
    expect(screen.queryByRole("textbox")).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Comments" }));
    expect(await screen.findByRole("textbox")).toHaveValue("Check the numbers");
    await user.click(screen.getByRole("textbox"));
    const save = Promise.withResolvers<Response>();
    vi.mocked(fetch).mockReturnValueOnce(save.promise);
    await user.keyboard("{Control>}{Enter}{/Control}");
    expect(screen.getByRole("textbox")).toBeDisabled();
    await user.click(screen.getByRole("button", { name: "Close comments" }));
    save.resolve(new Response(JSON.stringify({ comment_id: "first" }), { status: 201 }));
    await user.click(screen.getByRole("button", { name: "Comments" }));
    await waitFor(() => expect(screen.getByRole("textbox")).toBeEnabled());
    expect(screen.getByRole("textbox")).toHaveValue("");
    await user.click(screen.getByRole("button", { name: "Close comments" }));
    expect(screen.queryByText("Discuss this artifact")).not.toBeInTheDocument();
    expect(localStorage.getItem("artifact-comments-tip-dismissed")).toBe("1");
  });

  it.each([201, 409])("keeps the new selection and shows why a comment failed (POST %i)", async (status) => {
    const user = userEvent.setup();
    const article = document.createElement("article");
    article.textContent = "First Second";
    const panel = (offsets: string) => (
      <Comments
        open
        id="art-1"
        scope="reader"
        fingerprint={ARTIFACT.content_hash}
        discussion={{ article, selection: `#passage-${ARTIFACT.content_hash}-${offsets}` }}
        close={vi.fn()}
      />
    );
    answers["/artifact/art-1/comments"] = { status: 200, body: { threads: [] } };
    const { rerender } = renderWithProviders(panel("0-5"));
    fireEvent.change(await screen.findByRole("textbox"), { target: { value: "First question" } });
    const pending = Promise.withResolvers<Response>();
    vi.mocked(fetch).mockReturnValueOnce(pending.promise);
    await user.click(screen.getByRole("button", { name: "Comment" }));
    expect(screen.getByRole("textbox")).toBeDisabled();
    rerender(panel("6-12"));
    expect(screen.getByRole("textbox")).toHaveValue("First question");
    const reason = "Select a passage in the current document";
    const result = status === 201 ? { comment_id: "first" } : { detail: reason };
    pending.resolve(new Response(JSON.stringify(result), { status }));
    await waitFor(() => expect(screen.getByRole("textbox")).toBeEnabled());
    expect(screen.getByRole("button", { name: "Second" })).toBeVisible();
    expect(screen.getByRole("textbox")).toHaveValue(status === 201 ? "" : "First question");
    if (status === 409) expect(toast.error).toHaveBeenCalledWith(reason);
  });

  it("keeps a reply when another reader deletes the thread", async () => {
    const user = userEvent.setup();
    const path = "/artifact/art-1/comments";
    const message = { message_id: "first", body: "How many?", author: "Sam", created_at: ARTIFACT.updated_at };
    const thread = { thread_id: "first", resolved: false, messages: [message] };
    answers["/artifact/art-1"] = { status: 200, body: ARTIFACT };
    answers[path] = { status: 200, body: { threads: [thread] } };
    renderWithProviders(<ArtifactPage />);
    await user.click(await screen.findByRole("button", { name: /^(Comments|Add a comment)$/ }));
    await user.click(await screen.findByRole("button", { name: "Reply" }));
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "One hundred" } });
    answers[path] = { status: 200, body: { threads: [] } };
    answers[`POST ${path}`] = { status: 404, body: { detail: "Artifact not found" } };
    await user.click(screen.getByRole("button", { name: "Reply" }));
    const reason = "This thread is unavailable. Copy your reply or cancel.";
    expect(await screen.findByText(reason)).toBeVisible();
    expect(screen.getByRole("textbox")).toHaveValue("One hundred");
    expect(toast.error).toHaveBeenCalledWith(reason);
  });

  it("keeps the comment and hides a proxy error page", async () => {
    const user = userEvent.setup();
    answers["/artifact/art-1"] = { status: 200, body: ARTIFACT };
    answers["/artifact/art-1/comments"] = { status: 200, body: { threads: [] } };
    renderWithProviders(<ArtifactPage />);
    await user.click(await screen.findByRole("button", { name: /^(Comments|Add a comment)$/ }));
    fireEvent.change(await screen.findByRole("textbox"), { target: { value: "Check the dates" } });
    vi.mocked(fetch).mockResolvedValueOnce(new Response("<html>Bad gateway</html>", { status: 502 }));
    await user.click(screen.getByRole("button", { name: "Comment" }));
    await waitFor(() => expect(toast.error).toHaveBeenCalledWith("Couldn’t save changes. Try again."));
    expect(screen.getByRole("textbox")).toHaveValue("Check the dates");
  });

  it("shows the selected passage and its replies, then moves the discussion to Resolved", async () => {
    const user = userEvent.setup();
    answers["/artifact/art-1"] = {
      status: 200,
      body: { ...ARTIFACT, source: { format: "markdown", content: "Check the sample size." } },
    };
    const path = "/artifact/art-1/comments";
    const root = {
      message_id: "first",
      body: "How many?",
      author: "Sam",
      created_at: ARTIFACT.updated_at,
      can_delete: true,
    };
    const reply = { ...root, message_id: "second", body: "One hundred.", author: "Maya" };
    const thread = {
      thread_id: "first",
      anchor: { content_hash: "a".repeat(64), start: 0, end: 11, quote: "sample size" },
      resolved: false,
      messages: [root, reply],
    };
    answers[path] = { status: 200, body: { threads: [thread] } };
    renderWithProviders(<ArtifactPage />);
    await user.click(await screen.findByRole("button", { name: "Comments" }));
    expect(await screen.findByRole("button", { name: "sample size" })).toBeVisible();
    expect(screen.getByText("One hundred.")).toBeVisible();
    await user.click(screen.getByRole("button", { name: "Ask agent to apply" }));
    const prompt = await navigator.clipboard.readText();
    expect(prompt).toContain("art-1");
    expect(prompt).toContain("litellm_list_artifact_comments");
    expect(prompt).toContain("litellm_resolve_artifact_comments");
    expect(prompt).not.toContain("How many?");
    answers[path + "/first"] = { status: 200, body: { resolved: true } };
    answers[path] = {
      status: 200,
      body: {
        threads: [
          { ...thread, resolved: true, messages: [{ ...root, body: null, author: null, can_delete: false }, reply] },
        ],
      },
    };
    await user.click(screen.getByRole("button", { name: "Resolve" }));
    expect(await screen.findByRole("button", { name: "Reopen" })).toBeVisible();
    expect(screen.getByText("Comment deleted")).toBeVisible();
    expect(screen.getByText("One hundred.")).toBeVisible();
    expect(screen.getAllByRole("button", { name: "Delete comment" })).toHaveLength(1);
    expect(patched).toEqual([{ path: path + "/first", body: { resolved: true } }]);
    expect(screen.getByRole("button", { name: "Resolved 1" })).toHaveAttribute("aria-pressed", "true");
  });

  it("opens a public artifact for a visitor who is not signed in, through the public route", async () => {
    session.signedIn = false;
    answers["/public/artifact"] = { status: 200, body: { ...ARTIFACT, visibility: "public" } };

    renderWithProviders(<ArtifactPage />);

    expect(await screen.findByTitle("Artifact: Q4 report")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Comments" })).not.toBeInTheDocument();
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
});
