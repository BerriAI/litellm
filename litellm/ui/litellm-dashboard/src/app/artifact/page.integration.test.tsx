import { screen, waitFor } from "@testing-library/react";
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
  useAuth: () => ({ authLoading: session.loading, token: session.signedIn ? "session-token" : null }),
}));
vi.mock("@/app/(dashboard)/hooks/redirectToLogin", () => ({ redirectToLogin: redirectToLoginMock }));
vi.mock("@/utils/cookieUtils", () => ({ clearTokenCookies: clearTokenCookiesMock, getCookie: () => null }));

const PAGE = `<!doctype html><h1 id="q4">Q4</h1><script>document.title = "ran"</script>`;
const ARTIFACT = {
  artifact_id: "art-1",
  title: "Q4 report",
  visibility: "team",
  owner_user_id: "alice",
  owner_email: "alice@example.com",
  team_id: "team-a",
  shared_with: [],
  updated_at: null,
  can_edit: false,
  html: PAGE,
};

let answers: Record<string, { status: number; body: unknown }> = {};
const asked: string[] = [];

const respond = async (request: Request): Promise<Response> => {
  const url = new URL(request.url);
  asked.push(`${url.pathname}${url.search}`);
  const answer = answers[url.pathname] ?? { status: 404, body: { detail: "Artifact not found" } };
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
    answers = {};
    session.signedIn = true;
    session.loading = false;
    link.search = "?id=art-1";
    vi.stubGlobal("fetch", vi.fn(respond));
  });

  it("shows a signed-in viewer the page inside a sandboxed frame, under a notice naming who published it", async () => {
    answers["/artifact/art-1"] = { status: 200, body: ARTIFACT };

    renderWithProviders(<ArtifactPage />);

    const frame = await screen.findByTitle("Artifact: Q4 report");
    expect(frame).toHaveAttribute("sandbox", "allow-scripts");
    expect(frame).toHaveAttribute("srcdoc", artifactFrameDocument(PAGE));
    expect(screen.getByRole("note")).toHaveTextContent("Published through this gateway by user alice@example.com");
    expect(screen.queryByRole("heading", { name: "Q4" })).not.toBeInTheDocument();
    expect(asked).toEqual(["/artifact/art-1"]);
  });

  it("falls back to the owner user ID in the notice when no owner email is returned", async () => {
    answers["/artifact/art-1"] = { status: 200, body: { ...ARTIFACT, owner_email: null } };

    renderWithProviders(<ArtifactPage />);

    expect(await screen.findByRole("note")).toHaveTextContent("Published through this gateway by user alice");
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
    expect(asked).toEqual(["/artifact/art-1"]);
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
});
