import { fireEvent, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import { renderWithProviders, testQueryClient } from "@/../tests/test-utils";
import type { SkillHubSkill } from "@/components/claude_code_plugins/types";
import { getProxyBaseUrl } from "@/components/networking";

import SkillsLeaderboard from "./SkillsLeaderboard";

const skill = (name: string, repository: string | null, downloads: number, extra: Partial<SkillHubSkill> = {}) => ({
  id: `id-${name}`,
  name,
  source: { source: "archive", url: `http://localhost/skill-hub/skills/${name}/archive/v1.zip` },
  import_source: repository ? { url: repository, ref: "HEAD" } : null,
  description: `${name} instructions`,
  keywords: ["review"],
  visibility: "public" as const,
  download_url: `/skill-hub/skills/${name}/archive`,
  content_url: `/skill-hub/skills/${name}/content`,
  created_at: "2026-01-26T10:00:00Z",
  download_count: downloads,
  security_scan_passed: true,
  ...extra,
});

const acme = "https://github.com/acme/skills";
const catalog: SkillHubSkill[] = [
  skill("find-skills", "https://github.com/vercel-labs/skills", 4_900_000),
  skill("grill-me", acme, 1_500_000),
  skill("tdd", acme, 1_400_000),
  skill("triage", acme, 1_300_000),
  skill("handoff", acme, 1_200_000),
  skill("runbook", null, 900, { visibility: "private", domain: "Internal" }),
];

let requests: URL[];
const fetchMock = vi.fn<typeof fetch>();

beforeEach(() => {
  testQueryClient.clear();
  requests = [];
  fetchMock.mockReset().mockImplementation(async (input) => {
    const url = new URL(input instanceof Request ? input.url : String(input), "http://localhost");
    const path = url.pathname;
    if (path === "/skill-hub/skills") {
      requests.push(url);
      const page = { skills: catalog, count: catalog.length, next_offset: null, tags: [] };
      return Response.json(page);
    }
    if (path === "/skill-hub/skills/find-skills") return Response.json(catalog[0]);
    if (path === "/skill-hub/skills/find-skills/content") {
      return new Response("---\nname: find-skills\n---\n# Find Skills\n\nDiscover skills.\n", {
        headers: { "Content-Type": "text/markdown" },
      });
    }
    if (path === "/.well-known/agent-skills/index.json") {
      const gateway = getProxyBaseUrl().replace(/\/+$/, "");
      return Response.json({
        skills: [{ name: "find-skills", type: "archive", url: `${gateway}/skill-hub/skills/find-skills/archive` }],
      });
    }
    return Response.json({ detail: "Unexpected request" }, { status: 404 });
  });
  vi.stubGlobal("fetch", fetchMock);
});

afterEach(() => {
  vi.unstubAllGlobals();
});

const renderLeaderboard = (userRole = "Admin", searchParams = "") =>
  renderWithProviders(<SkillsLeaderboard accessToken="admin-token" userRole={userRole} />, { searchParams });

const leaderboard = () => screen.findByRole("list", { name: "Skills leaderboard" });

it("ranks skills by downloads with their source and a compact count", async () => {
  renderLeaderboard();
  await leaderboard();
  const top = await screen.findByRole("button", { name: /find-skills/ });
  expect(top).toHaveTextContent("1");
  expect(top).toHaveTextContent("vercel-labs/skills");
  expect(top).toHaveTextContent("4.9M");
  expect(screen.getByRole("button", { name: /runbook/ })).toHaveTextContent("Internal");
  expect(screen.getByRole("img", { name: "Private" })).toBeInTheDocument();
  expect(screen.getByRole("tab", { name: "All Time (6)" })).toHaveAttribute("aria-selected", "true");
  expect(requests[0].searchParams.get("sort_by")).toBe("download_count");
  expect(requests[0].searchParams.get("sort_order")).toBe("desc");
  expect(await screen.findByLabelText("Install command for every public skill")).toHaveTextContent(
    `npx skills@1.7.6 add '${getProxyBaseUrl().replace(/\/+$/, "")}'`,
  );
});

it("groups a long run from one source and expands it on click", async () => {
  renderLeaderboard();
  await leaderboard();
  await screen.findByRole("button", { name: /grill-me/ });
  expect(screen.queryByRole("button", { name: /tdd/ })).not.toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "+3 more from acme/skills (5.4M total)" }));
  expect(screen.getByRole("button", { name: /tdd/ })).toHaveTextContent("3");
  expect(screen.getByRole("button", { name: /handoff/ })).toHaveTextContent("5");
  expect(screen.getByRole("button", { name: /runbook/ })).toHaveTextContent("6");
});

it("sorts by creation date on the Recently added tab", async () => {
  renderLeaderboard();
  await leaderboard();
  fireEvent.click(screen.getByRole("tab", { name: "Recently added" }));
  expect(await screen.findByRole("tab", { name: "Recently added" })).toHaveAttribute("aria-selected", "true");
  expect(requests.at(-1)?.searchParams.get("sort_by")).toBe("created_at");
});

it("focuses search when the slash key is pressed outside a field", async () => {
  renderLeaderboard();
  await leaderboard();
  fireEvent.keyDown(document.body, { key: "/" });
  expect(screen.getByRole("searchbox", { name: "Search skills..." })).toHaveFocus();
});

it("opens a skills.sh-style detail page with rendered SKILL.md and the public install command", async () => {
  renderLeaderboard();
  await leaderboard();
  fireEvent.click(await screen.findByRole("button", { name: /find-skills/ }));
  expect(await screen.findByRole("heading", { level: 1, name: "find-skills" })).toBeInTheDocument();
  expect(await screen.findByRole("heading", { name: "Find Skills" })).toBeInTheDocument();
  expect(screen.queryByText(/name: find-skills/)).not.toBeInTheDocument();
  const command = await screen.findByLabelText("Install command");
  expect(command).toHaveTextContent("npx skills@1.7.6 add");
  expect(command).toHaveTextContent("--skill 'find-skills'");
  expect(screen.getByRole("link", { name: "vercel-labs/skills" })).toHaveAttribute(
    "href",
    "https://github.com/vercel-labs/skills",
  );
  expect(screen.getByText("4.9M")).toBeInTheDocument();
  fireEvent.click(
    within(screen.getByRole("navigation", { name: "Breadcrumb" })).getByRole("button", { name: "Skills Hub" }),
  );
  expect(await screen.findByRole("list", { name: "Skills leaderboard" })).toBeInTheDocument();
});

it("deep links to a skill detail page", async () => {
  renderLeaderboard("Admin", "skill=find-skills");
  expect(await screen.findByRole("heading", { level: 1, name: "find-skills" })).toBeInTheDocument();
});

it("links admins to Manage, members to submit, and hides both from read-only users", async () => {
  const { unmount } = renderLeaderboard("Admin");
  expect(await screen.findByRole("link", { name: "Manage" })).toHaveAttribute("href", "/ui/skills/manage");
  unmount();
  const member = renderLeaderboard("Internal User");
  expect(await screen.findByRole("link", { name: "Submit a skill" })).toHaveAttribute("href", "/ui/skills/manage");
  member.unmount();
  renderLeaderboard("Admin Viewer");
  await leaderboard();
  expect(screen.queryByRole("link", { name: /Manage|Submit a skill/ })).not.toBeInTheDocument();
});
