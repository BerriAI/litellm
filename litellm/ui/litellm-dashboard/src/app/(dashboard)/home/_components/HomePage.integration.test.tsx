import { act, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { DailyActivityAggregatedResponse } from "@/components/UsagePage/dailyActivityApi";
import { EMPTY_DAILY_ACTIVITY_METADATA } from "@/components/UsagePage/dailyActivityApi";
import { emitLocalStorageChange, setLocalStorageItem } from "@/utils/localStorageUtils";
import { all_admin_roles } from "@/utils/roles";
import { LiteAdminFrame } from "@/components/liteadmin/LiteAdmin";
import { WrappedProvider } from "@/components/Wrapped/Wrapped";
import HomeLanding from "./HomeLanding";
import HomePage from "./HomePage";
vi.mock("next/navigation", () => ({ useRouter: () => ({ push: vi.fn() }) }));

const auth = vi.hoisted(() => ({
  accessToken: "sk-test",
  userRole: "",
  userId: "u1",
  isViewOnly: false,
  isAuthorized: true,
  isLoading: false,
  premiumUser: true,
  token: "test-token",
}));
vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({ default: () => auth }));

const network = vi.hoisted(() => ({
  aggregated: vi.fn(),
  gateway: vi.fn(),
  userInfo: vi.fn(),
}));
vi.mock("@/components/networking", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/components/networking")>()),
  dailyActivityAggregatedCall: (...args: unknown[]) => network.aggregated(...args),
  gatewayDailyActivityCall: (...args: unknown[]) => network.gateway(...args),
  userGetInfoV2: (...args: unknown[]) => network.userInfo(...args),
  getProxyBaseUrl: () => "http://proxy.test",
}));

const post = (title: string, date: string, tags: string[] = []) => ({
  title,
  description: `${title} description`,
  date,
  url: title === "Post one" ? "https://x/1" : `https://docs.litellm.ai/blog/${title}`,
  tags,
});

const blogPosts = vi.hoisted(() => ({ posts: [] as unknown[] }));
const uiSettings = vi.hoisted(() => ({
  respond: (): Promise<Response> => Promise.resolve(Response.json({ values: {} })),
}));
const BLOG_POSTS_URL = "http://proxy.test/public/litellm_blog_posts";

const requestUrl = (input: RequestInfo | URL): string => {
  if (typeof input === "string") return input;
  return input instanceof URL ? input.href : input.url;
};

const fakeFetch = (input: RequestInfo | URL) => {
  if (requestUrl(input).endsWith("/models")) {
    return Promise.resolve(Response.json({ data: [{ id: "claude-sonnet-5-5" }] }));
  }
  if (requestUrl(input).includes("/model_group/info")) {
    return Promise.resolve(Response.json({ data: [{ model_group: "claude-sonnet-5-5", mode: "chat" }] }));
  }
  if (requestUrl(input).endsWith("/sso/get/ui_settings")) {
    return Promise.resolve(Response.json({ PROXY_BASE_URL: "http://proxy.test" }));
  }
  if (requestUrl(input).endsWith("/get/ui_settings")) {
    return uiSettings.respond();
  }
  if (requestUrl(input).includes("/key/list")) {
    const keyListPayload = {
      keys: [
        {
          token: "key-token-dev",
          key_alias: "alex-dev-local",
          key_name: "key-...7rTg",
          spend: 1.25,
          max_budget: 25,
          team_id: "team-platform",
        },
      ],
      total_count: 1,
      current_page: 1,
      total_pages: 1,
    };
    return Promise.resolve(Response.json(keyListPayload));
  }
  if (/\/(organization|team)\/list/.test(requestUrl(input))) {
    return Promise.resolve(
      Response.json([
        {
          team_id: "team-platform",
          team_alias: "Platform Engineering",
          models: ["gpt-4o", "claude-sonnet-4-5"],
          max_budget: 250,
          spend: 12.5,
          members_with_roles: [{ user_id: "maya-admin", role: "admin" }],
        },
      ]),
    );
  }
  return Promise.resolve(
    new Response(JSON.stringify(blogPosts), { status: 200, headers: { "Content-Type": "application/json" } }),
  );
};

const dayResult = (date: string, model: string, tokens: number) => {
  const metrics = {
    spend: 1,
    prompt_tokens: tokens,
    completion_tokens: 0,
    total_tokens: tokens,
    api_requests: 1,
    successful_requests: 1,
    failed_requests: 0,
    cache_read_input_tokens: 0,
    cache_creation_input_tokens: 0,
  };
  return {
    date,
    metrics,
    breakdown: {
      models: {},
      model_groups: { [model]: { metrics, metadata: {}, api_key_breakdown: {} } },
      providers: {},
      api_keys: {},
      entities: {},
      mcp_servers: {},
    },
  };
};

const activity: DailyActivityAggregatedResponse = {
  results: [
    dayResult("2026-10-08", "gpt-6.1-sol", 900),
    dayResult("2026-10-09", "claude-haiku-5-5", 100),
  ] as unknown as DailyActivityAggregatedResponse["results"],
  metadata: {
    ...EMPTY_DAILY_ACTIVITY_METADATA,
    total_spend: 501.74,
    total_api_requests: 5118,
    total_successful_requests: 5075,
    total_failed_requests: 43,
    total_tokens: 98_600_000,
  },
};

const renderHome = (page: React.ReactNode = <HomePage />) => {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  render(<QueryClientProvider client={client}>{page}</QueryClientProvider>);
  return client;
};

const uiSettingsRequests = () =>
  vi.mocked(fetch).mock.calls.filter(([input]) => requestUrl(input) === "http://proxy.test/get/ui_settings").length;

const expectNoBlogContentOnceSettled = async (client: QueryClient) => {
  expect(await within(screen.getByTestId("home-leaderboard")).findByText("gpt-6.1-sol")).toBeInTheDocument();
  await waitFor(() => expect(client.isFetching()).toBe(0));
  expect(fetch).toHaveBeenCalledWith("http://proxy.test/get/ui_settings", expect.anything());
  expect(screen.queryByTestId("home-whats-new")).not.toBeInTheDocument();
  expect(screen.queryByTestId("home-updates")).not.toBeInTheDocument();
  expect(fetch).not.toHaveBeenCalledWith(BLOG_POSTS_URL);
};

describe("HomePage", () => {
  beforeEach(() => {
    auth.isViewOnly = false;
    auth.userRole = all_admin_roles[0]!;
    network.aggregated.mockReset().mockResolvedValue(activity);
    network.gateway.mockReset().mockResolvedValue({ total_successful_requests: 0, total_failed_requests: 0 });
    network.userInfo.mockReset().mockResolvedValue({ user_info: { max_budget: null } });
    blogPosts.posts = [post("Post one", "2026-10-09"), post("mid", "2026-10-06", ["day 0 support"])];
    uiSettings.respond = () => Promise.resolve(Response.json({ values: { disable_blog_posts: false } }));
    localStorage.clear();
    vi.stubGlobal("fetch", vi.fn(fakeFetch));
  });
  afterEach(() => {
    vi.unstubAllGlobals();
    localStorage.clear();
  });

  it("shows the usage totals from the daily activity API and links Create New Virtual Key to the key creation flow", async () => {
    renderHome();
    expect(screen.getByRole("heading", { level: 1, name: "Home" })).toBeInTheDocument();
    expect(await screen.findByText("$501.74")).toBeInTheDocument();
    expect(screen.getByText("5,118")).toBeInTheDocument();
    expect(screen.getByText("98.6M")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /create new virtual key/i })).toHaveAttribute(
      "href",
      expect.stringMatching(/\/api-keys\?create=true$/),
    );
    expect(network.aggregated).toHaveBeenCalledWith("user", expect.objectContaining({ accessToken: "sk-test" }));
  });

  it("hides Create New Virtual Key from view-only users", () => {
    auth.isViewOnly = true;
    renderHome();
    expect(screen.queryByRole("link", { name: /create new virtual key/i })).not.toBeInTheDocument();
  });

  it("marks Wrapped as new and opens the recap for a proxy admin from Home", async () => {
    vi.stubGlobal("fetch", (input: RequestInfo | URL) => {
      const path = new URL(requestUrl(input), "http://proxy.test").pathname;
      if (path === "/management/v1/users/me") {
        return Promise.resolve(Response.json({ user_id: "u1", user_role: "proxy_admin" }));
      }
      if (path === "/health/readiness/details") {
        return Promise.resolve(Response.json({ db: "connected", litellm_version: "1.103.0" }));
      }
      if (path === "/wrapped/summary") {
        return Promise.resolve(Response.json(null));
      }
      return fakeFetch(input);
    });
    render(
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <WrappedProvider accessToken="<API_KEY>">
          <HomePage />
        </WrappedProvider>
      </QueryClientProvider>,
    );

    const card = within(await screen.findByRole("region", { name: "LiteLLM Wrapped" }));
    expect(card.getByText("New")).toBeVisible();
    const open = card.getByRole("button", { name: "Open Wrapped" });
    expect(open).toBeEnabled();
    await userEvent.click(open);
    const recap = within(await screen.findByRole("dialog", { name: /^Your gateway’s \d{4}, wrapped\.$/ }));
    expect(await recap.findByText("No usage recorded for this year yet.")).toBeVisible();
  });

  it("keeps Home focused on usage without an embedded Aria composer", async () => {
    render(
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <LiteAdminFrame>
          <HomePage />
        </LiteAdminFrame>
      </QueryClientProvider>,
    );
    expect(screen.queryByRole("region", { name: "Ask Aria Agent" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Send message" })).not.toBeInTheDocument();
    expect(await screen.findByText("$501.74")).toBeInTheDocument();
  });

  it("shows an error with a retry instead of zero totals when the usage request fails", async () => {
    network.aggregated.mockRejectedValueOnce(new Error("boom"));
    renderHome();
    expect(await screen.findByText("Failed to load usage")).toBeInTheDocument();
    expect(screen.queryByText("$0.00")).not.toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Retry" }));
    expect(await screen.findByText("$501.74")).toBeInTheDocument();
    expect(network.aggregated).toHaveBeenCalledTimes(2);
  });

  it("renders the three newest day 0 support blog posts as What's new, skipping untagged posts", async () => {
    blogPosts.posts = [
      post("mid", "2026-10-06", ["openai", "day 0 support"]),
      post("townhall", "2026-10-12", ["announcement"]),
      post("new", "2026-10-11", ["day 0 support"]),
      post("old", "2026-09-30", ["day 0 support"]),
      post("oldest", "2026-09-01", ["day 0 support"]),
    ];
    renderHome();
    const section = await screen.findByTestId("home-whats-new");
    expect(await within(section).findByText("new")).toBeInTheDocument();
    expect(
      within(section)
        .getAllByRole("link")
        .map((link) => link.getAttribute("href")),
    ).toEqual([
      "https://docs.litellm.ai/blog/new",
      "https://docs.litellm.ai/blog/mid",
      "https://docs.litellm.ai/blog/old",
    ]);
    expect(within(section).getByText("Oct 11")).toBeInTheDocument();
    expect(within(section).queryByText("townhall")).not.toBeInTheDocument();
  });

  it("renders card_title, card_summary and the provider logo, falling back to the title and first sentence", async () => {
    blogPosts.posts = [
      post("Gemini 4 Argon API Pricing and Day 0 Support on LiteLLM", "2026-10-13", [
        "gemini",
        "card_title:Gemini 4 Argon",
        "card_summary:Gemini 4 Argon costs $2.00 per 1M input tokens.",
        "day 0 support",
      ]),
      post("Day 0 Support: Grok 4.7", "2026-09-21", ["nano banana", "day 0 support"]),
    ];
    renderHome();
    const section = await screen.findByTestId("home-whats-new");
    expect(await within(section).findByText("Gemini 4 Argon")).toBeInTheDocument();
    expect(within(section).getByText("Gemini 4 Argon costs $2.00 per 1M input tokens.")).toBeInTheDocument();
    expect(within(section).getByRole("img", { name: "gemini logo" })).toBeInTheDocument();
    expect(within(section).getByText("Day 0 Support: Grok 4.7")).toBeInTheDocument();
    expect(within(section).getByText("Day 0 Support: Grok 4.7 description")).toBeInTheDocument();
    expect(within(section).getAllByRole("img")).toHaveLength(1);
  });

  it("hides What's new when no blog post is tagged day 0 support", async () => {
    blogPosts.posts = [post("Post one", "2026-10-09", ["announcement"])];
    renderHome();
    expect(await screen.findByRole("link", { name: /post one/i })).toBeInTheDocument();
    expect(screen.queryByTestId("home-whats-new")).not.toBeInTheDocument();
  });

  it("ranks model groups by token share on the leaderboard", async () => {
    renderHome();
    const board = screen.getByTestId("home-leaderboard");
    expect(await within(board).findByText("gpt-6.1-sol")).toBeInTheDocument();
    const rows = within(board).getAllByRole("listitem");
    expect(within(rows[0]!).getByText("gpt-6.1-sol")).toBeInTheDocument();
    expect(within(rows[0]!).getByText("90.0%")).toBeInTheDocument();
    expect(within(rows[1]!).getByText("claude-haiku-5-5")).toBeInTheDocument();
  });

  it("renders the blog posts fetched from /public/litellm_blog_posts in the Updates feed", async () => {
    renderHome();
    const updates = await screen.findByTestId("home-updates");
    expect(await within(updates).findByRole("link", { name: /post one/i })).toHaveAttribute("href", "https://x/1");
    expect(fetch).toHaveBeenCalledWith(BLOG_POSTS_URL);
  });

  it("shows no blog content and requests no blog posts when the deployment hides blog posts", async () => {
    uiSettings.respond = () => Promise.resolve(Response.json({ values: { disable_blog_posts: true } }));
    await expectNoBlogContentOnceSettled(renderHome());
  });

  it("shows no blog content and requests no blog posts for a user who hid blog posts in their browser", async () => {
    localStorage.setItem("disableBlogPosts", "true");
    await expectNoBlogContentOnceSettled(renderHome());
  });

  it("keeps blog content and its request back until the deployment setting has loaded", async () => {
    const settings = Promise.withResolvers<Response>();
    uiSettings.respond = () => settings.promise;
    renderHome();
    const board = screen.getByTestId("home-leaderboard");
    expect(await within(board).findByText("gpt-6.1-sol")).toBeInTheDocument();
    expect(screen.queryByTestId("home-whats-new")).not.toBeInTheDocument();
    expect(screen.queryByTestId("home-updates")).not.toBeInTheDocument();
    expect(fetch).not.toHaveBeenCalledWith(BLOG_POSTS_URL);
    settings.resolve(Response.json({ values: { disable_blog_posts: false } }));
    expect(
      await within(await screen.findByTestId("home-updates")).findByRole("link", { name: /post one/i }),
    ).toBeVisible();
    expect(await within(await screen.findByTestId("home-whats-new")).findByText("mid")).toBeVisible();
  });

  it("shows no blog content and requests no blog posts when the deployment setting cannot be loaded", async () => {
    uiSettings.respond = () => Promise.resolve(Response.json({ detail: "Database not connected" }, { status: 500 }));
    await expectNoBlogContentOnceSettled(renderHome());
  });

  it("renders Home and stops asking for UI settings when the settings call keeps failing", async () => {
    uiSettings.respond = () => Promise.resolve(Response.json({ detail: "Database not connected" }, { status: 500 }));
    const client = renderHome(<HomeLanding />);
    expect(await within(await screen.findByTestId("home-leaderboard")).findByText("gpt-6.1-sol")).toBeInTheDocument();
    await waitFor(() => expect(client.isFetching()).toBe(0));
    await act(() => new Promise((resolve) => setTimeout(resolve, 200)));
    expect(screen.getByTestId("home-leaderboard")).toBeInTheDocument();
    expect(uiSettingsRequests()).toBe(1);
  });

  it("removes What's new and the Updates feed once the user hides blog posts in their browser", async () => {
    renderHome();
    expect(await within(await screen.findByTestId("home-whats-new")).findByText("mid")).toBeVisible();
    expect(await within(screen.getByTestId("home-updates")).findByRole("link", { name: /post one/i })).toBeVisible();
    act(() => {
      setLocalStorageItem("disableBlogPosts", "true");
      emitLocalStorageChange("disableBlogPosts");
    });
    expect(screen.queryByTestId("home-whats-new")).not.toBeInTheDocument();
    expect(screen.queryByTestId("home-updates")).not.toBeInTheDocument();
  });

  it("shows accessible models, virtual keys, teams, and quick-start actions for a Developer", async () => {
    auth.userRole = "Internal User";
    auth.userId = "alex-dev";
    auth.isViewOnly = false;
    renderHome();

    const workspace = await screen.findByTestId("home-non-admin-workspace");
    expect(await within(workspace).findByText("gpt-4o")).toBeInTheDocument();
    expect(within(workspace).getByText("claude-sonnet-4-5")).toBeInTheDocument();
    expect(await within(workspace).findByText("alex-dev-local")).toBeInTheDocument();
    expect(within(workspace).getByText("$1.25 / $25.00")).toBeInTheDocument();
    expect(within(workspace).getByRole("button", { name: /Try in Playground/i })).toHaveAttribute(
      "href",
      "/ui/llm-playground",
    );
    expect(within(workspace).getByRole("button", { name: /Create Virtual Key/i })).toHaveAttribute(
      "href",
      "/ui/api-keys?create=true",
    );
  });

  it("shows Team Admin badge on administered teams for a Team Admin", async () => {
    auth.userRole = "Internal User";
    auth.userId = "maya-admin";
    auth.isViewOnly = false;
    renderHome();

    const teamsCard = await screen.findByTestId("home-workspace-teams");
    expect(within(teamsCard).getByText("Platform Engineering")).toBeInTheDocument();
    expect(within(teamsCard).getByText("Team Admin")).toBeInTheDocument();
    expect(within(teamsCard).getByText("2 models")).toBeInTheDocument();
  });

  it("hides write actions in the non-admin workspace for an Internal Viewer", async () => {
    auth.userRole = "Internal Viewer";
    auth.userId = "sam-viewer";
    auth.isViewOnly = true;
    renderHome();

    const workspace = await screen.findByTestId("home-non-admin-workspace");
    expect(await within(workspace).findByText("gpt-4o")).toBeInTheDocument();
    expect(await within(workspace).findByText("alex-dev-local")).toBeInTheDocument();
    expect(within(workspace).queryByRole("button", { name: /Try in Playground/i })).not.toBeInTheDocument();
    expect(within(workspace).queryByRole("button", { name: /Create Virtual Key/i })).not.toBeInTheDocument();
  });

  it("does not render the non-admin workspace for Platform Admins", async () => {
    auth.userRole = "Admin";
    auth.userId = "admin-1";
    auth.isViewOnly = false;
    renderHome();

    const board = screen.getByTestId("home-leaderboard");
    expect(await within(board).findByText("gpt-6.1-sol")).toBeInTheDocument();
    expect(screen.queryByTestId("home-non-admin-workspace")).not.toBeInTheDocument();
  });
});
