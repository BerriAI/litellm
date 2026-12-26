import { act, fireEvent, render, within } from "@testing-library/react";
import { Tabs } from "@base-ui/react/tabs";
import userEvent from "@testing-library/user-event";
import { renderToString } from "react-dom/server";
import { beforeEach, describe, expect, it, vi } from "vitest";

import type { Plugin } from "@/components/claude_code_plugins/types";
import type { apiClient } from "@/components/networking";
import ThemeToggle from "@/components/ThemeToggle/ThemeToggle";
import { ThemeProvider } from "@/contexts/ThemeContext";

import { chooseSelectOption, renderWithProviders, screen, testQueryClient, waitFor } from "../../../tests/test-utils";
import PublicAiHub from "./PublicAiHub";
import { CatalogNavbar } from "./CatalogNavbar";
import { CatalogFilters } from "./CatalogFilters";

const { apiGetMock, realGet, navigation, uiSettings, replaceMock, hubInfo, theme } = vi.hoisted(() => ({
  theme: { resolvedTheme: undefined as string | undefined, setTheme: vi.fn() },
  apiGetMock: vi.fn(),
  realGet: {
    current: (..._args: Parameters<typeof apiClient.get>): Promise<unknown> => Promise.reject(new Error("unset")),
  },
  navigation: { params: new URLSearchParams() },
  uiSettings: vi.fn(),
  replaceMock: vi.fn(),
  hubInfo: {
    docs_title: "",
    custom_docs_description: null,
    litellm_version: "1.90.0",
    useful_links: { "Getting started": { url: "https://docs.example.com", index: 0 } },
  },
}));

vi.mock("next-themes", () => ({ useTheme: () => theme }));

vi.mock("next/navigation", () => ({
  useSearchParams: () => navigation.params,
  usePathname: () => "/model_hub_table",
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), refresh: vi.fn() }),
}));

vi.mock("next/font/google", () => ({
  DM_Sans: () => ({ variable: "catalog-sans-font" }),
  IBM_Plex_Mono: () => ({ variable: "catalog-mono-font" }),
  Barlow_Condensed: () => ({ variable: "catalog-display-font" }),
}));

vi.mock("@/lib/telemetry/uiEvents", () => ({ recordUiEvent: vi.fn() }));

vi.mock("@/app/(dashboard)/hooks/uiSettings/useUISettings", () => ({ useUISettings: uiSettings }));

vi.mock("@/components/networking", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/components/networking")>();
  realGet.current = actual.apiClient.get;
  return {
    ...actual,
    apiClient: { ...actual.apiClient, get: apiGetMock },
    getUiConfig: vi.fn().mockResolvedValue({}),
    getProxyBaseUrl: vi.fn(() => "https://gateway.example.com"),
    getPublicModelHubInfo: vi.fn().mockResolvedValue(hubInfo),
  };
});

const MODEL_HUB_PATH = "/public/v1/model_hub";
const SKILL_HUB_PATH = "/public/skill_hub";
const AGENT_HUB_PATH = "/public/agent_hub";
const MCP_HUB_PATH = "/public/mcp_hub";
const enabled = { isEnabled: true, data: { values: { show_agents_and_mcp_on_public_ai_hub: true } } };
const requiresAuth = {
  isEnabled: true,
  data: { values: { ...enabled.data.values, require_auth_for_public_ai_hub: true } },
};

const MODELS = [
  {
    model_group: "claude-sonnet-4-5",
    providers: ["anthropic"],
    mode: "chat",
    input_cost_per_token: 0.000003,
    max_input_tokens: 200000,
    description: "Best for agentic coding",
  },
  {
    model_group: "gpt-5",
    providers: ["openai"],
    mode: "chat",
    input_cost_per_token: 0,
    output_cost_per_token: 0,
    max_input_tokens: 0,
    description: "General purpose",
    deployment_pricing: [
      {
        provider: "azure",
        costs: { output_cost_per_token: 1e-5, output_cost_per_token_priority: 2e-5 },
        tiered_pricing: [],
      },
    ],
  },
];

const SKILLS: Plugin[] = [
  {
    download_count: 5,
    id: "skill-research",
    name: "research-assistant",
    description: "Answers research questions",
    version: "1.4.0",
    source: { source: "github", repo: "example/research-tools" },
    namespace: "knowledge",
    domain: "Research",
    category: "Analysis",
    keywords: ["evidence"],
    author: { name: "Research maintainers" },
    created_by: "writer@example.test",
    approved_by: "reviewer@example.test",
    security_scan_passed: true,
    enabled: true,
    created_at: null,
    updated_at: null,
  },
  {
    download_count: 9,
    id: "skill-review",
    name: "review-changes",
    description: "Checks pull requests",
    version: "2.0.0",
    source: { source: "github", repo: "example/review-tools" },
    namespace: "development",
    domain: "Engineering",
    category: "Code review",
    keywords: ["quality"],
    enabled: true,
    created_at: null,
    updated_at: null,
  },
  {
    download_count: 2,
    id: "skill-release",
    name: "release-notes",
    description: "Summarizes shipped changes",
    version: "1.0.0",
    source: { source: "github", repo: "example/release-tools" },
    namespace: "delivery",
    domain: "Engineering",
    category: "Documentation",
    keywords: ["changelog"],
    enabled: true,
    created_at: null,
    updated_at: null,
  },
];

const AGENTS = [
  {
    name: "converter",
    url: "/a2a/agent-1",
    provider: { organization: "Finance Platform" },
    skills: [{ id: "convert", name: "Convert currency", tags: ["finance"] }],
  },
  {
    name: "triage",
    url: "/a2a/agent-2",
    description: "Handles incidents",
    skills: [{ id: "triage", name: "Triage", tags: ["operations"] }],
  },
];
const MCP_SERVERS = [
  { server_id: "s1", name: "github", transport: "http", auth_type: "oauth2", mcp_info: { description: "Find code" } },
  { server_id: "s2", name: "docs", transport: "sse", auth_type: "none" },
];

const FACETS: Record<string, string[]> = {
  [`${MODEL_HUB_PATH}/providers`]: ["anthropic", "openai"],
  [`${MODEL_HUB_PATH}/modes`]: ["chat"],
  [`${MODEL_HUB_PATH}/features`]: ["vision", "function_calling"],
};

const page = (data: unknown[]) => ({
  data,
  meta: { total_count: data.length, page: 1, page_size: 50, total_pages: 1 },
  links: { self: MODEL_HUB_PATH, first: MODEL_HUB_PATH, prev: null, next: null, last: MODEL_HUB_PATH },
});

const OFF_PAGE_MODEL = { model_group: "o1-pro", providers: ["openai"], mode: "chat", description: "Deep reasoning" };

type Query = NonNullable<Parameters<typeof apiClient.get>[1]>;

const respond = (path: string, options?: Query): Promise<unknown> => {
  if (path === SKILL_HUB_PATH) return Promise.resolve({ plugins: SKILLS });
  if (path === AGENT_HUB_PATH) return Promise.resolve(AGENTS);
  if (path === MCP_HUB_PATH) return Promise.resolve(MCP_SERVERS);
  if (path in FACETS) return Promise.resolve(page(FACETS[path]));
  if (path !== MODEL_HUB_PATH) return Promise.reject(new Error(`Unexpected API read: ${path}`));
  const q = String(options?.query?.q ?? "");
  if (q === "o1-pro") return Promise.resolve(page([OFF_PAGE_MODEL]));
  return Promise.resolve(page(MODELS.filter((model) => model.model_group.includes(q))));
};

const respondWithModels = () => apiGetMock.mockImplementation(respond);

const failModelsWith = (next: (options?: Query) => Promise<unknown>) =>
  apiGetMock.mockImplementation((path: string, options?: Query) =>
    path === MODEL_HUB_PATH ? next(options) : respond(path, options),
  );

const tokenExpiringIn = (seconds: number) => {
  const encode = (value: object) => btoa(JSON.stringify(value)).replace(/=+$/, "");
  return `${encode({ alg: "HS256" })}.${encode({ exp: Math.floor(Date.now() / 1000) + seconds })}.signature`;
};

beforeEach(() => {
  vi.clearAllMocks();
  theme.resolvedTheme = undefined;
  testQueryClient.clear();
  uiSettings.mockReturnValue({ isEnabled: true, data: { values: {} } });
  navigation.params = new URLSearchParams();
  document.cookie = "token=; expires=Thu, 01 Jan 1970 00:00:00 GMT; path=/";
  respondWithModels();
  vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response("{}", { status: 404 }));
  Object.defineProperty(window, "location", {
    writable: true,
    value: { ...window.location, replace: replaceMock },
  });
});

describe("PublicAiHub", () => {
  it("server-renders the narrow filter action as collapsed before the viewport is known", () => {
    const container = document.createElement("div");
    container.innerHTML = renderToString(
      <CatalogFilters count={0} onClear={vi.fn()}>
        <fieldset>Capabilities</fieldset>
      </CatalogFilters>,
    );

    expect(within(container).getByRole("button", { name: "Filters" })).toHaveAttribute("aria-expanded", "false");
  });

  it.each([
    { savedTheme: "dark", label: "Switch to light mode" },
    { savedTheme: "light", label: "Switch to dark mode" },
  ])("hydrates the theme action consistently with saved $savedTheme mode", ({ savedTheme, label }) => {
    const navbar = (
      <ThemeProvider>
        <ThemeToggle />
        <Tabs.Root defaultValue="models">
          <CatalogNavbar title="Model Hub" search="" onSearchChange={vi.fn()} />
        </Tabs.Root>
      </ThemeProvider>
    );
    const container = document.createElement("div");
    container.innerHTML = renderToString(navbar);
    document.body.appendChild(container);
    theme.resolvedTheme = savedTheme;
    const consoleError = vi.spyOn(console, "error");

    render(navbar, { container, hydrate: true });

    const toggles = within(container).getAllByRole("button", { name: label });
    expect(toggles).toHaveLength(2);
    expect(consoleError).not.toHaveBeenCalled();
    for (const toggle of toggles) {
      expect(toggle).toHaveAttribute("title", label);
      fireEvent.click(toggle);
      expect(theme.setTheme).toHaveBeenCalledWith(savedTheme === "dark" ? "light" : "dark");
    }
    consoleError.mockRestore();
  });

  it.each([
    {
      name: "a configured logo URL",
      settings: { values: { logo_url: "https://assets.example.test/logo.svg" } },
      expected: "https://assets.example.test/logo.svg",
    },
    {
      name: "a logo served by the gateway",
      settings: { values: { logo_url: null }, logo_url_via_proxy: true },
      expected: "https://gateway.example.com/get_image",
    },
  ])("retains custom branding with $name", async ({ settings, expected }) => {
    vi.mocked(fetch).mockResolvedValue(new Response(JSON.stringify(settings)));
    renderWithProviders(<PublicAiHub accessToken={null} />);

    await waitFor(() => expect(screen.getByAltText("LiteLLM Brand")).toHaveAttribute("src", expected));
  });

  it.each([
    { name: "Clinical NER", path: "/clinical-ner", methods: null, method: "POST", body: true },
    { name: "LPR Catalog", path: "/lpr-catalog", methods: ["GET"], method: "GET", body: false },
  ])("shows a route-specific curl example without the chat SDK for $name", async (endpoint) => {
    failModelsWith(() =>
      Promise.resolve(
        page([
          {
            model_group: endpoint.name,
            mode: "passthrough",
            providers: [],
            pass_through_path: endpoint.path,
            pass_through_methods: endpoint.methods,
          },
        ]),
      ),
    );
    renderWithProviders(<PublicAiHub accessToken={null} />);

    fireEvent.click(await screen.findByRole("link", { name: new RegExp(endpoint.name) }));

    const dialog = await screen.findByRole("dialog", { name: "Details" });
    expect(dialog).toHaveTextContent(`curl -X "${endpoint.method}" "https://gateway.example.com${endpoint.path}"`);
    expect(dialog).toHaveTextContent("Passthrough");
    expect(dialog.textContent?.includes(`-d '{"input": "Hello, how are you?"}'`)).toBe(endpoint.body);
    expect(dialog).not.toHaveTextContent("import openai");
    expect(dialog).not.toHaveTextContent("chat.completions");
    expect(dialog).not.toHaveTextContent("/v1/chat/completions");
  });

  it("shows only Models and Skills without selecting an item or reading retired hubs", async () => {
    const user = userEvent.setup();
    renderWithProviders(<PublicAiHub accessToken={null} />);

    expect(await screen.findByRole("link", { name: /claude-sonnet-4-5/ })).toBeInTheDocument();
    expect(screen.getByText("2 models")).toBeInTheDocument();
    expect(screen.getAllByRole("tab")).toHaveLength(2);
    expect(screen.getByRole("tab", { name: "Model Hub" })).toHaveAttribute("aria-selected", "true");
    expect(screen.getByRole("tab", { name: "Skills Hub" })).toHaveAttribute("aria-selected", "false");
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Quick start with LiteLLM" }));
    expect(screen.getByRole("textbox", { name: "Base URL" })).toHaveValue("https://gateway.example.com");

    await user.click(screen.getByRole("tab", { name: "Skills Hub" }));

    expect(await screen.findByRole("link", { name: /research-assistant/ })).toBeInTheDocument();
    expect(screen.getByText("3 skills")).toBeInTheDocument();
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(apiGetMock.mock.calls.map(([path]) => path)).not.toEqual(
      expect.arrayContaining([expect.stringMatching(/^\/public\/(?:agent|mcp)_hub$/)]),
    );
  });

  it("opens a model from the list and records it in the URL", async () => {
    const onUrlUpdate = vi.fn();
    const user = userEvent.setup();
    renderWithProviders(<PublicAiHub accessToken={null} />, { onUrlUpdate });

    await user.click(await screen.findByRole("link", { name: /gpt-5/ }));

    const dialog = await screen.findByRole("dialog", { name: "Details" });
    expect(within(dialog).getByRole("heading", { level: 2, name: "gpt-5" })).toBeInTheDocument();
    expect(within(dialog).getByText("General purpose")).toBeInTheDocument();
    await waitFor(() =>
      expect(onUrlUpdate).toHaveBeenCalledWith(expect.objectContaining({ queryString: "?open=gpt-5" })),
    );
  });

  it("explains an empty model search and clears the server query", async () => {
    const user = userEvent.setup();
    renderWithProviders(<PublicAiHub accessToken={null} />);

    fireEvent.change(await screen.findByRole("textbox", { name: "Search models" }), { target: { value: "billing" } });

    expect(await screen.findByText('No models match "billing"')).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Clear filters" }));
    expect(await screen.findByRole("link", { name: /gpt-5/ })).toBeInTheDocument();
    expect(screen.getByRole("textbox", { name: "Search models" })).toHaveValue("");
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });

  it("searches models from the header while viewing skills and keeps both search fields in sync", async () => {
    const user = userEvent.setup();
    renderWithProviders(<PublicAiHub accessToken={null} />);

    await user.click(await screen.findByRole("tab", { name: "Skills Hub" }));
    expect(await screen.findByRole("link", { name: /research-assistant/ })).toBeInTheDocument();

    const search = screen.getByRole("searchbox", { name: "Search models" });
    fireEvent.keyDown(window, { key: "k", metaKey: true });
    expect(search).toHaveFocus();
    fireEvent.change(search, { target: { value: "claude" } });

    expect(await screen.findByText("1 model")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /claude-sonnet/ })).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: /gpt-5/ })).not.toBeInTheDocument();
    expect(screen.getByRole("tab", { name: "Model Hub" })).toHaveAttribute("aria-selected", "true");
    expect(screen.getByRole("textbox", { name: "Search models" })).toHaveValue("claude");

    await user.click(screen.getByRole("button", { name: "Clear search" }));
    expect(await screen.findByRole("link", { name: /gpt-5/ })).toBeInTheDocument();
    expect(search).toHaveValue("");
  });

  it("keeps documentation, blog, and community destinations available in the overflow menu", async () => {
    const user = userEvent.setup();
    renderWithProviders(<PublicAiHub accessToken={null} />);

    await user.click(screen.getByRole("button", { name: "More navigation" }));

    expect(await screen.findByRole("menuitem", { name: "Docs" })).toHaveAttribute(
      "href",
      "https://docs.litellm.ai/docs/",
    );
    expect(screen.getByRole("menuitem", { name: "Blog" })).toHaveAttribute("href", "https://docs.litellm.ai/blog");
    expect(screen.getByRole("menuitem", { name: "LiteLLM on GitHub" })).toHaveAttribute(
      "href",
      "https://github.com/BerriAI/litellm",
    );
    expect(screen.getByRole("menuitem", { name: "Join Slack" })).toHaveAttribute(
      "href",
      "https://www.litellm.ai/support",
    );
  });

  it("drops the blog destination from the overflow menu when the deployment hides blog posts", async () => {
    uiSettings.mockReturnValue({ isEnabled: true, data: { values: { disable_blog_posts: true } } });
    const user = userEvent.setup();
    renderWithProviders(<PublicAiHub accessToken={null} />);

    await user.click(screen.getByRole("button", { name: "More navigation" }));

    expect(await screen.findByRole("menuitem", { name: "Docs" })).toBeVisible();
    expect(screen.queryByRole("menuitem", { name: "Blog" })).not.toBeInTheDocument();
  });

  it("lists the admin's links and the gateway version", async () => {
    const user = userEvent.setup();
    renderWithProviders(<PublicAiHub accessToken={null} />);

    await user.click(screen.getByRole("button", { name: "Quick start with LiteLLM" }));
    await user.click(await screen.findByRole("button", { name: "Links" }));

    expect(await screen.findByRole("menuitem", { name: "Getting started" })).toHaveAttribute(
      "href",
      "https://docs.example.com",
    );
    expect(screen.getByText("LiteLLM v1.90.0")).toBeInTheDocument();
  });

  it("keeps skills reachable when only the models call fails", async () => {
    const user = userEvent.setup();
    failModelsWith(() => Promise.reject(new Error("No models configured")));
    renderWithProviders(<PublicAiHub accessToken={null} />);

    expect(await screen.findByText("Couldn't load models")).toBeInTheDocument();
    expect(screen.getByRole("textbox", { name: "Search models" })).toBeInTheDocument();
    await user.click(screen.getByRole("tab", { name: "Skills Hub" }));
    expect(await screen.findByRole("link", { name: /research-assistant/ })).toBeInTheDocument();
  });

  it("says the hub is unavailable when every hub call fails", async () => {
    apiGetMock.mockRejectedValue(new Error("Not found"));
    renderWithProviders(<PublicAiHub accessToken={null} />);

    expect(await screen.findByText("This AI Hub isn't available")).toBeInTheDocument();
    expect(screen.queryByRole("textbox", { name: "Search models" })).not.toBeInTheDocument();
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });

  it("shows an HTTP failure for Skills and retries without losing access to Models", async () => {
    const user = userEvent.setup();
    vi.mocked(fetch).mockResolvedValue(new Response(JSON.stringify({ detail: "Database error" }), { status: 500 }));
    apiGetMock.mockImplementation((path: string, options?: Query) =>
      path === SKILL_HUB_PATH ? realGet.current(path, options) : respond(path, options),
    );
    renderWithProviders(<PublicAiHub accessToken={null} />);

    expect(await screen.findByRole("link", { name: /gpt-5/ })).toBeInTheDocument();
    await user.click(screen.getByRole("tab", { name: "Skills Hub" }));

    expect(await screen.findByText("Couldn't load skills")).toBeInTheDocument();
    expect(screen.queryByText("No skills published yet")).not.toBeInTheDocument();
    vi.mocked(fetch).mockResolvedValue(new Response(JSON.stringify({ plugins: SKILLS }), { status: 200 }));
    await user.click(screen.getByRole("button", { name: "Retry" }));

    expect(await screen.findByRole("link", { name: /research-assistant/ })).toBeInTheDocument();
    expect(screen.queryByText("Couldn't load skills")).not.toBeInTheDocument();
  });

  it("shows loading rather than an empty hub while Retry reloads models", async () => {
    const user = userEvent.setup();
    let finishRetry: (value: unknown) => void = () => {};
    failModelsWith(() => Promise.reject(new Error("Gateway timeout")));
    renderWithProviders(<PublicAiHub accessToken={null} />);
    await screen.findByText("Couldn't load models");
    failModelsWith(() => new Promise((resolve) => (finishRetry = resolve)));

    await user.click(screen.getByRole("button", { name: "Retry" }));

    expect(screen.getByText("Loading models…")).toBeInTheDocument();
    expect(screen.queryByText("No models published yet")).not.toBeInTheDocument();
    expect(screen.queryByText("Couldn't load models")).not.toBeInTheDocument();
    finishRetry(page(MODELS));
    expect(await screen.findByRole("link", { name: /claude-sonnet-4-5/ })).toBeInTheDocument();
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });

  it("keeps model details and the selected snippet when an earlier search finishes", async () => {
    const user = userEvent.setup();
    let finishSearch: (value: unknown) => void = () => {};
    failModelsWith((options) =>
      options?.query?.q === "claude"
        ? new Promise((resolve) => (finishSearch = resolve))
        : respond(MODEL_HUB_PATH, options),
    );
    renderWithProviders(<PublicAiHub accessToken={null} />);
    await screen.findByRole("link", { name: /gpt-5/ });
    fireEvent.change(screen.getByRole("textbox", { name: "Search models" }), { target: { value: "claude" } });
    fireEvent.click(screen.getByRole("link", { name: /gpt-5/ }));
    await screen.findByRole("heading", { level: 2, name: "gpt-5" });
    await user.click(screen.getByRole("tab", { name: "cURL" }));

    await waitFor(() =>
      expect(apiGetMock).toHaveBeenCalledWith(
        MODEL_HUB_PATH,
        expect.objectContaining({ query: expect.objectContaining({ q: "claude" }) }),
      ),
    );
    finishSearch(page([MODELS[0]]));

    expect(await screen.findByText("1 model")).toBeInTheDocument();
    expect(screen.getAllByText("gpt-5")).toHaveLength(1);
    expect(screen.getByRole("heading", { level: 2, name: "gpt-5" })).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: "cURL" })).toHaveAttribute("aria-selected", "true");
    expect(within(screen.getByRole("dialog")).getByRole("tabpanel", { name: "cURL" })).toHaveTextContent(
      '"model": "gpt-5"',
    );
    expect(apiGetMock).not.toHaveBeenCalledWith(
      MODEL_HUB_PATH,
      expect.objectContaining({ query: expect.objectContaining({ q: "gpt-5" }) }),
    );
  });

  it("looks up shared model details even when the catalog list is empty", async () => {
    failModelsWith((options) => Promise.resolve(page(options?.query?.q === "gpt-5" ? [MODELS[1]] : [])));
    renderWithProviders(<PublicAiHub accessToken={null} />, { searchParams: { open: "gpt-5" } });

    expect(await screen.findByRole("heading", { level: 2, name: "gpt-5" })).toBeInTheDocument();
    expect(screen.queryByText("“gpt-5” isn't listed here")).not.toBeInTheDocument();
  });

  it("distinguishes zero and missing prices in the model table", async () => {
    renderWithProviders(<PublicAiHub accessToken={null} />);

    const freeRow = await screen.findByRole("row", { name: /gpt-5/ });
    const pricedRow = screen.getByRole("row", { name: /claude-sonnet-4-5/ });

    expect(within(freeRow).getAllByRole("cell", { name: "Free" })).toHaveLength(2);
    expect(within(freeRow).getByRole("cell", { name: "0" })).toBeInTheDocument();
    expect(within(pricedRow).getByRole("cell", { name: "$3.00/M" })).toBeInTheDocument();
    expect(within(pricedRow).getByRole("cell", { name: "-" })).toBeInTheDocument();
    expect(within(pricedRow).queryByRole("cell", { name: "Free" })).not.toBeInTheDocument();
  });

  it("shows the open model's prices for each of its deployments", async () => {
    const user = userEvent.setup();
    renderWithProviders(<PublicAiHub accessToken={null} />);

    await user.click(await screen.findByRole("link", { name: /gpt-5/ }));

    expect(await screen.findByRole("heading", { name: "Pricing by deployment" })).toBeInTheDocument();
    const azure = screen.getByRole("region", { name: "Azure pricing" });
    expect(within(azure).getByRole("row", { name: /Output \/ 1M tokens/ })).toHaveTextContent("$10.00$20.00");
  });

  it("leaves the pricing breakdown out for a model without deployment prices", async () => {
    renderWithProviders(<PublicAiHub accessToken={null} />, { searchParams: { open: "claude-sonnet-4-5" } });

    expect(await screen.findByRole("heading", { level: 2, name: "claude-sonnet-4-5" })).toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: "Pricing by deployment" })).not.toBeInTheDocument();
  });

  it("treats an empty open param as nothing opened", async () => {
    renderWithProviders(<PublicAiHub accessToken={null} />, { searchParams: { open: "" } });

    expect(await screen.findByRole("link", { name: /claude-sonnet-4-5/ })).toBeInTheDocument();
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });

  it.each(["models", "skills"])("reports a missing shared item in the %s dialog", async (tab) => {
    renderWithProviders(<PublicAiHub accessToken={null} />, { searchParams: { tab, open: "retired-item" } });

    const dialog = await screen.findByRole("dialog", { name: "Details" });

    expect(await within(dialog).findByText("“retired-item” isn't listed here")).toBeInTheDocument();
    expect(within(dialog).queryByRole("heading", { level: 2, name: "claude-sonnet-4-5" })).not.toBeInTheDocument();
  });

  it.each([
    { tab: "models", name: "gpt-5" },
    { tab: "skills", name: "research-assistant" },
  ])("preserves query params and native modified clicks on $tab links", async ({ tab, name }) => {
    const onUrlUpdate = vi.fn();
    const searchParams = { tab, key: "abc", ref: "shared catalog" };
    navigation.params = new URLSearchParams(searchParams);
    renderWithProviders(<PublicAiHub accessToken={null} />, { searchParams, onUrlUpdate });

    const link = await screen.findByRole("link", { name: new RegExp(name) });

    expect(link).toHaveAttribute("href", `?tab=${tab}&key=abc&ref=shared+catalog&open=${name}`);
    for (const modifier of ["ctrlKey", "metaKey", "shiftKey", "altKey"]) {
      expect(fireEvent.click(link, { [modifier]: true })).toBe(true);
    }
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(onUrlUpdate).not.toHaveBeenCalled();
  });

  it("clears the detail URL on close and opens Skills without the old model selection", async () => {
    const onUrlUpdate = vi.fn();
    const user = userEvent.setup();
    renderWithProviders(<PublicAiHub accessToken={null} />, { searchParams: { open: "gpt-5" }, onUrlUpdate });

    expect(await screen.findByRole("heading", { level: 2, name: "gpt-5" })).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Close" }));
    await waitFor(() => expect(onUrlUpdate).toHaveBeenLastCalledWith(expect.objectContaining({ queryString: "" })));
    await user.click(screen.getByRole("tab", { name: "Skills Hub" }));

    expect(await screen.findByRole("link", { name: /research-assistant/ })).toBeInTheDocument();
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    await waitFor(() =>
      expect(onUrlUpdate).toHaveBeenLastCalledWith(expect.objectContaining({ queryString: "?tab=skills" })),
    );
  });

  it("opens a shared link to a model that is not on the first page", async () => {
    renderWithProviders(<PublicAiHub accessToken={null} />, { searchParams: { open: "o1-pro" } });

    expect(await screen.findByRole("heading", { level: 2, name: "o1-pro" })).toBeInTheDocument();
    expect(screen.getByText("Deep reasoning")).toBeInTheDocument();
    expect(apiGetMock).toHaveBeenCalledWith(
      MODEL_HUB_PATH,
      expect.objectContaining({ query: { q: "o1-pro", page_size: 50 } }),
    );
  });

  it.each([
    { tab: "agents", settings: { isEnabled: true, data: { values: { show_agents_and_mcp_on_public_ai_hub: false } } } },
    { tab: "mcp", settings: { isEnabled: true, data: { values: {} } } },
    { tab: "agents", settings: { ...enabled, isEnabled: false } },
  ])("clears the name and ID from a disabled $tab tab", async ({ tab, settings }) => {
    uiSettings.mockReturnValue(settings);
    const onUrlUpdate = vi.fn();
    renderWithProviders(<PublicAiHub accessToken={null} />, {
      searchParams: { tab, open: "gpt-5", openId: "retired", ref: "shared" },
      onUrlUpdate,
      resetUrlUpdateQueueOnMount: false,
    });

    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(await screen.findByRole("link", { name: /gpt-5/ })).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: "Model Hub" })).toHaveAttribute("aria-selected", "true");
    await waitFor(() =>
      expect(onUrlUpdate).toHaveBeenLastCalledWith(expect.objectContaining({ queryString: "?ref=shared" })),
    );
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(apiGetMock).not.toHaveBeenCalledWith(
      MODEL_HUB_PATH,
      expect.objectContaining({ query: expect.objectContaining({ q: "gpt-5" }) }),
    );
  });

  it.each([
    { tab: "agents", name: "converter", filter: "operations", search: "Finance Platform", endpoint: "/a2a/agent-1" },
    {
      tab: "mcp",
      name: "github",
      filter: "sse",
      search: "Find code",
      endpoint: "https://gateway.example.com/github/mcp",
    },
  ])("filters, searches and opens a published item in $tab", async ({ tab, name, filter, search, endpoint }) => {
    uiSettings.mockReturnValue(enabled);
    const user = userEvent.setup();
    renderWithProviders(<PublicAiHub accessToken={null} />, { searchParams: { tab } });
    await user.click(await screen.findByRole("checkbox", { name: filter }));
    const link = { name: new RegExp(name) };
    expect(screen.queryByRole("link", link)).not.toBeInTheDocument();
    fireEvent.change(screen.getByRole("textbox", { name: /^Search / }), { target: { value: search } });
    expect(screen.getByText(new RegExp(`No .* match "${search}"`))).toBeInTheDocument();
    await user.click(within(screen.getByRole("table")).getByRole("button", { name: "Clear filters" }));
    expect(screen.getByRole("checkbox", { name: filter })).not.toBeChecked();
    await user.click(screen.getByRole("link", link));
    const details = within(await screen.findByRole("dialog"));
    expect(details.getByRole("textbox", { name: "Endpoint" })).toHaveValue(endpoint);
    if (tab === "agents") {
      expect(details.getByText("Convert currency")).toBeInTheDocument();
      expect(details.getByText(/A2ACardResolver/)).toBeInTheDocument();
      expect(details.getByText(/ClientFactory/)).toBeInTheDocument();
    } else {
      expect(details.getByText("OAuth")).toBeInTheDocument();
      expect(details.getByText(/from fastmcp import Client/)).toBeInTheDocument();
    }
  });

  it("disambiguates named agents and uses the endpoint ID for an unnamed agent", async () => {
    uiSettings.mockReturnValue(enabled);
    const agents = [AGENTS[0], { ...AGENTS[1], name: AGENTS[0].name }, { url: "/a2a/agent-3" }];
    apiGetMock.mockImplementation((path: string, options?: Query) =>
      path === AGENT_HUB_PATH ? Promise.resolve(agents) : respond(path, options),
    );
    const user = userEvent.setup();
    renderWithProviders(<PublicAiHub accessToken={null} />, { searchParams: { tab: "agents", open: AGENTS[0].name } });
    expect(await screen.findByText(/Several entries share the name/)).toHaveTextContent(AGENTS[0].name);
    expect(screen.queryByRole("textbox", { name: "Endpoint" })).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Close" }));
    const second = await screen.findByRole("link", { name: /Handles incidents/ });
    expect(second).toHaveAttribute("href", expect.stringContaining("openId=agent-2"));
    await user.click(second);
    expect(await screen.findByRole("textbox", { name: "Endpoint" })).toHaveValue(AGENTS[1].url);
    await user.click(screen.getByRole("button", { name: "Close" }));
    await user.click(await screen.findByRole("link", { name: "agent-3" }));
    expect(await screen.findByRole("textbox", { name: "Endpoint" })).toHaveValue("/a2a/agent-3");
  });

  it.each(["agents", "mcp"])(
    "retries failed %s links without substituting another entry for a removed ID",
    async (tab) => {
      uiSettings.mockReturnValue(enabled);
      const name = tab === "agents" ? "converter" : "github";
      apiGetMock.mockRejectedValue(new Error("HTTP 500"));
      renderWithProviders(<PublicAiHub accessToken={null} />, { searchParams: { tab, open: name, openId: "removed" } });
      const details = within(await screen.findByRole("dialog"));
      const retry = await details.findByRole("button", { name: "Try again" });
      respondWithModels();
      await userEvent.setup().click(retry);
      expect(await details.findByText(`“${name}” isn't listed here`)).toBeInTheDocument();
    },
  );

  it.each([
    { state: "fetching", tab: "agents", open: "triage", loading: "Loading agents…" },
    { state: "paused", tab: "mcp", open: "github", loading: "Loading MCP servers…" },
    { state: "failed", tab: "agents", open: "triage", loading: null },
  ])(
    "shows loading or retry and preserves the shared $tab link while the settings request is $state",
    async ({ state, tab, open, loading }) => {
      const refetch = vi.fn();
      const settings = { isEnabled: true, fetchStatus: state, isLoadingError: state === "failed", refetch };
      uiSettings.mockReturnValue(settings);
      if (state === "failed") apiGetMock.mockRejectedValue(new Error("HTTP 500"));
      const onUrlUpdate = vi.fn();
      const view = renderWithProviders(<PublicAiHub accessToken={null} />, {
        searchParams: { tab, open },
        onUrlUpdate,
      });
      await waitFor(() => expect(apiGetMock).toHaveBeenCalledWith(SKILL_HUB_PATH, expect.anything()));
      expect(apiGetMock).not.toHaveBeenCalledWith(AGENT_HUB_PATH, expect.anything());
      expect(apiGetMock).not.toHaveBeenCalledWith(MCP_HUB_PATH, expect.anything());
      expect(screen.getAllByRole("tab")).toHaveLength(2);
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
      if (loading) {
        expect(screen.getByRole("status")).toHaveTextContent(loading);
      } else {
        await userEvent.setup().click(screen.getByRole("button", { name: "Try again" }));
        expect(refetch).toHaveBeenCalledOnce();
        respondWithModels();
      }
      uiSettings.mockReturnValue(enabled);
      view.rerender(<PublicAiHub accessToken={null} />);
      expect(await screen.findByRole("heading", { level: 2, name: open })).toBeInTheDocument();
      expect(onUrlUpdate).not.toHaveBeenCalled();
    },
  );

  it("stays on Model Hub when a visitor searches models before the admin setting loads", async () => {
    uiSettings.mockReturnValue({ isEnabled: true });
    const view = renderWithProviders(<PublicAiHub accessToken={null} />, { searchParams: { tab: "agents" } });

    fireEvent.change(screen.getByRole("searchbox", { name: "Search models" }), { target: { value: "claude" } });
    expect(await screen.findByRole("link", { name: /claude-sonnet/ })).toBeInTheDocument();
    uiSettings.mockReturnValue(enabled);
    view.rerender(<PublicAiHub accessToken={null} />);

    expect(screen.getAllByRole("tab")).toHaveLength(4);
    expect(screen.getByRole("tab", { name: "Model Hub" })).toHaveAttribute("aria-selected", "true");
  });

  it("loads only the selected catalog even when models and skills fail", async () => {
    uiSettings.mockReturnValue(enabled);
    const user = userEvent.setup();
    apiGetMock.mockImplementation((path: string, options?: Query) =>
      path === AGENT_HUB_PATH || path === MCP_HUB_PATH ? respond(path, options) : Promise.reject(new Error("HTTP 500")),
    );
    renderWithProviders(<PublicAiHub accessToken={null} />);

    expect(await screen.findByText("Couldn't load models")).toBeInTheDocument();
    expect(apiGetMock).not.toHaveBeenCalledWith(AGENT_HUB_PATH, expect.anything());
    await user.click(screen.getByRole("tab", { name: "Agent Hub" }));
    expect(await screen.findByRole("link", { name: /triage/ })).toBeInTheDocument();
    expect(apiGetMock).not.toHaveBeenCalledWith(MCP_HUB_PATH, expect.anything());
    await user.click(screen.getByRole("tab", { name: "MCP Hub" }));
    expect(await screen.findByRole("link", { name: /Find code/ })).toBeInTheDocument();
  });

  it.each(["missing", "expired"])("redirects a visitor with a %s session when sign-in is required", async (session) => {
    uiSettings.mockReturnValue(requiresAuth);
    if (session === "expired") document.cookie = `token=${tokenExpiringIn(-3600)}; path=/`;
    renderWithProviders(<PublicAiHub accessToken={null} />, { searchParams: { tab: "agents" } });

    await waitFor(() => expect(replaceMock).toHaveBeenCalledWith(expect.stringContaining("login")));
    expect(screen.queryByRole("tab", { name: "Agent Hub" })).not.toBeInTheDocument();
    expect(apiGetMock).not.toHaveBeenCalledWith(AGENT_HUB_PATH, expect.anything());
    expect(apiGetMock).not.toHaveBeenCalledWith(MCP_HUB_PATH, expect.anything());
  });

  it("keeps a signed-in visitor on the hub when the admin requires sign-in", async () => {
    uiSettings.mockReturnValue(requiresAuth);
    document.cookie = `token=${tokenExpiringIn(3600)}; path=/`;
    renderWithProviders(<PublicAiHub accessToken={null} />, { searchParams: { tab: "mcp", open: "github" } });

    expect(await screen.findByRole("textbox", { name: "Endpoint" })).toHaveValue(
      "https://gateway.example.com/github/mcp",
    );
    expect(replaceMock).not.toHaveBeenCalled();
  });

  it("wires model search, provider, capability, mode, and sorting controls into the list API", async () => {
    const user = userEvent.setup();
    failModelsWith((options) =>
      options?.query?.["filter[providers][in]"] ? Promise.resolve(page([MODELS[1]])) : respond(MODEL_HUB_PATH, options),
    );
    renderWithProviders(<PublicAiHub accessToken={null} />);
    await screen.findByRole("link", { name: /claude-sonnet-4-5/ });

    await user.click(screen.getByRole("combobox", { name: "All providers" }));
    await user.click(await screen.findByRole("option", { name: "OpenAI" }));
    await user.keyboard("{Escape}");
    await user.click(screen.getByRole("checkbox", { name: "Vision" }));
    await user.click(screen.getByRole("button", { name: "Chat", exact: true }));
    fireEvent.change(screen.getByRole("textbox", { name: "Search models" }), { target: { value: "gpt" } });
    await chooseSelectOption(user, screen.getByRole("combobox", { name: "Sort by" }), "Input price");

    await waitFor(() =>
      expect(apiGetMock).toHaveBeenCalledWith(
        MODEL_HUB_PATH,
        expect.objectContaining({
          query: {
            page: 1,
            page_size: 50,
            q: "gpt",
            sort: "input_cost_per_token",
            "filter[providers][in]": "openai",
            "filter[features][in]": "vision",
            "filter[mode][in]": "chat",
          },
        }),
      ),
    );
    expect(await screen.findByText("1 model")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /gpt-5/ })).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: /claude-sonnet-4-5/ })).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Sort descending" }));

    await waitFor(() =>
      expect(apiGetMock).toHaveBeenCalledWith(
        MODEL_HUB_PATH,
        expect.objectContaining({ query: expect.objectContaining({ sort: "-input_cost_per_token", q: "gpt" }) }),
      ),
    );
    await user.click(screen.getByRole("button", { name: "All", exact: true }));

    await waitFor(() =>
      expect(apiGetMock).toHaveBeenLastCalledWith(
        MODEL_HUB_PATH,
        expect.objectContaining({
          query: {
            page: 1,
            page_size: 50,
            q: "gpt",
            sort: "-input_cost_per_token",
            "filter[providers][in]": "openai",
            "filter[features][in]": "vision",
          },
        }),
      ),
    );
    await user.click(screen.getByRole("button", { name: "Clear filters" }));

    await waitFor(() =>
      expect(apiGetMock).toHaveBeenLastCalledWith(
        MODEL_HUB_PATH,
        expect.objectContaining({ query: { page: 1, page_size: 50, q: "gpt", sort: "-input_cost_per_token" } }),
      ),
    );
    expect(screen.getByRole("combobox", { name: "All providers" })).toHaveValue("");
    expect(screen.getByRole("checkbox", { name: "Vision" })).not.toBeChecked();
    expect(screen.getByRole("button", { name: "Chat", exact: true })).toHaveAttribute("aria-pressed", "false");
    expect(screen.getByRole("button", { name: "All", exact: true })).toHaveAttribute("aria-pressed", "true");
  });

  it("combines skill domain and search filters and clears an empty result", async () => {
    const user = userEvent.setup();
    renderWithProviders(<PublicAiHub accessToken={null} />, { searchParams: { tab: "skills" } });
    await screen.findByRole("link", { name: /research-assistant/ });

    await user.click(screen.getByRole("checkbox", { name: "Engineering" }));
    expect(screen.queryByRole("link", { name: /research-assistant/ })).not.toBeInTheDocument();
    expect(screen.getByRole("link", { name: /review-changes/ })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /release-notes/ })).toBeInTheDocument();
    expect(screen.getByText("2 skills")).toBeInTheDocument();

    fireEvent.change(screen.getByRole("textbox", { name: /Search skills/ }), { target: { value: "changelog" } });
    expect(screen.getByRole("link", { name: /release-notes/ })).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: /review-changes/ })).not.toBeInTheDocument();

    fireEvent.change(screen.getByRole("textbox", { name: /Search skills/ }), { target: { value: "evidence" } });
    expect(screen.getByText('No skills match "evidence"')).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /^All domains/ }));
    expect(screen.getByRole("link", { name: /research-assistant/ })).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: /release-notes/ })).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Clear filters" }));
    expect(screen.getByText("3 skills")).toBeInTheDocument();
    expect(screen.getByRole("textbox", { name: /Search skills/ })).toHaveValue("");
    expect(screen.getByRole("checkbox", { name: "Engineering" })).not.toBeChecked();
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });

  it("finds skills by name, description, namespace, domain, and keywords", async () => {
    renderWithProviders(<PublicAiHub accessToken={null} />, { searchParams: { tab: "skills" } });
    await screen.findByRole("link", { name: /research-assistant/ });
    const search = screen.getByRole("textbox", { name: /Search skills/ });

    for (const value of ["research-assistant", "Answers research questions", "knowledge", "Research", "evidence"]) {
      fireEvent.change(search, { target: { value } });
      expect(screen.getByRole("link", { name: /research-assistant/ })).toBeInTheDocument();
      expect(screen.queryByRole("link", { name: /review-changes/ })).not.toBeInTheDocument();
      expect(screen.queryByRole("link", { name: /release-notes/ })).not.toBeInTheDocument();
    }
  });

  it("opens the chosen skill with its source and install commands and updates the URL", async () => {
    const onUrlUpdate = vi.fn();
    const user = userEvent.setup();
    const source = {
      source: "git-subdir",
      url: "https://gitlab.com/team/nested/research-tools.git",
      ref: "release-2",
      path: "plugins/research",
    };
    apiGetMock.mockImplementation((path: string, options?: Query) =>
      path === SKILL_HUB_PATH ? Promise.resolve({ plugins: [{ ...SKILLS[0], source }] }) : respond(path, options),
    );
    renderWithProviders(<PublicAiHub accessToken={null} />, { searchParams: { tab: "skills" }, onUrlUpdate });
    await user.click(await screen.findByRole("link", { name: /research-assistant/ }));

    const dialog = await screen.findByRole("dialog", { name: "Details" });
    expect(within(dialog).getByRole("heading", { name: "research-assistant", level: 2 })).toBeInTheDocument();
    expect(
      within(dialog).getByRole("button", {
        name: "gitlab.com/team/nested/research-tools/-/tree/release-2/plugins/research",
        exact: true,
      }),
    ).toHaveAttribute("href", "https://gitlab.com/team/nested/research-tools/-/tree/release-2/plugins/research");
    expect(within(dialog).getByText("knowledge")).toBeInTheDocument();
    expect(within(dialog).getByText("Research")).toBeInTheDocument();
    expect(
      within(dialog).getByText("/plugin marketplace add https://gateway.example.com/claude-code/marketplace.json"),
    ).toBeInTheDocument();
    expect(within(dialog).getByText("/plugin install research-assistant@litellm")).toBeInTheDocument();
    await waitFor(() =>
      expect(onUrlUpdate).toHaveBeenLastCalledWith(
        expect.objectContaining({ queryString: "?tab=skills&open=research-assistant" }),
      ),
    );
  });

  it("selects the skill named by a shared link instead of the first skill", async () => {
    renderWithProviders(<PublicAiHub accessToken={null} />, {
      searchParams: { tab: "skills", open: "review-changes" },
    });

    expect(await screen.findByRole("heading", { level: 2, name: "review-changes" })).toBeInTheDocument();
    expect(screen.getByText("/plugin install review-changes@litellm")).toBeInTheDocument();
    expect(screen.queryByRole("heading", { level: 2, name: "release-notes" })).not.toBeInTheDocument();
  });
});

it("filters skills by tag and scan status, searches people, and scopes filters to Skills", async () => {
  const user = userEvent.setup();
  const onUrlUpdate = vi.fn();
  renderWithProviders(<PublicAiHub accessToken={null} />, { searchParams: { tab: "skills" }, onUrlUpdate });
  await screen.findByRole("link", { name: /research-assistant/ });
  await user.click(screen.getByRole("button", { name: "Downloads" }));
  expect(within(screen.getAllByRole("row")[1]).getByRole("link", { name: /review-changes/ })).toBeInTheDocument();
  await user.click(screen.getByRole("button", { name: "Downloads" }));
  expect(within(screen.getAllByRole("row")[1]).getByRole("link", { name: /release-notes/ })).toBeInTheDocument();
  await chooseSelectOption(user, screen.getByRole("combobox", { name: "Filter by tag" }), "evidence");
  expect(screen.queryByRole("link", { name: /review-changes/ })).not.toBeInTheDocument();
  expect(screen.getByText("writer@example.test")).toBeInTheDocument();
  expect(screen.getByText("reviewer@example.test")).toBeInTheDocument();
  await chooseSelectOption(user, screen.getByRole("combobox", { name: "Security scan" }), "Security scan: No");
  expect(screen.queryByRole("link", { name: /research-assistant/ })).not.toBeInTheDocument();
  await chooseSelectOption(user, screen.getByRole("combobox", { name: "Security scan" }), "Security scan: Yes");
  fireEvent.change(screen.getByRole("textbox", { name: /Search skills/ }), {
    target: { value: "reviewer@example.test" },
  });
  await waitFor(() =>
    expect(onUrlUpdate).toHaveBeenLastCalledWith(
      expect.objectContaining({
        queryString: expect.stringContaining("skills_search=reviewer@example.test"),
      }),
    ),
  );
  expect(screen.getByRole("link", { name: /research-assistant/ })).toBeInTheDocument();
  await waitFor(() =>
    expect(onUrlUpdate).toHaveBeenLastCalledWith(
      expect.objectContaining({
        queryString: expect.stringContaining("skills_filter_tag=evidence"),
      }),
    ),
  );
  await user.click(screen.getByRole("tab", { name: "Model Hub" }));
  expect(screen.queryByRole("combobox", { name: "Filter by tag" })).not.toBeInTheDocument();
});

it("stays on the hub while discovery retries for a saved worker session", async () => {
  const url = "https://worker.example";
  const token = tokenExpiringIn(3600);
  sessionStorage.setItem("litellm_selected_worker_id", "primary");
  sessionStorage.setItem("litellm_worker_url", url);
  sessionStorage.setItem("litellm_worker_sessions", JSON.stringify({ primary: { url, token } }));
  vi.resetModules();
  vi.doUnmock("@/app/(dashboard)/hooks/uiSettings/useUISettings");
  vi.doUnmock("@/components/networking");
  vi.doUnmock("@/lib/telemetry/uiEvents");
  vi.doUnmock("next/navigation");
  vi.doUnmock("next-themes");

  const recovery = Promise.withResolvers<Response>();
  const discovery = vi
    .fn()
    .mockImplementationOnce(() => Promise.resolve(new Response(null, { status: 503 })))
    .mockImplementationOnce(() => Promise.resolve(new Response(null, { status: 503 })))
    .mockReturnValue(recovery.promise);
  const catalogOrigins: string[] = [];
  vi.mocked(fetch).mockImplementation(async (input) => {
    const requestUrl = new URL(input instanceof Request ? input.url : String(input), window.location.href);
    const path = requestUrl.pathname;
    if (path === "/litellm/.well-known/litellm-ui-config") return discovery();
    if (path === "/get/ui_settings") return Response.json(requiresAuth.data);
    if (path.startsWith("/public/")) catalogOrigins.push(requestUrl.origin);
    if (path === "/public/model_hub/info") return Response.json(hubInfo);
    if (path === MODEL_HUB_PATH) {
      const modelGroup = requestUrl.origin === url ? "worker-only-model" : "control-plane-model";
      return Response.json(page([{ ...MODELS[0], model_group: modelGroup }]));
    }
    if (path === SKILL_HUB_PATH) return Response.json({ plugins: [] });
    return Response.json({ detail: "Not found" }, { status: 404 });
  });

  try {
    const { AuthProvider } = await import("@/contexts/AuthContext");
    const { default: Hub } = await import("./PublicAiHub");
    renderWithProviders(
      <AuthProvider>
        <Hub accessToken={null} />
      </AuthProvider>,
    );
    await waitFor(() => expect(discovery).toHaveBeenCalledTimes(3), { timeout: 2500 });
    expect(replaceMock).not.toHaveBeenCalled();
    expect(catalogOrigins).toEqual([]);
    await act(async () => {
      recovery.resolve(Response.json({ is_control_plane: true, workers: [{ worker_id: "primary", url }] }));
    });
    expect(await screen.findByRole("tab", { name: "MCP Hub" })).toBeInTheDocument();
    expect(await screen.findByText("worker-only-model")).toBeInTheDocument();
    expect(screen.queryByText("control-plane-model")).not.toBeInTheDocument();
    expect(catalogOrigins.length).toBeGreaterThan(0);
    expect(catalogOrigins.every((origin) => origin === url)).toBe(true);
    expect(replaceMock).not.toHaveBeenCalled();
  } finally {
    sessionStorage.clear();
  }
});
