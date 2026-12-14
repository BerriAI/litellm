import { fireEvent, render, within } from "@testing-library/react";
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
  uiSettings: {
    values: {} as Record<string, unknown>,
    state: "loaded" as "loaded" | "fetching" | "paused" | "failed" | "unread",
    refetch: vi.fn(),
  },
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

vi.mock("@/app/(dashboard)/hooks/uiSettings/useUISettings", () => ({
  useUISettings: () => ({
    data: uiSettings.state === "loaded" ? uiSettings : undefined,
    isLoading: uiSettings.state === "fetching",
    isPending: uiSettings.state !== "loaded" && uiSettings.state !== "failed",
    fetchStatus: uiSettings.state === "fetching" || uiSettings.state === "paused" ? uiSettings.state : "idle",
    isLoadingError: uiSettings.state === "failed",
    refetch: uiSettings.refetch,
  }),
}));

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
const SHOW_AGENTS_AND_MCP = { show_agents_and_mcp_on_public_ai_hub: true };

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
    protocolVersion: "1.0",
    name: "currency-converter",
    description: "Converts amounts between currencies",
    url: "https://gateway.example.com/a2a/agent-1",
    version: "1.2.0",
    capabilities: { streaming: true },
    defaultInputModes: ["text"],
    defaultOutputModes: ["text"],
    provider: { organization: "Finance Platform", url: "https://example.com" },
    skills: [{ id: "convert", name: "Convert currency", description: "Convert an amount", tags: ["finance"] }],
  },
  {
    protocolVersion: "1.0",
    name: "incident-triage",
    description: "Classifies incoming incidents",
    url: "https://gateway.example.com/a2a/agent-2",
    version: "2.0.0",
    defaultInputModes: ["text"],
    defaultOutputModes: ["text"],
    skills: [{ id: "triage", name: "Triage", description: "Assign severity", tags: ["operations"] }],
  },
];

const MCP_SERVERS = [
  {
    server_id: "server-1",
    name: "github_tools",
    server_name: "github_tools",
    transport: "http",
    auth_type: "oauth2",
    mcp_info: { server_name: "github_tools", description: "Search repositories" },
  },
  {
    server_id: "server-2",
    name: "docs_search",
    server_name: "docs_search",
    transport: "sse",
    auth_type: "api_key",
    mcp_info: { server_name: "docs_search", description: "Search the documentation" },
  },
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
  uiSettings.values = {};
  uiSettings.state = "loaded";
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

  it.each(["agents", "mcp"])("clears the name and ID from a disabled %s tab", async (tab) => {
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

  it("adds Agent Hub and MCP Hub between Models and Skills when the admin turns them on", async () => {
    uiSettings.values = SHOW_AGENTS_AND_MCP;
    const user = userEvent.setup();
    renderWithProviders(<PublicAiHub accessToken={null} />);

    await screen.findByRole("link", { name: /claude-sonnet-4-5/ });
    expect(screen.getAllByRole("tab").map((tab) => tab.textContent)).toEqual([
      "Model Hub",
      "Agent Hub",
      "MCP Hub",
      "Skills Hub",
    ]);
    expect(apiGetMock).not.toHaveBeenCalledWith(AGENT_HUB_PATH, expect.anything());
    expect(apiGetMock).not.toHaveBeenCalledWith(MCP_HUB_PATH, expect.anything());
    await user.click(screen.getByRole("tab", { name: "Agent Hub" }));
    expect(await screen.findByRole("link", { name: /currency-converter/ })).toBeInTheDocument();
    expect(screen.getByRole("heading", { level: 1, name: "Agent Hub" })).toBeInTheDocument();
    expect(screen.getByText("2 agents")).toBeInTheDocument();
    fireEvent.change(screen.getByRole("textbox", { name: "Search agents" }), { target: { value: "Finance Platform" } });
    expect(screen.getByText("1 agent")).toBeInTheDocument();
    expect(screen.getByText("Finance Platform")).toBeInTheDocument();
    expect(apiGetMock).not.toHaveBeenCalledWith(MCP_HUB_PATH, expect.anything());
    await user.click(screen.getByRole("tab", { name: "MCP Hub" }));
    expect(await screen.findByRole("link", { name: /github_tools/ })).toBeInTheDocument();
    expect(screen.getByRole("heading", { level: 1, name: "MCP Hub" })).toBeInTheDocument();
    expect(screen.getByText("2 MCP servers")).toBeInTheDocument();
    expect(screen.getByText("OAuth")).toBeInTheDocument();
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });

  it("narrows agents by skill tag and search, then opens one with its endpoint and call steps", async () => {
    uiSettings.values = SHOW_AGENTS_AND_MCP;
    const onUrlUpdate = vi.fn();
    const user = userEvent.setup();
    renderWithProviders(<PublicAiHub accessToken={null} />, { searchParams: { tab: "agents" }, onUrlUpdate });
    await screen.findByRole("link", { name: /currency-converter/ });

    await user.click(screen.getByRole("checkbox", { name: "operations" }));
    expect(screen.queryByRole("link", { name: /currency-converter/ })).not.toBeInTheDocument();
    expect(screen.getByText("1 agent")).toBeInTheDocument();
    fireEvent.change(screen.getByRole("textbox", { name: "Search agents" }), { target: { value: "currencies" } });
    expect(screen.getByText('No agents match "currencies"')).toBeInTheDocument();
    await user.click(within(screen.getByRole("table")).getByRole("button", { name: "Clear filters" }));
    expect(screen.getByText("2 agents")).toBeInTheDocument();
    expect(screen.getByRole("checkbox", { name: "operations" })).not.toBeChecked();
    await user.click(screen.getByRole("link", { name: /currency-converter/ }));

    const dialog = await screen.findByRole("dialog", { name: "Details" });
    expect(within(dialog).getByRole("heading", { level: 2, name: "currency-converter" })).toBeInTheDocument();
    expect(within(dialog).getByRole("textbox", { name: "Endpoint" })).toHaveValue(AGENTS[0].url);
    expect(within(dialog).getByText("Convert currency")).toBeInTheDocument();
    expect(within(dialog).getByText("Step 2: Call the agent")).toBeInTheDocument();
    expect(within(dialog).getByText(/httpx_client = httpx\.AsyncClient\(/)).toBeInTheDocument();
    expect(
      within(dialog).getByText(/ClientFactory\(ClientConfig\(httpx_client=httpx_client\)\)\.create\(card\)/),
    ).toBeInTheDocument();
    await waitFor(() =>
      expect(onUrlUpdate).toHaveBeenLastCalledWith(
        expect.objectContaining({ queryString: "?tab=agents&open=currency-converter&openId=agent-1" }),
      ),
    );
  });

  it("disambiguates named agents and uses the endpoint ID for an unnamed agent", async () => {
    uiSettings.values = SHOW_AGENTS_AND_MCP;
    const agents = [AGENTS[0], { ...AGENTS[1], name: AGENTS[0].name }, { url: "/a2a/agent-3" }];
    apiGetMock.mockImplementation((path: string, options?: Query) =>
      path === AGENT_HUB_PATH ? Promise.resolve(agents) : respond(path, options),
    );
    const user = userEvent.setup();
    renderWithProviders(<PublicAiHub accessToken={null} />, { searchParams: { tab: "agents", open: AGENTS[0].name } });
    expect(await screen.findByText(/Several entries share the name/)).toHaveTextContent(AGENTS[0].name);
    expect(screen.queryByRole("textbox", { name: "Endpoint" })).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Close" }));
    const second = await screen.findByRole("link", { name: /Classifies incoming incidents/ });
    expect(second).toHaveAttribute("href", expect.stringContaining("openId=agent-2"));
    await user.click(second);
    expect(await screen.findByRole("textbox", { name: "Endpoint" })).toHaveValue(AGENTS[1].url);
    await user.click(screen.getByRole("button", { name: "Close" }));
    await user.click(await screen.findByRole("link", { name: "agent-3" }));
    expect(await screen.findByRole("textbox", { name: "Endpoint" })).toHaveValue("/a2a/agent-3");
  });

  it("does not substitute another agent when a shared endpoint is removed", async () => {
    uiSettings.values = SHOW_AGENTS_AND_MCP;
    renderWithProviders(<PublicAiHub accessToken={null} />, {
      searchParams: { tab: "agents", open: "currency-converter", openId: "removed" },
    });
    expect(await screen.findByText("“currency-converter” isn't listed here")).toBeInTheDocument();
  });

  it("narrows MCP servers by transport and opens the one named by a shared link", async () => {
    uiSettings.values = SHOW_AGENTS_AND_MCP;
    const user = userEvent.setup();
    renderWithProviders(<PublicAiHub accessToken={null} />, { searchParams: { tab: "mcp", open: "github_tools" } });

    const dialog = await screen.findByRole("dialog", { name: "Details" });
    expect(await within(dialog).findByRole("heading", { level: 2, name: "github_tools" })).toBeInTheDocument();
    expect(within(dialog).getByRole("textbox", { name: "Endpoint" })).toHaveValue(
      "https://gateway.example.com/github_tools/mcp",
    );
    expect(within(dialog).getByText(/from fastmcp import Client/)).toBeInTheDocument();
    await user.click(within(dialog).getByRole("button", { name: "Close" }));
    await user.click(screen.getByRole("checkbox", { name: "sse" }));
    expect(screen.getByRole("link", { name: /docs_search/ })).toBeInTheDocument();
    expect(screen.queryByRole("link", { name: /github_tools/ })).not.toBeInTheDocument();
    expect(screen.getByText("1 MCP server")).toBeInTheDocument();
  });

  it.each(["agents", "mcp"])("reports a missing shared item and a failed load in the %s tab", async (tab) => {
    uiSettings.values = SHOW_AGENTS_AND_MCP;
    const user = userEvent.setup();
    const failing = vi.fn(() => Promise.reject(new Error("HTTP 500")));
    apiGetMock.mockImplementation((path: string, options?: Query) =>
      path === AGENT_HUB_PATH || path === MCP_HUB_PATH ? failing() : respond(path, options),
    );
    renderWithProviders(<PublicAiHub accessToken={null} />, { searchParams: { tab, open: "retired-item" } });

    const dialog = await screen.findByRole("dialog", { name: "Details" });
    const retry = await within(dialog).findByRole("button", { name: "Try again" });
    respondWithModels();
    await user.click(retry);

    expect(await within(dialog).findByText("“retired-item” isn't listed here")).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: tab === "agents" ? "Agent Hub" : "MCP Hub", hidden: true })).toHaveAttribute(
      "aria-selected",
      "true",
    );
  });

  it.each(["fetching", "paused"] as const)("holds a shared agent link while the admin setting is %s", async (state) => {
    uiSettings.state = state;
    uiSettings.values = SHOW_AGENTS_AND_MCP;
    const onUrlUpdate = vi.fn();
    const view = renderWithProviders(<PublicAiHub accessToken={null} />, {
      searchParams: { tab: "agents", open: "incident-triage" },
      onUrlUpdate,
    });

    await waitFor(() => expect(apiGetMock).toHaveBeenCalledWith(SKILL_HUB_PATH, expect.anything()));
    expect(apiGetMock).not.toHaveBeenCalledWith(AGENT_HUB_PATH, expect.anything());
    expect(screen.getByRole("textbox", { name: "Search agents" })).toBeInTheDocument();
    expect(screen.getAllByRole("tab")).toHaveLength(2);
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    uiSettings.state = "loaded";
    view.rerender(<PublicAiHub accessToken={null} />);

    expect(await screen.findByRole("heading", { level: 2, name: "incident-triage" })).toBeInTheDocument();
    expect(onUrlUpdate).not.toHaveBeenCalled();
  });

  it("stays on Model Hub when a visitor searches models before the admin setting loads", async () => {
    uiSettings.state = "fetching";
    uiSettings.values = SHOW_AGENTS_AND_MCP;
    const view = renderWithProviders(<PublicAiHub accessToken={null} />, { searchParams: { tab: "agents" } });

    fireEvent.change(screen.getByRole("searchbox", { name: "Search models" }), { target: { value: "claude" } });
    expect(await screen.findByRole("link", { name: /claude-sonnet/ })).toBeInTheDocument();
    uiSettings.state = "loaded";
    view.rerender(<PublicAiHub accessToken={null} />);

    expect(screen.getAllByRole("tab")).toHaveLength(4);
    expect(screen.getByRole("tab", { name: "Model Hub" })).toHaveAttribute("aria-selected", "true");
  });

  it("offers a retry on a shared agent link when the admin setting cannot be read", async () => {
    uiSettings.state = "failed";
    uiSettings.values = SHOW_AGENTS_AND_MCP;
    apiGetMock.mockImplementation((path: string, options?: Query) =>
      path === MODEL_HUB_PATH || path === SKILL_HUB_PATH
        ? Promise.reject(new Error("Unavailable"))
        : respond(path, options),
    );
    const onUrlUpdate = vi.fn();
    const user = userEvent.setup();
    const view = renderWithProviders(<PublicAiHub accessToken={null} />, {
      searchParams: { tab: "agents" },
      onUrlUpdate,
    });
    uiSettings.refetch.mockImplementationOnce(() => {
      uiSettings.state = "loaded";
      view.rerender(<PublicAiHub accessToken={null} />);
    });

    await user.click(await screen.findByRole("button", { name: "Retry" }));

    expect(await screen.findByRole("link", { name: /incident-triage/ })).toBeInTheDocument();
    expect(screen.getAllByRole("tab")).toHaveLength(4);
    expect(onUrlUpdate).not.toHaveBeenCalled();
  });

  it("retires an old agent link where settings are never read", async () => {
    uiSettings.state = "unread";
    const onUrlUpdate = vi.fn();
    renderWithProviders(<PublicAiHub accessToken={null} />, {
      searchParams: { tab: "agents", open: "incident-triage", ref: "shared" },
      onUrlUpdate,
      resetUrlUpdateQueueOnMount: false,
    });

    await waitFor(() =>
      expect(onUrlUpdate).toHaveBeenLastCalledWith(expect.objectContaining({ queryString: "?ref=shared" })),
    );
    expect(screen.getByRole("tab", { name: "Model Hub" })).toHaveAttribute("aria-selected", "true");
  });

  it("keeps Agent Hub open when models and skills cannot load", async () => {
    uiSettings.values = SHOW_AGENTS_AND_MCP;
    const user = userEvent.setup();
    apiGetMock.mockImplementation((path: string, options?: Query) =>
      path === AGENT_HUB_PATH || path === MCP_HUB_PATH ? respond(path, options) : Promise.reject(new Error("HTTP 500")),
    );
    renderWithProviders(<PublicAiHub accessToken={null} />);

    expect(await screen.findByText("Couldn't load models")).toBeInTheDocument();
    await user.click(screen.getByRole("tab", { name: "Agent Hub" }));
    expect(await screen.findByRole("link", { name: /incident-triage/ })).toBeInTheDocument();
  });

  it.each(["missing", "expired"])("redirects a visitor with a %s session when sign-in is required", async (session) => {
    uiSettings.values = { require_auth_for_public_ai_hub: true, ...SHOW_AGENTS_AND_MCP };
    if (session === "expired") document.cookie = `token=${tokenExpiringIn(-3600)}; path=/`;
    renderWithProviders(<PublicAiHub accessToken={null} />, { searchParams: { tab: "agents" } });

    await waitFor(() => expect(replaceMock).toHaveBeenCalledWith(expect.stringContaining("login")));
    expect(screen.queryByRole("tab", { name: "Agent Hub" })).not.toBeInTheDocument();
    expect(apiGetMock).not.toHaveBeenCalledWith(AGENT_HUB_PATH, expect.anything());
    expect(apiGetMock).not.toHaveBeenCalledWith(MCP_HUB_PATH, expect.anything());
  });

  it("keeps a signed-in visitor on the hub when the admin requires sign-in", async () => {
    uiSettings.values = { require_auth_for_public_ai_hub: true, ...SHOW_AGENTS_AND_MCP };
    document.cookie = `token=${tokenExpiringIn(3600)}; path=/`;
    renderWithProviders(<PublicAiHub accessToken={null} />, { searchParams: { tab: "mcp" } });

    expect(await screen.findByRole("link", { name: /github_tools/ })).toBeInTheDocument();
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
