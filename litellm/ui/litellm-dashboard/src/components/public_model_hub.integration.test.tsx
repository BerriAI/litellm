import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { describe, it, expect, vi, beforeAll, beforeEach } from "vitest";
import { render, screen, waitFor, within, fireEvent } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { flexRender, getCoreRowModel, useReactTable } from "@tanstack/react-table";
import PublicModelHub from "./public_model_hub";
import { getClaudeCodePluginsList, skillHubPublicCall } from "./networking";
import { getPublicMCPHubColumns } from "./PublicModelHubTableColumns";
import type { AgentCard, MCPServerData, ModelGroupInfo } from "./PublicModelHubTableColumns";

const { apiGetMock } = vi.hoisted(() => ({ apiGetMock: vi.fn() }));

vi.mock("next/navigation", () => ({
  useRouter: vi.fn(() => ({
    replace: vi.fn(),
    push: vi.fn(),
    refresh: vi.fn(),
  })),
}));

vi.mock("./networking", async (importOriginal) => {
  const actual = await importOriginal<typeof import("./networking")>();
  return {
    ...actual,
    apiClient: { ...actual.apiClient, get: apiGetMock },
    modelHubPublicModelsCall: vi.fn().mockResolvedValue([]),
    getPublicModelHubInfo: vi.fn().mockResolvedValue({
      docs_title: "LiteLLM Gateway",
      custom_docs_description: null,
      litellm_version: "1.0.0",
      useful_links: {},
    }),
    getProxyBaseUrl: vi.fn(() => "https://backend.example.com"),
    getGatewayBaseUrl: vi.fn(() => "https://gateway.example.com"),
    agentHubPublicModelsCall: vi.fn().mockResolvedValue([]),
    mcpHubPublicServersCall: vi.fn().mockResolvedValue([]),
    skillHubPublicCall: vi.fn().mockResolvedValue({ plugins: [] }),
    getClaudeCodePluginsList: vi.fn().mockResolvedValue({ plugins: [] }),
    getUiConfig: vi.fn().mockResolvedValue({}),
  };
});

vi.mock("./navbar", () => ({
  default: vi.fn(() => <div data-testid="navbar">Navbar Component</div>),
}));

const MODEL_HUB_PATH = "/public/v1/model_hub";

const FACET_VALUES: Record<string, string[]> = {
  [`${MODEL_HUB_PATH}/providers`]: ["anthropic", "openai"],
  [`${MODEL_HUB_PATH}/modes`]: ["chat", "embedding"],
  [`${MODEL_HUB_PATH}/features`]: ["function_calling", "vision"],
};

const MODEL_DEFAULTS = {
  providers: ["openai"],
  mode: "chat",
  supports_function_calling: false,
  supports_vision: false,
  supports_parallel_function_calling: false,
};

const model = (overrides: Partial<ModelGroupInfo> & { model_group: string }): ModelGroupInfo => ({
  ...MODEL_DEFAULTS,
  ...overrides,
});

const passThrough = (name: string, path: string, methods?: string[]): ModelGroupInfo => {
  const spec: Partial<ModelGroupInfo> & { model_group: string } = {
    model_group: name,
    providers: [],
    mode: "passthrough",
    pass_through_path: path,
    pass_through_methods: methods,
  };
  return model(spec);
};

const DEFAULT_MODELS = [model({ model_group: "gpt-4" }), model({ model_group: "claude-3", providers: ["anthropic"] })];
const mockAgent: AgentCard = {
  protocolVersion: "1",
  name: "row-activation-agent",
  description: "Agent used for row activation",
  url: "https://example.com/agent",
  version: "1.0",
  defaultInputModes: [],
  defaultOutputModes: [],
  skills: [],
};

const respondWith = (
  rows: ModelGroupInfo[],
  totalCount: number = rows.length,
  pageSize: number = 50,
  facetValues: Record<string, string[]> = FACET_VALUES,
) =>
  apiGetMock.mockImplementation((path: string) => {
    if (path === "/skill-hub/skills/private-skill/versions") return Promise.resolve({ versions: [], total: 0 });
    const facet = facetValues[path];
    if (facet) {
      return Promise.resolve({
        data: facet,
        meta: { page: 1, page_size: 100, has_more: false },
        links: { self: path, prev: null, next: null },
      });
    }
    return Promise.resolve({
      data: rows,
      meta: {
        total_count: totalCount,
        page: 1,
        page_size: pageSize,
        total_pages: Math.max(Math.ceil(totalCount / pageSize), 1),
      },
      links: { self: MODEL_HUB_PATH, first: MODEL_HUB_PATH, prev: null, next: null, last: MODEL_HUB_PATH },
    });
  });

type QueryRecord = Record<string, string | number>;

const modelCalls = () => apiGetMock.mock.calls.filter((call) => call[0] === MODEL_HUB_PATH);
const facetPaths = (): string[] =>
  apiGetMock.mock.calls.map((call) => String(call[0])).filter((path) => path.startsWith(`${MODEL_HUB_PATH}/`));
const modelQueries = (): QueryRecord[] => modelCalls().map((call) => (call[1] as { query: QueryRecord }).query);
const lastModelQuery = (): QueryRecord => modelQueries()[modelQueries().length - 1];

const renderHub = (props: React.ComponentProps<typeof PublicModelHub> = {}) => {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false, gcTime: 0 } } });
  return render(
    <QueryClientProvider client={client}>
      <NuqsTestingAdapter>
        <PublicModelHub {...props} />
      </NuqsTestingAdapter>
    </QueryClientProvider>,
  );
};

beforeAll(() => {
  Object.defineProperty(window, "matchMedia", {
    writable: true,
    value: (query: string) => ({
      matches: false,
      media: query,
      onchange: null,
      addListener: () => {},
      removeListener: () => {},
      addEventListener: () => {},
      removeEventListener: () => {},
      dispatchEvent: () => false,
    }),
  });
});

beforeEach(() => {
  vi.clearAllMocks();
  vi.mocked(getClaudeCodePluginsList).mockReset().mockResolvedValue({ plugins: [] });
  vi.mocked(skillHubPublicCall).mockReset().mockResolvedValue({ plugins: [] });
  respondWith(DEFAULT_MODELS);
  Storage.prototype.getItem = vi.fn(() => "false");
  Storage.prototype.setItem = vi.fn();
  Object.defineProperty(window, "location", {
    writable: true,
    value: {
      pathname: "/",
      origin: "http://localhost:3000",
      href: "http://localhost:3000/",
    },
  });
});

describe("PublicModelHub", () => {
  it.each([true, false])("keeps Skills catalog credentials scoped to embedded=%s", async (isEmbedded) => {
    vi.mocked(getClaudeCodePluginsList).mockResolvedValueOnce({
      plugins: [{ id: "private-skill", name: "private-skill", source: {}, enabled: false }],
    });
    vi.mocked(skillHubPublicCall).mockResolvedValueOnce({
      plugins: [{ id: "public-skill", name: "public-skill", source: {}, enabled: true }],
    });
    renderHub({ isEmbedded, accessToken: "dashboard-session" });
    await userEvent.click(await screen.findByRole("tab", { name: "Skills Hub" }));
    expect(
      await screen.findByRole("button", { name: isEmbedded ? "private-skill" : "public-skill" }),
    ).toBeInTheDocument();
    if (isEmbedded) {
      expect(getClaudeCodePluginsList).toHaveBeenCalledWith("dashboard-session");
      expect(skillHubPublicCall).not.toHaveBeenCalled();
      await userEvent.click(screen.getByRole("button", { name: "private-skill" }));
      await userEvent.click(await screen.findByRole("tab", { name: "Version history" }));
      await waitFor(() =>
        expect(apiGetMock).toHaveBeenCalledWith(
          "/skill-hub/skills/private-skill/versions",
          expect.objectContaining({ accessToken: "dashboard-session" }),
        ),
      );
    } else {
      expect(getClaudeCodePluginsList).not.toHaveBeenCalled();
    }
  });

  it("renders", () => {
    const { container } = renderHub();
    expect(container).toBeInTheDocument();
  });

  it("loads the first page of models from the paginated public endpoint", async () => {
    renderHub();

    expect(await screen.findByText("gpt-4")).toBeInTheDocument();
    expect(
      within(within(screen.getByRole("row", { name: "Open model gpt-4" })).getAllByRole("cell")[0]).queryByAltText(""),
    ).not.toBeInTheDocument();
    expect(modelCalls()[0][0]).toBe(MODEL_HUB_PATH);
    expect(modelQueries()[0]).toEqual({ page: 1, page_size: 50, sort: "model_group" });
  });

  it("opens model details by clicking a plain cell and exposes the accessible row name", async () => {
    const user = userEvent.setup();
    respondWith([model({ model_group: "gpt-4" })]);
    renderHub();

    const row = await screen.findByRole("row", { name: "Open model gpt-4" });
    await user.click(within(row).getByText("gpt-4"));

    expect(await screen.findByRole("heading", { name: "gpt-4" })).toBeInTheDocument();
  });

  it("opens model details when Enter is pressed on the focused row", async () => {
    const user = userEvent.setup();
    respondWith([model({ model_group: "gpt-4" })]);
    renderHub();

    const row = await screen.findByRole("row", { name: "Open model gpt-4" });
    row.focus();
    expect(row).toHaveFocus();
    await user.keyboard("{Enter}");

    expect(await screen.findByRole("heading", { name: "gpt-4" })).toBeInTheDocument();
  });

  it("opens agent details from a plain cell and exposes the accessible row name", async () => {
    const user = userEvent.setup();
    const networkingModule = await import("./networking");
    vi.mocked(networkingModule.agentHubPublicModelsCall).mockResolvedValueOnce([mockAgent]);
    renderHub();

    await user.click(await screen.findByRole("tab", { name: "Agent Hub" }));
    const row = await screen.findByRole("row", { name: "Open agent row-activation-agent" });
    await user.click(within(row).getByText("row-activation-agent"));

    expect(await screen.findByRole("heading", { name: "row-activation-agent" })).toBeInTheDocument();
  });

  it("opens agent details when Enter is pressed on the focused row", async () => {
    const user = userEvent.setup();
    const networkingModule = await import("./networking");
    vi.mocked(networkingModule.agentHubPublicModelsCall).mockResolvedValueOnce([mockAgent]);
    renderHub();

    await user.click(await screen.findByRole("tab", { name: "Agent Hub" }));
    const row = await screen.findByRole("row", { name: "Open agent row-activation-agent" });
    row.focus();
    expect(row).toHaveFocus();
    await user.keyboard("{Enter}");

    expect(await screen.findByRole("heading", { name: "row-activation-agent" })).toBeInTheDocument();
  });

  it("waits for the resolved proxy base url before asking for a page", async () => {
    const networkingModule = await import("./networking");
    let publishConfig: () => void = () => {};
    vi.mocked(networkingModule.getUiConfig).mockReturnValueOnce(
      new Promise((resolve) => {
        publishConfig = () => resolve({} as Awaited<ReturnType<typeof networkingModule.getUiConfig>>);
      }),
    );

    renderHub();
    await new Promise((resolve) => setTimeout(resolve, 50));
    expect(modelCalls()).toHaveLength(0);

    publishConfig();

    await waitFor(() => expect(modelCalls().length).toBeGreaterThan(0));
  });

  it("stops calling the unpaginated public model hub route", async () => {
    const networkingModule = await import("./networking");
    renderHub();

    await waitFor(() => expect(apiGetMock).toHaveBeenCalled());
    expect(networkingModule.modelHubPublicModelsCall).not.toHaveBeenCalled();
  });

  it("counts the whole catalogue from the response meta, not the rows on screen", async () => {
    respondWith(DEFAULT_MODELS, 300);
    renderHub();

    await screen.findByText("gpt-4");
    expect(screen.getByTestId("pagination-range")).toHaveTextContent("of 300");
    expect(screen.getByTestId("pagination-page")).toHaveTextContent("Page 1 of 6");
  });

  it("asks the server for the next page", async () => {
    const user = userEvent.setup();
    respondWith(DEFAULT_MODELS, 300);
    renderHub();
    await screen.findByText("gpt-4");

    await user.click(screen.getByTestId("pagination-next"));

    await waitFor(() => expect(lastModelQuery().page).toBe(2));
    expect(lastModelQuery().page_size).toBe(50);
  });

  it("asks the server for a different page size", async () => {
    const user = userEvent.setup();
    respondWith(DEFAULT_MODELS, 300);
    renderHub();
    await screen.findByText("gpt-4");

    await user.click(screen.getByTestId("pagination-page-size"));
    await user.click(await screen.findByRole("option", { name: "25" }));

    await waitFor(() => expect(lastModelQuery().page_size).toBe(25));
  });

  it("asks the server to sort, in the sort form the endpoint accepts", async () => {
    const user = userEvent.setup();
    renderHub();
    await screen.findByText("gpt-4");

    await user.click(screen.getByTestId("sort-header-model_group"));
    await waitFor(() => expect(lastModelQuery().sort).toBe("-model_group"));

    await user.click(screen.getByTestId("sort-header-input_cost_per_token"));
    await waitFor(() => expect(lastModelQuery().sort).toBe("-input_cost_per_token"));
  });

  it("renders the page in the order the server sent it, without re-sorting locally", async () => {
    const user = userEvent.setup();
    respondWith([model({ model_group: "alpha-model" }), model({ model_group: "zeta-model" })], 300);
    renderHub();
    await screen.findByText("alpha-model");

    await user.click(screen.getByTestId("sort-header-model_group"));
    await waitFor(() => expect(lastModelQuery().sort).toBe("-model_group"));

    const rendered = screen.getAllByText(/-model$/).map((cell) => cell.textContent);
    expect(rendered).toEqual(["alpha-model", "zeta-model"]);
  });

  it("offers sorting on exactly the fields the endpoint accepts", async () => {
    renderHub();
    await screen.findByText("gpt-4");

    const sortable = screen
      .getAllByTestId(/^sort-header-/)
      .map((header) => header.getAttribute("data-testid")?.replace("sort-header-", ""));

    expect(sortable.sort()).toEqual([
      "input_cost_per_token",
      "max_input_tokens",
      "max_output_tokens",
      "mode",
      "model_group",
      "output_cost_per_token",
      "providers",
      "rpm",
    ]);
    expect(screen.getByText("Health Status")).toBeInTheDocument();
    expect(screen.queryByTestId("sort-header-health_status")).not.toBeInTheDocument();
  });

  it("searches on the server and returns to the first page", async () => {
    const user = userEvent.setup();
    respondWith(DEFAULT_MODELS, 300);
    renderHub();
    await screen.findByText("gpt-4");

    await user.click(screen.getByTestId("pagination-next"));
    await waitFor(() => expect(lastModelQuery().page).toBe(2));

    await user.type(screen.getByPlaceholderText("Search model names..."), "claude");

    await waitFor(() => expect(lastModelQuery().q).toBe("claude"));
    expect(lastModelQuery().page).toBe(1);
  });

  it("filters by mode with the endpoint's in operator", async () => {
    const user = userEvent.setup();
    renderHub();
    await screen.findByText("gpt-4");

    await user.click(screen.getByPlaceholderText("Select modes"));
    await user.click(await screen.findByRole("option", { name: "embedding" }));

    await waitFor(() => expect(lastModelQuery()["filter[mode][in]"]).toBe("embedding"));
  });

  it("shows a decision model's usage example on /v1/systemone instead of chat completions", async () => {
    respondWith([model({ model_group: "jev-latest", providers: ["typesafe"], mode: "decisions" })]);
    renderHub();

    fireEvent.click(await screen.findByRole("row", { name: "Open model jev-latest" }));

    const example = (await screen.findByText(/\/v1\/systemone/)).closest("pre");
    expect(example).toHaveTextContent('"model": "jev-latest"');
    expect(example).not.toHaveTextContent("chat.completions");
  });

  it("shows a rerank model's usage example on /v1/rerank instead of chat completions", async () => {
    respondWith([model({ model_group: "example-reranker", providers: ["cohere"], mode: "rerank" })]);
    renderHub();

    fireEvent.click(await screen.findByRole("row", { name: "Open model example-reranker" }));

    const example = await screen.findByText(/\/v1\/rerank/);
    expect(example).toHaveTextContent('"model": "example-reranker"');
    expect(example).toHaveTextContent('"documents": [');
    expect(example).not.toHaveTextContent("chat.completions");
  });

  it("keeps the chat completions usage example for a chat model", async () => {
    renderHub();

    fireEvent.click(await screen.findByRole("row", { name: "Open model gpt-4" }));

    const example = (await screen.findByText(/chat\.completions\.create/)).closest("pre");
    expect(example).toHaveTextContent('model="gpt-4"');
  });

  it("shows each deployment's full pricing in the model details", async () => {
    respondWith([
      model({
        model_group: "gpt-4",
        input_cost_per_token: 2.5e-6,
        deployment_pricing: [
          {
            provider: "openai",
            costs: { input_cost_per_token: 2.5e-6, cache_read_input_token_cost_above_272k_tokens_priority: 1e-6 },
            tiered_pricing: [{ range: [0, 256_000], costs: { input_cost_per_token: 5e-8 } }],
          },
        ],
      }),
    ]);
    renderHub();

    fireEvent.click(await screen.findByRole("row", { name: "Open model gpt-4" }));

    const openai = await screen.findByRole("region", { name: "OpenAI pricing" });
    const aboveThreshold = within(openai).getByRole("rowgroup", { name: "Above 272K tokens" });
    expect(within(aboveThreshold).getByRole("row", { name: /Cache read/ })).toHaveTextContent(
      "Cache read / 1M tokens$1.00",
    );
    expect(within(openai).getByText("0–256K tokens: $0.05 input")).toBeInTheDocument();
    expect(within(screen.getByRole("dialog")).getByText("$2.5000")).toBeInTheDocument();
  });

  it("filters by several providers at once, and returns to the first page", async () => {
    const user = userEvent.setup();
    respondWith(DEFAULT_MODELS, 300);
    renderHub();
    await screen.findByText("gpt-4");

    await user.click(screen.getByTestId("pagination-next"));
    await waitFor(() => expect(lastModelQuery().page).toBe(2));

    await user.click(screen.getByPlaceholderText("Select providers"));
    await user.click(await screen.findByRole("option", { name: /anthropic/i }));
    await waitFor(() => expect(lastModelQuery()["filter[providers][in]"]).toBe("anthropic"));
    expect(lastModelQuery().page).toBe(1);

    await user.click(await screen.findByRole("option", { name: /openai/i }));

    await waitFor(() => expect(lastModelQuery()["filter[providers][in]"]).toBe("anthropic,openai"));
  });

  it("filters by feature, which the table could not do while it paged", async () => {
    const user = userEvent.setup();
    renderHub();
    await screen.findByText("gpt-4");

    await user.click(screen.getByPlaceholderText("Select features"));
    await user.click(await screen.findByRole("option", { name: "Vision" }));

    await waitFor(() => expect(lastModelQuery()["filter[features][in]"]).toBe("vision"));
  });

  it("offers the filter values the route reports, not the ones on the page", async () => {
    respondWith([model({ model_group: "gpt-4" })], 1);
    renderHub();
    await screen.findByText("gpt-4");

    await waitFor(() => expect(facetPaths()).toContain(`${MODEL_HUB_PATH}/providers`));
    expect(facetPaths()).toEqual(expect.arrayContaining([`${MODEL_HUB_PATH}/modes`, `${MODEL_HUB_PATH}/features`]));
  });

  it("displays health status correctly for models with health check information", async () => {
    respondWith([
      {
        ...MODEL_DEFAULTS,
        model_group: "gpt-4",
        health_status: "healthy",
        health_response_time: 150.5,
        health_checked_at: "2024-01-15T10:30:00Z",
      },
      {
        ...MODEL_DEFAULTS,
        model_group: "claude-3",
        providers: ["anthropic"],
        health_status: "unhealthy",
        health_response_time: 5000.0,
        health_checked_at: "2024-01-15T10:25:00Z",
      },
      model({ model_group: "gpt-3.5-turbo" }),
    ]);

    renderHub();

    await waitFor(() => {
      expect(screen.getByText("gpt-4")).toBeInTheDocument();
    });

    await waitFor(() => {
      const gpt4Row = screen.getByText("gpt-4").closest("tr");
      expect(gpt4Row).toBeInTheDocument();
      expect(within(gpt4Row as HTMLElement).getByText("healthy")).toBeInTheDocument();
    });

    await waitFor(() => {
      const claude3Row = screen.getByText("claude-3").closest("tr");
      expect(claude3Row).toBeInTheDocument();
      expect(within(claude3Row as HTMLElement).getByText("unhealthy")).toBeInTheDocument();
    });

    await waitFor(() => {
      const gpt35Row = screen.getByText("gpt-3.5-turbo").closest("tr");
      expect(gpt35Row).toBeInTheDocument();
      expect(within(gpt35Row as HTMLElement).getByText("Unknown")).toBeInTheDocument();
    });
  });

  it("lists a published pass-through endpoint under its display name and opens its route", async () => {
    respondWith([passThrough("Clinical NER", "/clinical-ner")]);
    renderHub();

    const row = await screen.findByRole("row", { name: /Clinical NER/ });
    expect(row).toHaveTextContent("passthrough");
    expect(row).toHaveTextContent("n/a");
    expect(row).not.toHaveTextContent("Free");

    fireEvent.click(row);

    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByText("/clinical-ner")).toBeInTheDocument();
    expect(
      within(dialog).getByText(/curl -X "POST" "https:\/\/backend.example.com\/clinical-ner"/),
    ).toBeInTheDocument();
    expect(within(dialog).queryByText("Token & Cost Information")).not.toBeInTheDocument();
  });

  it("quotes a hostile configured method in the usage example", async () => {
    respondWith([passThrough("Odd", "/odd", ['GET" ; touch /tmp/pwned ; "'])]);
    renderHub();

    fireEvent.click(await screen.findByRole("row", { name: "Open model Odd" }));

    const dialog = await screen.findByRole("dialog");
    expect(
      within(dialog).getByText(/curl -X "GET\\" ; touch \/tmp\/pwned ; \\"" "https:\/\/backend.example.com\/odd"/),
    ).toBeInTheDocument();
  });

  it("escapes shell characters in the pass-through route of the usage example", async () => {
    respondWith([passThrough("Tenant", "/tenant/$acct")]);
    renderHub();

    fireEvent.click(await screen.findByRole("row", { name: "Open model Tenant" }));

    const dialog = await screen.findByRole("dialog");
    expect(
      within(dialog).getByText(/curl -X "POST" "https:\/\/backend.example.com\/tenant\/\\\$acct"/),
    ).toBeInTheDocument();
  });

  it("writes the usage example with a method the pass-through route accepts", async () => {
    respondWith([passThrough("Catalog", "/catalog", ["GET"])]);
    renderHub();

    fireEvent.click(await screen.findByRole("row", { name: "Open model Catalog" }));

    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByText(/curl -X "GET" "https:\/\/backend.example.com\/catalog"/)).toBeInTheDocument();
    expect(within(dialog).queryByText(/-d '\{"input"/)).not.toBeInTheDocument();
  });

  it("shows no models when the search has no matches (LIT-5230 regression)", async () => {
    renderHub();
    expect(await screen.findByText("gpt-4")).toBeInTheDocument();

    respondWith([], 0);
    fireEvent.change(screen.getByPlaceholderText("Search model names..."), { target: { value: "zzzz" } });

    await waitFor(() => {
      expect(screen.queryByText("gpt-4")).not.toBeInTheDocument();
      expect(screen.queryByText("claude-3")).not.toBeInTheDocument();
      expect(screen.getByText("No matching models")).toBeInTheDocument();
    });
  });

  it("reports the proxy as unavailable when the model page fails to load", async () => {
    apiGetMock.mockRejectedValue(new Error("boom"));

    renderHub();

    expect(await screen.findByText(/Service unavailable/)).toBeInTheDocument();
  });

  it("keeps the page usable when the response carries no rows", async () => {
    respondWith([], 0);

    renderHub();

    await waitFor(() => {
      expect(screen.getByTestId("navbar")).toBeInTheDocument();
      expect(screen.getByText("Model Hub")).toBeInTheDocument();
      expect(screen.getByText("No models available")).toBeInTheDocument();
    });
  });

  it("guides embedded non-admin users to Home, Virtual Keys, Teams, and Playground when no public models exist", async () => {
    respondWith([], 0);

    renderHub({ isEmbedded: true, canOpenPlayground: true });

    await waitFor(() => {
      expect(modelCalls().length).toBeGreaterThan(0);
    });
    expect(await screen.findByText("No public models published yet")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Go to Home" })).toHaveAttribute("href", "/ui/home");
    expect(screen.getByRole("button", { name: "View Virtual Keys" })).toHaveAttribute("href", "/ui/api-keys");
    expect(screen.getByRole("button", { name: "View Teams" })).toHaveAttribute("href", "/ui/teams");
    expect(screen.getByRole("button", { name: "Try Playground" })).toHaveAttribute("href", "/ui/llm-playground");
  });

  it("hides the Playground link in the embedded empty state when playground access is disabled", async () => {
    respondWith([], 0);

    renderHub({ isEmbedded: true, canOpenPlayground: false });

    await waitFor(() => {
      expect(modelCalls().length).toBeGreaterThan(0);
    });
    expect(await screen.findByText("No public models published yet")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Go to Home" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Try Playground" })).not.toBeInTheDocument();
  });
});

describe("PublicModelHub chat variant", () => {
  it("should render published models without dashboard chrome or unrelated hub requests", async () => {
    const networkingModule = await import("./networking");
    renderHub({ isEmbedded: true, variant: "chat" });

    expect(await screen.findByRole("row", { name: "Open model gpt-4" })).toBeInTheDocument();
    expect(screen.getByRole("textbox", { name: "Search models" })).toBeInTheDocument();
    expect(screen.queryByTestId("navbar")).not.toBeInTheDocument();
    expect(screen.queryByRole("tablist")).not.toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: "Available Models" })).not.toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: "About" })).not.toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: "Useful Links" })).not.toBeInTheDocument();
    expect(screen.queryByText(/These are models, agents, and MCP servers/)).not.toBeInTheDocument();
    expect(networkingModule.getPublicModelHubInfo).not.toHaveBeenCalled();
    expect(networkingModule.agentHubPublicModelsCall).not.toHaveBeenCalled();
    expect(networkingModule.mcpHubPublicServersCall).not.toHaveBeenCalled();
    expect(networkingModule.skillHubPublicCall).not.toHaveBeenCalled();
  });

  it("should filter all published pages from the provider dropdown and clear the selection", async () => {
    const user = userEvent.setup();
    respondWith(DEFAULT_MODELS, 300);
    renderHub({ isEmbedded: true, variant: "chat" });
    const modelCell = within(await screen.findByRole("row", { name: "Open model gpt-4" })).getAllByRole("cell")[0];
    expect(within(modelCell).getByAltText("")).toBeInTheDocument();
    expect(modelCell).toHaveTextContent("OpenAI");
    expect(screen.getByRole("columnheader", { name: "Model" })).toBeInTheDocument();
    expect(screen.queryByRole("columnheader", { name: "Providers" })).not.toBeInTheDocument();
    expect(screen.queryByRole("columnheader", { name: "Tags" })).not.toBeInTheDocument();
    expect(screen.queryByRole("combobox", { name: "Select providers" })).not.toBeInTheDocument();
    await user.click(screen.getByTestId("pagination-next"));
    await waitFor(() => expect(lastModelQuery().page).toBe(2));

    await user.click(screen.getByRole("combobox", { name: "Provider", exact: true }));
    await user.click(await screen.findByRole("option", { name: "Anthropic", exact: true }));
    await waitFor(() => expect(lastModelQuery()["filter[providers][in]"]).toBe("anthropic"));
    expect(lastModelQuery().page).toBe(1);
    expect(screen.getByRole("combobox", { name: "Provider", exact: true })).toHaveTextContent("Anthropic");
    await user.click(screen.getByRole("combobox", { name: "Provider", exact: true }));
    await user.click(await screen.findByRole("option", { name: "OpenAI", exact: true }));
    await waitFor(() => expect(lastModelQuery()["filter[providers][in]"]).toBe("openai"));
    expect(screen.getByRole("combobox", { name: "Provider", exact: true })).toHaveTextContent("OpenAI");
    await user.click(screen.getByRole("combobox", { name: "Provider", exact: true }));
    await user.click(await screen.findByRole("option", { name: "All providers", exact: true }));
    await waitFor(() => expect(lastModelQuery()).not.toHaveProperty("filter[providers][in]"));
  });

  it("should preserve published model search and pagination in chat", async () => {
    const user = userEvent.setup();
    respondWith(DEFAULT_MODELS, 300);
    renderHub({ isEmbedded: true, variant: "chat" });
    await screen.findByRole("row", { name: "Open model gpt-4" });

    await user.type(screen.getByRole("textbox", { name: "Search models" }), "gpt");
    await waitFor(() => expect(lastModelQuery().q).toBe("gpt"));
    await user.click(screen.getByTestId("pagination-next"));
    await waitFor(() => expect(lastModelQuery().page).toBe(2));
    expect(lastModelQuery().q).toBe("gpt");
  });

  it("should retain costs and usage examples in a chat-themed model dialog", async () => {
    const user = userEvent.setup();
    respondWith([model({ model_group: "gpt-4", input_cost_per_token: 0.000001, output_cost_per_token: 0.000003 })]);
    renderHub({ isEmbedded: true, variant: "chat" });
    await user.click(await screen.findByRole("row", { name: "Open model gpt-4" }));

    const dialog = await screen.findByRole("dialog", { name: "gpt-4" });
    expect(dialog).toHaveClass("chat-theme", "chat-model-hub-dialog");
    expect(within(dialog).getByText("$1.0000")).toBeInTheDocument();
    expect(within(dialog).getByText("$3.0000")).toBeInTheDocument();
    expect(within(dialog).getByText("Usage Example")).toBeInTheDocument();
    expect(within(dialog).getByRole("button", { name: "Copy to clipboard" })).toBeInTheDocument();
    await user.click(within(dialog).getByRole("button", { name: /close/i }));
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
  });
});

const PUBLIC_SERVER_URL = "https://mcp.exa.ai/mcp";

const mockMcpServer: MCPServerData = {
  server_id: "server-1",
  name: "exa_test",
  server_name: "exa_test",
  url: PUBLIC_SERVER_URL,
  transport: "http",
  auth_type: "none",
  mcp_info: { server_name: "exa_test", description: "Fast, intelligent web search and web crawling" },
};

function PublicMcpTestTable({ data }: { data: MCPServerData[] }) {
  const columns = getPublicMCPHubColumns();
  const table = useReactTable({ data, columns, getCoreRowModel: getCoreRowModel() });

  return (
    <table>
      <thead>
        {table.getHeaderGroups().map((hg) => (
          <tr key={hg.id}>
            {hg.headers.map((h) => (
              <th key={h.id}>{flexRender(h.column.columnDef.header, h.getContext())}</th>
            ))}
          </tr>
        ))}
      </thead>
      <tbody>
        {table.getRowModel().rows.map((row) => (
          <tr key={row.id}>
            {row.getVisibleCells().map((cell) => (
              <td key={cell.id}>{flexRender(cell.column.columnDef.cell, cell.getContext())}</td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

describe("publicMCPHubColumns", () => {
  it("keeps the non-sensitive columns", () => {
    render(<PublicMcpTestTable data={[mockMcpServer]} />);
    expect(screen.getByText("Server Name")).toBeInTheDocument();
    expect(screen.getByText("Transport")).toBeInTheDocument();
    expect(screen.getByText("Auth Type")).toBeInTheDocument();
  });

  it("does not expose a URL column header", () => {
    render(<PublicMcpTestTable data={[mockMcpServer]} />);
    expect(screen.queryByText("URL")).not.toBeInTheDocument();
    const columns = getPublicMCPHubColumns();
    expect(columns.some((c) => c.header === "URL" || c.meta?.title === "URL")).toBe(false);
  });

  it("does not render the server url anywhere in the table", () => {
    render(<PublicMcpTestTable data={[mockMcpServer]} />);
    expect(screen.queryByText(PUBLIC_SERVER_URL)).not.toBeInTheDocument();
  });
});

describe("public hub MCP details modal", () => {
  it("uses the alias in the accessible label when the server name is empty", async () => {
    const networkingModule = await import("./networking");
    const serverWithoutName = {
      ...mockMcpServer,
      server_id: "server-fallback-id",
      server_name: "",
      alias: "server-fallback-alias",
    };
    vi.mocked(networkingModule.mcpHubPublicServersCall).mockResolvedValueOnce([serverWithoutName]);

    renderHub();

    await userEvent.click(await screen.findByRole("tab", { name: /MCP Hub/i }));
    expect(await screen.findByRole("row", { name: "Open MCP server server-fallback-alias" })).toBeInTheDocument();
  });

  it("does not show the upstream url when a server is opened", async () => {
    const user = userEvent.setup();
    const networkingModule = await import("./networking");
    vi.mocked(networkingModule.mcpHubPublicServersCall).mockResolvedValue([mockMcpServer]);

    renderHub();

    await user.click(await screen.findByRole("tab", { name: /MCP Hub/i }));
    const row = await screen.findByRole("row", { name: "Open MCP server exa_test" });
    await user.click(within(row).getByText("exa_test"));

    // "Server Overview" only exists inside the opened MCP details modal,
    // so finding it proves the modal rendered and the url assertion is not vacuous.
    await screen.findByText("Server Overview");
    expect(screen.queryByText(PUBLIC_SERVER_URL)).not.toBeInTheDocument();
  });

  it("opens MCP server details when Enter is pressed on the focused row", async () => {
    const user = userEvent.setup();
    const networkingModule = await import("./networking");
    vi.mocked(networkingModule.mcpHubPublicServersCall).mockResolvedValueOnce([mockMcpServer]);

    renderHub();

    await user.click(await screen.findByRole("tab", { name: /MCP Hub/i }));
    const row = await screen.findByRole("row", { name: "Open MCP server exa_test" });
    row.focus();
    expect(row).toHaveFocus();
    await user.keyboard("{Enter}");

    expect(await screen.findByText("Server Overview")).toBeInTheDocument();
  });

  it("uses the backend URL in displayed and copied MCP examples", async () => {
    const networkingModule = await import("./networking");
    vi.mocked(networkingModule.mcpHubPublicServersCall).mockResolvedValue([mockMcpServer]);

    const user = userEvent.setup();
    const clipboardWriteText = vi.spyOn(navigator.clipboard, "writeText").mockResolvedValue(undefined);
    renderHub();

    await user.click(await screen.findByRole("tab", { name: /MCP Hub/i }));
    await user.click(await screen.findByRole("row", { name: "Open MCP server exa_test" }));
    await screen.findByText("Server Overview");

    expect(screen.getByText(/https:\/\/backend\.example\.com\/exa_test\/mcp/)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Copy to clipboard" }));

    expect(clipboardWriteText).toHaveBeenCalledWith(
      expect.stringContaining('"url": "https://backend.example.com/exa_test/mcp"'),
    );
    const copiedSnippet = clipboardWriteText.mock.calls[0]?.[0] as string;
    expect(copiedSnippet).not.toContain("https://gateway.example.com");
    clipboardWriteText.mockRestore();
  });

  it("closes the server details modal from its close control", async () => {
    const user = userEvent.setup();
    const networkingModule = await import("./networking");
    vi.mocked(networkingModule.mcpHubPublicServersCall).mockResolvedValue([mockMcpServer]);

    renderHub();

    await user.click(await screen.findByRole("tab", { name: /MCP Hub/i }));
    const row = await screen.findByRole("row", { name: "Open MCP server exa_test" });
    await user.click(within(row).getByText("exa_test"));
    await screen.findByText("Server Overview");

    fireEvent.click(screen.getByRole("button", { name: /close/i }));

    await waitFor(() => expect(screen.queryByText("Server Overview")).not.toBeInTheDocument());
  });
});
