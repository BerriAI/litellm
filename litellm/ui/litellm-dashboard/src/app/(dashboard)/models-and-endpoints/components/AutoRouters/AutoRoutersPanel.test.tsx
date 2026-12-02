import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";

import { AUTO_ROUTER_CREATE_POLL_MS } from "@/app/(dashboard)/hooks/models/useModels";
import { act, fireEvent, renderWithProviders, screen, testQueryClient, waitFor } from "@/../tests/test-utils";

import { AUTO_ROUTER_CREATE_WAIT_MS, AutoRoutersPanel } from "./AutoRoutersPanel";

const { modelInfoCall, modelDeleteCall } = vi.hoisted(() => ({
  modelInfoCall: vi.fn(),
  modelDeleteCall: vi.fn().mockResolvedValue({}),
}));

vi.mock("@/components/networking", () => ({
  modelInfoCall,
  modelDeleteCall,
  modelHubCall: vi.fn(),
  modelAvailableCall: vi.fn().mockResolvedValue({ data: [] }),
}));

vi.mock("@/components/llm_calls/fetch_models", () => ({
  fetchAvailableModels: vi.fn().mockResolvedValue([]),
}));

const { openModel } = vi.hoisted(() => ({ openModel: vi.fn() }));

vi.mock("@/app/(dashboard)/models-and-endpoints/detailNavigation", () => ({
  useModelDetailRouting: () => ({ openModel, modelId: null, teamId: null, openTeam: vi.fn(), close: vi.fn() }),
}));

vi.mock("@/components/edit_auto_router/edit_auto_router_modal", () => ({
  __esModule: true,
  default: ({ modelData }: { modelData: { model_name?: string; model_info?: { id?: string } } }) => (
    <div data-testid="edit-auto-router-modal">
      edit:{modelData.model_name}:{modelData.model_info?.id}
    </div>
  ),
}));

const createResult = vi.hoisted(() => ({ modelId: "auto-new" as string | null }));

vi.mock("@/components/add_model/add_auto_router_tab", () => ({
  __esModule: true,
  default: ({ handleOk }: { handleOk: (createdModelId: string | null) => void }) => (
    <button type="button" onClick={() => handleOk(createResult.modelId)}>
      Submit auto router
    </button>
  ),
}));

// A realistic /v2/model/info page: two auto-routers among ordinary deployments. The panel must
// render exactly the auto_router/* rows; a view that renders page.data unfiltered passes a
// "renders a table" assertion but fails this one.
const DEPLOYMENTS = [
  {
    // DB-created adaptive router: no editor for its shape, but it must stay deletable, since
    // auto-routers are excluded from Models + Endpoints and this tab is the only delete path.
    model_name: "adaptive-router",
    litellm_params: { model: "auto_router/adaptive_router" },
    model_info: { id: "auto-3", db_model: true },
  },
  {
    // config.yaml row: the API refuses both update and delete, so neither control may appear.
    model_name: "config-router",
    litellm_params: {
      model: "auto_router/complexity_router",
      complexity_router_config: { tiers: {}, classifier_type: "llm" },
    },
    model_info: { id: "auto-4", db_model: false },
  },
  {
    model_name: "gpt-4o-mini",
    litellm_params: { model: "openai/gpt-4o-mini" },
    model_info: { id: "plain-1" },
  },
  {
    model_name: "tri-tier-router",
    litellm_params: {
      model: "auto_router/complexity_router",
      complexity_router_config: { tiers: { SIMPLE: ["gpt-4o-mini"] }, classifier_type: "heuristic" },
      complexity_router_default_model: "gpt-4o-mini",
    },
    model_info: { id: "auto-1", db_model: true, created_at: "2026-07-28T21:40:09.900000+00:00" },
  },
  {
    model_name: "anthropic-opus-4-6",
    litellm_params: { model: "anthropic/claude-opus-4-6" },
    model_info: { id: "plain-2" },
  },
  {
    model_name: "support-router",
    litellm_params: {
      model: "auto_router/support-router",
      auto_router_config: JSON.stringify({ routes: [{ name: "gpt-4o-mini" }] }),
      auto_router_default_model: "gpt-4o-mini",
    },
    model_info: { id: "auto-2", db_model: true, created_at: "2026-07-27T10:00:00.000000+00:00" },
  },
];

const CREATED_ROUTER = {
  model_name: "new-heuristic-router",
  litellm_params: {
    model: "auto_router/complexity_router",
    complexity_router_config: { tiers: {}, classifier_type: "heuristic" },
  },
  model_info: { id: "auto-new", db_model: true, created_at: "2026-08-01T00:00:00.000000+00:00" },
};

const pageOf = <T,>(data: T[]) => ({
  data,
  total_count: data.length,
  current_page: 1,
  total_pages: 1,
  size: 1000,
});

const mockDeploymentsPage = () => {
  modelInfoCall.mockResolvedValue(pageOf(DEPLOYMENTS));
};

// Oldest-first, as the proxy returns them, and two more than the ten-row first page holds.
const BULK_ROUTER_NAMES = [
  "router-01-oldest",
  ...Array.from({ length: 10 }, (_, i) => `router-${i + 2}`),
  "router-12-newest",
];

const A_FULL_PAGE_AND_TWO_MORE = Array.from({ length: 12 }, (_, index) => ({
  model_name: BULK_ROUTER_NAMES[index],
  litellm_params: {
    model: "auto_router/complexity_router",
    complexity_router_config: { tiers: {}, classifier_type: "heuristic" },
  },
  model_info: {
    id: `bulk-${index + 1}`,
    db_model: true,
    created_at: `2026-08-${String(index + 1).padStart(2, "0")}T00:00:00.000000+00:00`,
  },
}));

/** Row order as rendered, header row dropped. */
const routerNamesInOrder = () =>
  screen
    .getAllByRole("row")
    .slice(1)
    .map((row) => row.querySelector("span.text-sm.font-medium")?.textContent ?? "");

const renderPanel = (canModify = true) =>
  renderWithProviders(
    <AutoRoutersPanel
      accessToken="token"
      userRole="Admin"
      userID="u-admin"
      isViewOnly={false}
      teams={null}
      createScope={canModify ? "unscoped-ok" : "forbidden"}
    />,
  );

describe("AutoRoutersPanel", () => {
  beforeEach(() => {
    // The shared test client caches with staleTime: Infinity and refetchOnMount: false, so
    // without this every test after the first reads the previous test's deployment page.
    testQueryClient.clear();
    modelInfoCall.mockReset();
    modelDeleteCall.mockClear();
    openModel.mockClear();
    createResult.modelId = "auto-new";
    mockDeploymentsPage();
  });

  it("lists only auto_router deployments, not every model on the proxy", async () => {
    renderPanel();

    expect(await screen.findByText("tri-tier-router")).toBeInTheDocument();
    expect(await screen.findByText("support-router")).toBeInTheDocument();
    expect(screen.queryByText("gpt-4o-mini", { selector: "span.text-sm.font-medium" })).not.toBeInTheDocument();
    expect(screen.queryByText("anthropic-opus-4-6", { selector: "span.text-sm.font-medium" })).not.toBeInTheDocument();
  });

  it("labels Type by classifier rather than by router family", async () => {
    renderPanel();

    expect(await screen.findByText("Heuristic")).toBeInTheDocument();
    expect(await screen.findByText("Semantic")).toBeInTheDocument();
  });

  // Reuses the models-page drill-in, so an auto router opens the full ModelInfoView with
  // Model Settings and Edit Settings, not a parallel detail view that reimplements part of it.
  it("opens the shared model detail view on row click", async () => {
    const user = userEvent.setup();
    renderPanel();

    await user.click(await screen.findByRole("button", { name: "support-router" }));

    expect(openModel).toHaveBeenCalledWith("auto-2");
  });

  it("opens the create form in a dialog and refetches the list after a create", async () => {
    const user = userEvent.setup();
    renderPanel();

    await screen.findByText("tri-tier-router");
    const callsBeforeCreate = modelInfoCall.mock.calls.length;

    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Add Auto Router" }));

    // A dialog, not a full-panel swap: the list stays mounted behind it.
    const dialog = await screen.findByRole("dialog");
    expect(dialog).toHaveTextContent("Add Auto Router");
    expect(screen.getByText("tri-tier-router")).toBeInTheDocument();

    await user.click(await screen.findByRole("button", { name: "Submit auto router" }));

    // Back on the list, and the deployment query was invalidated so a new router shows up
    // without a manual page reload.
    expect(await screen.findByText("tri-tier-router")).toBeInTheDocument();
    await waitFor(() => expect(modelInfoCall.mock.calls.length).toBeGreaterThan(callsBeforeCreate));
  });

  // The page decides who may write (proxy admin or team admin); the panel just has to make
  // every write affordance absent when told no, rather than let a submit 403 later. Reading
  // stays open: a read-only caller can still drill into the detail view.
  it("shows the list but no write affordances when canModify is false", async () => {
    renderPanel(false);

    expect(await screen.findByText("tri-tier-router")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Add Auto Router" })).not.toBeInTheDocument();
    expect(screen.queryByTestId("auto-router-actions-auto-1")).not.toBeInTheDocument();
    // Still navigable, because opening the detail view is a read.
    expect(screen.getByRole("button", { name: "tri-tier-router" })).toBeInTheDocument();
  });

  // Auto-routers are hidden from Models + Endpoints, which used to be the only route to the
  // delete action, so this tab is now the only place an auto router can be removed.
  it("deletes the chosen router by its model id and refetches", async () => {
    const user = userEvent.setup();
    renderPanel();

    await screen.findByText("support-router");
    const callsBeforeDelete = modelInfoCall.mock.calls.length;

    await user.click(screen.getByTestId("auto-router-actions-auto-2"));
    await user.click(await screen.findByTestId("auto-router-action-delete"));
    await user.click(await screen.findByRole("button", { name: /^delete$/i }));

    await waitFor(() => expect(modelDeleteCall).toHaveBeenCalledWith("token", "auto-2"));
    await waitFor(() => expect(modelInfoCall.mock.calls.length).toBeGreaterThan(callsBeforeDelete));
  });

  it("does not delete when the confirmation is dismissed", async () => {
    const user = userEvent.setup();
    renderPanel();

    await screen.findByText("support-router");

    await user.click(screen.getByTestId("auto-router-actions-auto-2"));
    await user.click(await screen.findByTestId("auto-router-action-delete"));
    await user.click(await screen.findByRole("button", { name: /cancel/i }));

    expect(modelDeleteCall).not.toHaveBeenCalled();
  });

  it("gives a read-only caller no delete affordance", async () => {
    renderPanel(false);

    await screen.findByText("support-router");
    expect(screen.queryByTestId("auto-router-actions-auto-2")).not.toBeInTheDocument();
  });

  it("renders an empty state when the proxy has models but no auto routers", async () => {
    modelInfoCall.mockResolvedValue(
      pageOf(DEPLOYMENTS.filter((d) => !d.litellm_params.model.startsWith("auto_router/"))),
    );

    renderPanel();

    expect(await screen.findByText("No auto routers yet")).toBeInTheDocument();
  });

  it("keeps delete available on a DB-created adaptive router that has no editor", async () => {
    const user = userEvent.setup();
    renderPanel();

    await screen.findByText("adaptive-router");
    await user.click(screen.getByTestId("auto-router-actions-auto-3"));
    await user.click(await screen.findByTestId("auto-router-action-delete"));
    await user.click(await screen.findByRole("button", { name: /^delete$/i }));

    await waitFor(() => expect(modelDeleteCall).toHaveBeenCalledWith("token", "auto-3"));
  });

  it("offers no delete on a config-defined router, which the API would refuse", async () => {
    renderPanel();

    await screen.findByText("config-router");
    expect(screen.queryByTestId("auto-router-actions-auto-4")).not.toBeInTheDocument();
  });

  // /v2/model/info returns an unordered model_list, and created_at is absent on config routers
  // and on non-enterprise proxies, so both halves of the order have to be pinned here.
  it("orders newest first, then the undated routers by name", async () => {
    renderPanel();

    await screen.findByText("tri-tier-router");

    expect(routerNamesInOrder()).toEqual([
      "tri-tier-router", // 2026-07-28
      "support-router", // 2026-07-27
      "adaptive-router", // undated, sorts after every dated row, then by name
      "config-router",
    ]);
  });

  // The reported bug: the newest router was rendered last, so it landed on page 2 and read
  // as never created.
  it("puts a just-created router on the first page of a list longer than one page", async () => {
    modelInfoCall.mockResolvedValue(pageOf(A_FULL_PAGE_AND_TWO_MORE));

    renderPanel();

    expect(await screen.findByRole("button", { name: "router-12-newest" })).toBeInTheDocument();
    // Page one holds the ten newest, so the two oldest are the ones pushed off it.
    expect(screen.queryByRole("button", { name: "router-01-oldest" })).not.toBeInTheDocument();
    expect(routerNamesInOrder()[0]).toBe("router-12-newest");
  });

  // With two or more proxy workers, the refetch right after a create can land on a worker that
  // has not reloaded the new DB row yet. The list has to keep asking until the router is there.
  describe("after a create on a multi-worker proxy", () => {
    afterEach(() => {
      vi.useRealTimers();
    });

    const submitCreate = async () => {
      const user = userEvent.setup();
      const view = renderPanel();
      await screen.findByText("tri-tier-router");
      await user.click(screen.getByRole("button", { name: "Add Auto Router" }));
      const submit = await screen.findByRole("button", { name: "Submit auto router" });
      vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout", "setInterval", "clearInterval"] });
      const callsBeforeCreate = modelInfoCall.mock.calls.length;
      fireEvent.click(submit);
      await act(() => vi.advanceTimersByTimeAsync(0));
      return { view, callsBeforeCreate };
    };

    const advance = (ms: number) => act(() => vi.advanceTimersByTimeAsync(ms));

    it("shows the new router once a later refetch reaches a worker that lists it", async () => {
      // Initial load, the refetch right after the create, and the first poll all hit stale workers.
      modelInfoCall
        .mockResolvedValueOnce(pageOf(DEPLOYMENTS))
        .mockResolvedValueOnce(pageOf(DEPLOYMENTS))
        .mockResolvedValueOnce(pageOf(DEPLOYMENTS))
        .mockResolvedValue(pageOf([...DEPLOYMENTS, CREATED_ROUTER]));

      await submitCreate();
      expect(screen.queryByRole("button", { name: "new-heuristic-router" })).not.toBeInTheDocument();

      await advance(AUTO_ROUTER_CREATE_POLL_MS);
      expect(screen.queryByRole("button", { name: "new-heuristic-router" })).not.toBeInTheDocument();

      await advance(AUTO_ROUTER_CREATE_POLL_MS);
      expect(screen.getByRole("button", { name: "new-heuristic-router" })).toBeInTheDocument();
      expect(routerNamesInOrder()[0]).toBe("new-heuristic-router");

      const callsOnceListed = modelInfoCall.mock.calls.length;
      await advance(AUTO_ROUTER_CREATE_WAIT_MS);
      expect(modelInfoCall).toHaveBeenCalledTimes(callsOnceListed);
    });

    it("gives up after the wait when the router never appears", async () => {
      const { callsBeforeCreate } = await submitCreate();

      await advance(AUTO_ROUTER_CREATE_WAIT_MS);
      const callsAtGiveUp = modelInfoCall.mock.calls.length;
      expect(callsAtGiveUp).toBeGreaterThan(callsBeforeCreate + 1);

      await advance(AUTO_ROUTER_CREATE_WAIT_MS);
      expect(modelInfoCall).toHaveBeenCalledTimes(callsAtGiveUp);
      expect(screen.getByText("tri-tier-router")).toBeInTheDocument();
    });

    it("refetches once and does not poll when the create response carries no model id", async () => {
      createResult.modelId = null;

      const { callsBeforeCreate } = await submitCreate();
      await advance(AUTO_ROUTER_CREATE_WAIT_MS);

      expect(modelInfoCall).toHaveBeenCalledTimes(callsBeforeCreate + 1);
    });

    it("stops refetching when the panel unmounts", async () => {
      const { view } = await submitCreate();
      const callsAtUnmount = modelInfoCall.mock.calls.length;

      view.unmount();
      await advance(AUTO_ROUTER_CREATE_WAIT_MS);

      expect(modelInfoCall).toHaveBeenCalledTimes(callsAtUnmount);
    });
  });
});
