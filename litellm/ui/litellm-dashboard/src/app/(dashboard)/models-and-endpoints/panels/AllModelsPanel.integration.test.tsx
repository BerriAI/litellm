import { act, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import { jsonResponse, renderWithProviders, testQueryClient } from "../../../../../tests/test-utils";
import AllModelsPanel from "./AllModelsPanel";

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: () => ({ accessToken: "test-token", userId: "admin", userRole: "Admin" }),
}));

const row = (id: string, model_name: string, access_group: string | number, model = "openai/test-model") => ({
  model_name,
  model_info: { id, access_groups: [access_group] },
  litellm_params: { model },
});

const catalog = [
  ...Array.from({ length: 1002 }, (_, index) =>
    index >= 1000 ? row(String(index), "late-model", "late-group") : row(String(index), "early-model", "early-group"),
  ),
  row("router", "router-model", "router-group", "auto_router/test-router"),
  row("reserved-wildcard", "wildcard", "all"),
  row("reserved-all", "all", "all"),
  row("padded", " padded-model ", " padded-group "),
  row("numeric", "numeric-group-model", 7),
];

function fetchCatalog(input: RequestInfo | URL) {
  const url = new URL(input instanceof Request ? input.url : String(input), "http://localhost");
  if (url.pathname !== "/v2/model/info") return Promise.resolve(jsonResponse([]));
  const page = Number(url.searchParams.get("page"));
  const size = Number(url.searchParams.get("size"));
  const model = url.searchParams.get("model");
  const group = url.searchParams.get("access_group");
  const excludeAutoRouters = url.searchParams.get("exclude_auto_routers") === "true";
  const rows = catalog
    .filter((deployment) => !excludeAutoRouters || !deployment.litellm_params.model.startsWith("auto_router/"))
    .filter((deployment) => !model || deployment.model_name === model)
    .filter((deployment) => !group || deployment.model_info.access_groups.includes(group));
  const response = {
    data: rows.slice((page - 1) * size, page * size),
    current_page: page,
    size,
    total_pages: Math.ceil(rows.length / size),
    total_count: rows.length,
  };
  return Promise.resolve(jsonResponse(response));
}

afterEach(() => {
  vi.unstubAllGlobals();
  testQueryClient.clear();
});

it.each([
  ["Public Model Name", "late-model"],
  ["Model Access Group", "late-group"],
])("filters by a %s found only on a later catalog page", async (field, choice) => {
  vi.stubGlobal("fetch", fetchCatalog);
  const user = userEvent.setup();
  renderWithProviders(<AllModelsPanel />);
  await screen.findAllByText("early-model");
  expect(screen.queryByText("late-model")).not.toBeInTheDocument();
  await user.click(screen.getByTestId("datatable-filters-trigger"));
  await user.click(await screen.findByPlaceholderText(`Filter by ${field}`));
  await user.click(await screen.findByRole("option", { name: choice }));
  await user.click(screen.getByTestId("filter-drawer-apply"));
  expect(await within(screen.getByRole("table")).findAllByText("late-model")).toHaveLength(2);
});

it.each([
  ["Public Model Name", "padded-model"],
  ["Model Access Group", "padded-group"],
])("filters by a %s whose stored spelling has surrounding spaces", async (field, choice) => {
  vi.stubGlobal("fetch", fetchCatalog);
  const user = userEvent.setup();
  renderWithProviders(<AllModelsPanel />);
  await screen.findAllByText("early-model");
  await user.click(screen.getByTestId("datatable-filters-trigger"));
  await user.click(await screen.findByPlaceholderText(`Filter by ${field}`));
  await user.click(await screen.findByRole("option", { name: choice }));
  await user.click(screen.getByTestId("filter-drawer-apply"));
  expect(await within(screen.getByRole("table")).findAllByText("padded-model")).toHaveLength(1);
});

it.each([
  [{ model_group: "late-model " }, "late-model", 2],
  [{ access_group: "late-group " }, "late-model", 2],
  [{ model_group: " padded-model " }, "padded-model", 1],
  [{ access_group: " padded-group " }, "padded-model", 1],
])("opens a link carrying %o on the deployments it names", async (searchParams, modelName, deployments) => {
  vi.stubGlobal("fetch", fetchCatalog);
  renderWithProviders(<AllModelsPanel />, { searchParams });
  expect(await within(screen.getByRole("table")).findAllByText(modelName)).toHaveLength(deployments);
});

it.each([
  ["Public Model Name", "late-model", ["router-model", "wildcard", "all"]],
  ["Model Access Group", "late-group", ["router-group", "all"]],
])("offers no %s choice that cannot select its own deployments", async (field, loadedChoice, unselectable) => {
  vi.stubGlobal("fetch", fetchCatalog);
  const user = userEvent.setup();
  renderWithProviders(<AllModelsPanel />);
  await user.click(await screen.findByTestId("datatable-filters-trigger"));
  await user.click(await screen.findByPlaceholderText(`Filter by ${field}`));
  await screen.findByRole("option", { name: loadedChoice });
  const offered = screen.getAllByRole("option").map((option) => option.textContent);
  expect(offered.filter((label) => unselectable.includes(label ?? ""))).toEqual([]);
});

it("searches Model Access Group choices when a deployment stores a group that is not text", async () => {
  vi.stubGlobal("fetch", fetchCatalog);
  const user = userEvent.setup();
  renderWithProviders(<AllModelsPanel />);
  await user.click(await screen.findByTestId("datatable-filters-trigger"));
  const picker = await screen.findByPlaceholderText("Filter by Model Access Group");
  await user.click(picker);
  await screen.findByRole("option", { name: "late-group" });
  await user.clear(picker);
  await user.keyboard("late");
  expect(await screen.findByRole("option", { name: "late-group" })).toBeInTheDocument();
  expect(screen.queryByRole("option", { name: "early-group" })).not.toBeInTheDocument();
});

it.each(["empty", "warm"])(
  "uses the latest first-page choices after a catalog failure with a %s cache",
  async (cache) => {
    const unavailablePage = (input: RequestInfo | URL) => {
      const url = new URL(input instanceof Request ? input.url : String(input), "http://localhost");
      if (url.pathname !== "/v2/model/info") return fetchCatalog(input);
      if (Number(url.searchParams.get("page")) > 1)
        return Promise.resolve(jsonResponse({ error: "Page unavailable" }, 503));
      const updated = { ...catalog[0], model_info: { id: "updated", access_groups: ["updated-group"] } };
      const page = { data: [updated], current_page: 1, size: 1, total_pages: 2, total_count: 2 };
      return Promise.resolve(jsonResponse(page));
    };
    vi.stubGlobal("fetch", cache === "warm" ? fetchCatalog : unavailablePage);
    const user = userEvent.setup();
    renderWithProviders(<AllModelsPanel />);
    if (cache === "warm") {
      await user.click(await screen.findByTestId("datatable-filters-trigger"));
      await user.click(await screen.findByPlaceholderText("Filter by Model Access Group"));
      expect(await screen.findByRole("option", { name: "late-group" })).toBeInTheDocument();
      vi.stubGlobal("fetch", unavailablePage);
      await act(() => testQueryClient.invalidateQueries());
    } else {
      await user.click(screen.getByTestId("datatable-filters-trigger"));
      await user.click(await screen.findByPlaceholderText("Filter by Model Access Group"));
    }
    expect(await screen.findByRole("option", { name: "updated-group" })).toBeInTheDocument();
  },
);
