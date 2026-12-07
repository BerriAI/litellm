import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import { jsonResponse, renderWithProviders, testQueryClient } from "../../../../../tests/test-utils";
import AllModelsPanel from "./AllModelsPanel";

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: () => ({ accessToken: "test-token", userId: "admin", userRole: "Admin" }),
}));

const catalog = Array.from({ length: 1002 }, (_, index) => ({
  model_name: index >= 1000 ? "late-model" : "early-model",
  model_info: { id: String(index), access_groups: [index >= 1000 ? "late-group" : "early-group"] },
  litellm_params: { model: "openai/test-model" },
}));

function fetchCatalog(input: RequestInfo | URL) {
  const url = new URL(input instanceof Request ? input.url : String(input), "http://localhost");
  if (url.pathname !== "/v2/model/info") return Promise.resolve(jsonResponse([]));
  const page = Number(url.searchParams.get("page"));
  const size = Number(url.searchParams.get("size"));
  const model = url.searchParams.get("model");
  const group = url.searchParams.get("access_group");
  const rows = catalog
    .filter((row) => !model || row.model_name === model)
    .filter((row) => !group || row.model_info.access_groups.includes(group));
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

it("keeps first-page choices when a later catalog page fails", async () => {
  vi.stubGlobal("fetch", (input: RequestInfo | URL) => {
    const url = new URL(input instanceof Request ? input.url : String(input), "http://localhost");
    if (url.pathname === "/v2/model/info" && Number(url.searchParams.get("page")) > 1) {
      return Promise.resolve(jsonResponse({ error: "Page unavailable" }, 503));
    }
    return fetchCatalog(input);
  });
  const user = userEvent.setup();
  renderWithProviders(<AllModelsPanel />);
  await screen.findAllByText("early-model");
  await user.click(screen.getByTestId("datatable-filters-trigger"));
  await user.click(await screen.findByPlaceholderText("Filter by Model Access Group"));
  expect(await screen.findByRole("option", { name: "early-group" })).toBeInTheDocument();
});
