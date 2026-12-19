import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import React from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import AppliedBudgetsTable from "./AppliedBudgetsTable";

const { getMock } = vi.hoisted(() => ({ getMock: vi.fn() }));

vi.mock("@/components/networking", () => ({
  apiClient: { get: getMock },
  getProxyBaseUrl: () => "",
}));

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: () => ({ accessToken: "test-token", userRole: "Admin", userId: "u1" }),
}));

const LIST_PATH = "/management/v1/applied-budgets";

const row = (overrides: Record<string, unknown>) => ({
  entity_name: null,
  parent_id: null,
  budget_id: null,
  spend: 0,
  max_budget: null,
  tpm_limit: null,
  rpm_limit: null,
  budget_duration: null,
  budget_reset_at: null,
  ...overrides,
});

const CUSTOMER = {
  entity_type: "customer",
  entity_id: "acme",
  entity_name: "Acme",
  budget_id: "free-tier",
  max_budget: 5,
} as const;
const KEY = { entity_type: "key", entity_id: "hashed-key", entity_name: "ci-key", max_budget: 40, spend: 10 } as const;
const TEAM_MEMBER = {
  entity_type: "team_member",
  entity_id: "jo:platform",
  entity_name: "jo",
  parent_id: "platform",
  budget_id: "member",
} as const;

const ROWS = [row(CUSTOMER), row(KEY), row(TEAM_MEMBER)];

type Query = Record<string, string | number>;
const listQueries = (): Query[] =>
  getMock.mock.calls.filter((call) => call[0] === LIST_PATH).map((call) => (call[1] as { query: Query }).query);

const renderTable = () => {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false, gcTime: 0 } } });
  return render(
    <QueryClientProvider client={client}>
      <AppliedBudgetsTable />
    </QueryClientProvider>,
  );
};

describe("AppliedBudgetsTable", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    getMock.mockImplementation((path: string) =>
      Promise.resolve(
        path === LIST_PATH
          ? { data: ROWS, meta: { total_count: 3, page: 1, page_size: 50, total_pages: 1 } }
          : { counts: { key: 12, customer: 7, team_member: 1 } },
      ),
    );
  });

  it("shows each entity with its type and the template it uses", async () => {
    renderTable();

    const customer = (await screen.findByText("Acme")).closest("tr")!;
    expect(within(customer).getByText("Customer")).toBeInTheDocument();
    expect(within(customer).getByText("free-tier")).toBeInTheDocument();
    expect(within(customer).getByText("of $5.00")).toBeInTheDocument();
  });

  it("marks a key whose limit is set on the key itself as custom", async () => {
    renderTable();

    const key = (await screen.findByText("ci-key")).closest("tr")!;
    expect(within(key).getByText("Custom (set on the key)")).toBeInTheDocument();
  });

  it("names the team a member budget belongs to", async () => {
    renderTable();

    expect(await screen.findByText("in team platform")).toBeInTheDocument();
  });

  it("shows a count on every type and their sum on All", async () => {
    renderTable();

    expect(await screen.findByRole("button", { name: /^Keys\s*12$/ })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /^Customers\s*7$/ })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /^Tags\s*0$/ })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /^All\s*20$/ })).toBeInTheDocument();
  });

  it("asks the server for one type when its filter is picked, and for all when All is picked again", async () => {
    const user = userEvent.setup();
    renderTable();
    await screen.findByText("Acme");
    expect(listQueries()[0]).toEqual({ page: 1, page_size: 50 });

    await user.click(screen.getByRole("button", { name: /^Customers/ }));
    await waitFor(() =>
      expect(listQueries().at(-1)).toEqual({ page: 1, page_size: 50, "filter[entity_type][in]": "customer" }),
    );

    await user.click(screen.getByRole("button", { name: /^All/ }));
    await waitFor(() => expect(listQueries().at(-1)).toEqual({ page: 1, page_size: 50 }));
  });
});
