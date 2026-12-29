import { fireEvent, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { UrlUpdateEvent } from "nuqs/adapters/testing";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { renderWithProviders, testQueryClient } from "@/../tests/test-utils";

const { GET, PUT, DELETE, userRole } = vi.hoisted(() => ({
  GET: vi.fn(),
  PUT: vi.fn(),
  DELETE: vi.fn(),
  userRole: { current: "Admin" },
}));
vi.mock("@/lib/http/api", () => ({ fetchClient: { GET, PUT, DELETE } }));

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: () => ({ accessToken: "test-token", userRole: userRole.current }),
}));

import AccessGroupBudgetsPanel from "./AccessGroupBudgetsPanel";

const BUDGETED_GROUP = {
  access_group: "premium",
  model_names: ["premium-nano"],
  deployment_count: 1,
  spend: 1.25,
  budget: {
    budget_id: "budget-1",
    max_budget: 2.5,
    soft_budget: null,
    budget_duration: "30d",
    budget_reset_at: null,
  },
};

const FREE_GROUP = {
  access_group: "shared",
  model_names: ["shared-nano"],
  deployment_count: 2,
  spend: 0,
  budget: null,
};

const onUrlUpdate = vi.fn<(event: UrlUpdateEvent) => void>();

const lastUrlUpdate = () => {
  const event = onUrlUpdate.mock.lastCall?.[0];
  return { url: event?.queryString, history: event?.options.history };
};

const renderPanel = (searchParams = "") =>
  renderWithProviders(<AccessGroupBudgetsPanel />, { searchParams, onUrlUpdate });

const USAGE_TITLE = 'Teams and keys with "premium"';

const openActions = async (accessGroup: string) => {
  await userEvent.click(await screen.findByTestId(`access-group-actions-${accessGroup}`));
};

describe("AccessGroupBudgetsPanel", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    testQueryClient.clear();
    userRole.current = "Admin";
    GET.mockResolvedValue({ data: { access_groups: [BUDGETED_GROUP, FREE_GROUP] } });
    PUT.mockResolvedValue({ data: { access_group: "shared", spend: 0, budget: null } });
    DELETE.mockResolvedValue({ data: { access_group: "premium", budget_deleted: true, message: "ok" } });
  });

  it("lists each group with the spend drawn against its shared budget", async () => {
    renderPanel();

    expect(await screen.findByText("premium")).toBeInTheDocument();
    expect(screen.getByText("$1.2500")).toBeInTheDocument();
    expect(screen.getByText("of $2.50")).toBeInTheDocument();
    expect(screen.getByText("monthly")).toBeInTheDocument();
    expect(GET).toHaveBeenCalledWith("/access_group/list");
  });

  it("keeps a sub-cent budget readable instead of rounding it away to $0.00", async () => {
    GET.mockResolvedValue({
      data: { access_groups: [{ ...BUDGETED_GROUP, budget: { ...BUDGETED_GROUP.budget, max_budget: 0.00002 } }] },
    });
    renderPanel();

    expect(await screen.findByText("of $0.00002")).toBeInTheDocument();
  });

  it("shows a group with no budget as unlimited and offers nothing to clear", async () => {
    renderPanel();

    expect(await screen.findByText("· Unlimited")).toBeInTheDocument();

    await openActions("shared");

    expect(await screen.findByText("Set budget")).toBeInTheDocument();
    expect(screen.getByTestId("access-group-action-clear-budget")).toHaveAttribute("aria-disabled", "true");
  });

  it("sends the filled fields to the group's budget route", async () => {
    renderPanel();
    await openActions("shared");
    await userEvent.click(await screen.findByText("Set budget"));

    fireEvent.change(await screen.findByLabelText(/Max Budget/), { target: { value: "12.5" } });
    await userEvent.click(screen.getByRole("button", { name: "Save Budget" }));

    await waitFor(() =>
      expect(PUT).toHaveBeenCalledWith("/access_group/{access_group}/budget", {
        params: { path: { access_group: "shared" } },
        body: { max_budget: 12.5 },
      }),
    );
  });

  it("pre-fills the modal from the budget the group already has", async () => {
    renderPanel();
    await openActions("premium");
    await userEvent.click(await screen.findByText("Edit budget"));

    expect(await screen.findByLabelText(/Max Budget/)).toHaveValue(2.5);
  });

  it("keeps the stored reset period when Keep current is selected", async () => {
    GET.mockResolvedValue({
      data: {
        access_groups: [
          {
            ...BUDGETED_GROUP,
            budget: { ...BUDGETED_GROUP.budget, budget_duration: "24h" },
          },
        ],
      },
    });
    renderPanel();
    await openActions("premium");
    await userEvent.click(await screen.findByText("Edit budget"));

    await userEvent.click(await screen.findByRole("combobox", { name: "Reset Budget" }));
    const keepCurrentOption = await screen.findByRole("option", { name: "Keep current" });
    expect(keepCurrentOption).toBeInTheDocument();
    await userEvent.click(keepCurrentOption);
    await userEvent.click(screen.getByRole("button", { name: "Save Budget" }));

    await waitFor(() =>
      expect(PUT).toHaveBeenCalledWith("/access_group/{access_group}/budget", {
        params: { path: { access_group: "premium" } },
        body: { max_budget: 2.5 },
      }),
    );
    expect(PUT.mock.calls[0][1].body).not.toHaveProperty("budget_duration");
  });

  it("refuses to save a budget with every field blank", async () => {
    renderPanel();
    await openActions("shared");
    await userEvent.click(await screen.findByText("Set budget"));
    await userEvent.click(await screen.findByRole("button", { name: "Save Budget" }));

    expect(await screen.findByText(/Set at least one of max budget/)).toBeInTheDocument();
    expect(PUT).not.toHaveBeenCalled();
  });

  it("offers an admin viewer no way to start a write the proxy would reject with a 403", async () => {
    userRole.current = "Admin Viewer";
    renderPanel();

    expect(await screen.findByText("premium")).toBeInTheDocument();

    await openActions("premium");

    expect(await screen.findByTestId("access-group-action-set-budget")).toHaveAttribute("aria-disabled", "true");
    expect(screen.getByTestId("access-group-action-clear-budget")).toHaveAttribute("aria-disabled", "true");
  });

  it("allows setting a budget on a group whose name contains a slash", async () => {
    GET.mockResolvedValue({ data: { access_groups: [{ ...FREE_GROUP, access_group: "openai/prod" }] } });
    PUT.mockResolvedValue({ data: { access_group: "openai/prod", spend: 0, budget: null } });
    renderPanel();

    await openActions("openai/prod");
    await userEvent.click(await screen.findByText("Set budget"));

    fireEvent.change(await screen.findByLabelText(/Max Budget/), { target: { value: "5" } });
    await userEvent.click(screen.getByRole("button", { name: "Save Budget" }));

    await waitFor(() =>
      expect(PUT).toHaveBeenCalledWith("/access_group/{access_group}/budget", {
        params: { path: { access_group: "openai/prod" } },
        body: { max_budget: 5 },
      }),
    );
  });

  it("does not offer a budget on a group whose name has an unsafe path segment", async () => {
    GET.mockResolvedValue({ data: { access_groups: [{ ...FREE_GROUP, access_group: "team/../prod" }] } });
    renderPanel();

    await openActions("team/../prod");

    expect(await screen.findByTestId("access-group-action-set-budget")).toHaveAttribute("aria-disabled", "true");
  });

  it("clears a budget only after the confirmation is accepted", async () => {
    renderPanel();
    await openActions("premium");
    await userEvent.click(await screen.findByRole("menuitem", { name: /clear budget/i }));

    expect(DELETE).not.toHaveBeenCalled();

    await userEvent.click(await screen.findByRole("button", { name: /^delete$/i }));

    await waitFor(() =>
      expect(DELETE).toHaveBeenCalledWith("/access_group/{access_group}/budget", {
        params: { path: { access_group: "premium" } },
      }),
    );
  });

  it("opens the teams and keys of a group as a step Back can undo, and closes without adding another", async () => {
    renderPanel();
    await openActions("premium");
    await userEvent.click(await screen.findByRole("menuitem", { name: "View teams and keys" }));

    expect(await screen.findByRole("dialog", { name: USAGE_TITLE })).toBeInTheDocument();
    expect(lastUrlUpdate()).toEqual({ url: "?access_group_usage=premium", history: "push" });

    await userEvent.click(screen.getByRole("tab", { name: /Keys/ }));
    await waitFor(() =>
      expect(lastUrlUpdate()).toEqual({
        url: "?access_group_usage=premium&access_group_usage_tab=keys",
        history: "replace",
      }),
    );

    await userEvent.click(screen.getByRole("button", { name: "Close" }));

    await waitFor(() => expect(screen.queryByRole("dialog", { name: USAGE_TITLE })).not.toBeInTheDocument());
    expect(lastUrlUpdate()).toEqual({ url: "", history: "replace" });
  });

  it("opens the group and list named in the URL", async () => {
    renderPanel("?access_group_usage=premium&access_group_usage_tab=keys");

    expect(await screen.findByRole("dialog", { name: USAGE_TITLE })).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: /Keys/ })).toHaveAttribute("aria-selected", "true");
  });

  it("falls back to the teams list when the URL names a list that does not exist", async () => {
    renderPanel("?access_group_usage=premium&access_group_usage_tab=bogus");

    expect(await screen.findByRole("dialog", { name: USAGE_TITLE })).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: /Teams/ })).toHaveAttribute("aria-selected", "true");
  });
});
