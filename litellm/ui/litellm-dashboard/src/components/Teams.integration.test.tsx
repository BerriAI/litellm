import { fireEvent, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { renderWithProviders, testQueryClient } from "../../tests/test-utils";
import Teams from "./Teams";

const sessionCookie = () => {
  const encode = (value: object) =>
    btoa(JSON.stringify(value)).replaceAll("=", "").replaceAll("+", "-").replaceAll("/", "_");
  const claims = {
    key: "sk-session-test",
    user_id: "test-admin",
    user_role: "proxy_admin",
    premium_user: true,
    exp: Date.now() / 1000 + 3600,
  };
  document.cookie = `token=${encode({ alg: "none" })}.${encode(claims)}.test; Path=/`;
};

const responseFor = (url: string): object | object[] => {
  if (url.includes("/v2/team/list")) return { teams: [], total: 0, page: 1, page_size: 50, total_pages: 1 };
  if (url.includes("/models")) return { data: [{ id: "gpt-4" }] };
  if (url.includes("/v1/access_group")) return [];
  if (url.includes("/v1/mcp/access_groups")) return { access_groups: [] };
  if (url.includes("/v1/mcp/server"))
    return [{ server_id: "docs-id", server_name: "Documentation", alias: "docs-api" }];
  if (url.includes("/guardrails/list")) return { guardrails: [] };
  if (url.includes("/policies/list")) return { policies: [] };
  if (url.includes("/organization/list")) return { organizations: [] };
  if (url.includes("/team/new")) return { team_id: "new-team-1" };
  if (url.includes("/lens/service")) return { configured: true };
  if (url.includes("/default")) return { values: {} };
  if (url.includes("/litellm-ui-config")) return { server_root_path: "", proxy_base_url: "" };
  return {};
};

beforeEach(() => {
  testQueryClient.clear();
  sessionCookie();
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL) =>
      Response.json(responseFor(input instanceof Request ? input.url : String(input))),
    ),
  );
});

afterEach(() => {
  testQueryClient.clear();
  vi.unstubAllGlobals();
  document.cookie = "token=; Max-Age=0; Path=/";
});

describe("Teams creation integration", () => {
  it("creates a team with MCP RPM rows keyed by the selected server alias", async () => {
    const user = userEvent.setup({ delay: null });
    renderWithProviders(<Teams accessToken="<API_KEY>" userID="test-admin" userRole="Admin" premiumUser />);
    await user.click(screen.getAllByRole("button", { name: /create team/i })[0]);
    fireEvent.change(await screen.findByLabelText(/team name/i), { target: { value: "MCP team" } });
    await user.click(await screen.findByRole("button", { name: "Add MCP server limit" }));
    await user.click(screen.getByRole("combobox", { name: "MCP server for limit 1" }));
    await user.click(await screen.findByRole("option", { name: /Documentation/ }));
    fireEvent.change(screen.getByRole("spinbutton", { name: "RPM for MCP limit 1" }), { target: { value: "0" } });
    await user.click(screen.getAllByRole("button", { name: /create team/i }).at(-1)!);
    await waitFor(() =>
      expect(vi.mocked(fetch).mock.calls.some(([url]) => String(url).includes("/team/new"))).toBe(true),
    );
    const request = vi.mocked(fetch).mock.calls.find(([url]) => String(url).includes("/team/new"));
    const payload = JSON.parse(String(request?.[1]?.body)) as Record<string, unknown>;
    expect(payload.mcp_rpm_limit).toEqual({ "docs-api": 0 });
    expect(payload).not.toHaveProperty("mcp_rate_limits");
  });
  it("defaults Lens tracing on without stamping a team override", async () => {
    renderWithProviders(<Teams accessToken="sk-session-test" userID="test-admin" userRole="Admin" premiumUser />);
    fireEvent.click(screen.getAllByRole("button", { name: /create team/i })[0]);
    const toggle = screen.getByRole("switch", { name: "Lens" });
    await waitFor(() => expect(toggle).not.toHaveAttribute("aria-disabled", "true"));
    expect(toggle).toBeChecked();
    fireEvent.change(screen.getByLabelText(/team name/i), { target: { value: "Tracing team" } });
    fireEvent.click(screen.getAllByRole("button", { name: /create team/i }).at(-1)!);
    await waitFor(() =>
      expect(vi.mocked(fetch).mock.calls.some(([url]) => String(url).includes("/team/new"))).toBe(true),
    );
    const request = vi.mocked(fetch).mock.calls.find(([url]) => String(url).includes("/team/new"));
    const payload = JSON.parse(String(request?.[1]?.body)) as { metadata?: Record<string, unknown> };
    expect(payload.metadata).toBeUndefined();
  });

  it("sends an explicit Lens tracing opt-out in team metadata", async () => {
    renderWithProviders(<Teams accessToken="sk-session-test" userID="test-admin" userRole="Admin" premiumUser />);
    fireEvent.click(screen.getAllByRole("button", { name: /create team/i })[0]);
    const toggle = screen.getByRole("switch", { name: "Lens" });
    await waitFor(() => expect(toggle).not.toHaveAttribute("aria-disabled", "true"));
    fireEvent.click(toggle);
    fireEvent.change(screen.getByLabelText(/team name/i), { target: { value: "Tracing off team" } });
    fireEvent.click(screen.getAllByRole("button", { name: /create team/i }).at(-1)!);
    await waitFor(() =>
      expect(vi.mocked(fetch).mock.calls.some(([url]) => String(url).includes("/team/new"))).toBe(true),
    );
    const request = vi.mocked(fetch).mock.calls.find(([url]) => String(url).includes("/team/new"));
    const payload = JSON.parse(String(request?.[1]?.body)) as { metadata: Record<string, unknown> };
    expect(payload.metadata.lens_enabled).toBe(false);
  });

  it("sends the prompt storage restriction in team metadata", async () => {
    renderWithProviders(<Teams accessToken="sk-session-test" userID="test-admin" userRole="Admin" premiumUser />);
    fireEvent.click(screen.getAllByRole("button", { name: /create team/i })[0]);
    fireEvent.change(await screen.findByLabelText(/team name/i), { target: { value: "Private Team" } });
    fireEvent.click(screen.getByRole("switch", { name: "Store prompts in spend logs" }));
    fireEvent.click(screen.getAllByRole("button", { name: /create team/i }).at(-1)!);
    await waitFor(() =>
      expect(vi.mocked(fetch).mock.calls.some(([url]) => String(url).includes("/team/new"))).toBe(true),
    );
    const request = vi.mocked(fetch).mock.calls.find(([url]) => String(url).includes("/team/new"));
    const payload = JSON.parse(String(request?.[1]?.body)) as { metadata: Record<string, unknown> };
    expect(payload.metadata.store_prompts_in_spend_logs).toBe(false);
  });

  it("sends a configured default member per-model budget", async () => {
    const user = userEvent.setup({ delay: null });
    renderWithProviders(<Teams accessToken="sk-session-test" userID="test-admin" userRole="Admin" premiumUser />);

    await user.click(screen.getAllByRole("button", { name: /create team/i })[0]);
    await screen.findByLabelText(/team name/i);
    await user.click(screen.getByText("Additional Settings"));
    await screen.findByText(/Team Member Key Duration/);

    const addBudgetButtons = screen.getAllByRole("button", { name: /Add Model Budget/i });
    await user.click(addBudgetButtons[1]);
    const modelSelectors = screen.getAllByPlaceholderText("Select model");
    await user.click(modelSelectors[0]);
    await user.click(await screen.findByRole("option", { name: "gpt-4" }));
    fireEvent.change(screen.getAllByPlaceholderText("Max Budget")[0], { target: { value: "4" } });
    await user.click(screen.getByText("Additional Settings"));

    fireEvent.change(screen.getByLabelText(/team name/i), { target: { value: "Budget Team" } });
    await user.click(screen.getAllByRole("button", { name: /create team/i }).at(-1)!);
    await waitFor(() => {
      expect(vi.mocked(fetch)).toHaveBeenCalled();
    });

    const createRequest = vi.mocked(fetch).mock.calls.find(([input]) => String(input).includes("/team/new"));
    expect(createRequest).toBeDefined();
    const payload = JSON.parse(String(createRequest?.[1]?.body)) as Record<string, unknown>;
    expect(payload.team_member_model_max_budget).toStrictEqual({
      "gpt-4": { budget_limit: 4, time_period: "30d" },
    });
    expect(JSON.parse(JSON.stringify(payload)).team_member_model_max_budget).toStrictEqual({
      "gpt-4": { budget_limit: 4, time_period: "30d" },
    });
  });
});
