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
  if (url.includes("/guardrails/list")) return { guardrails: [] };
  if (url.includes("/policies/list")) return { policies: [] };
  if (url.includes("/organization/list")) return { organizations: [] };
  if (url.includes("/team/new")) return { team_id: "new-team-1" };
  if (url.includes("/lens/service")) return { configured: true, connected: true };
  if (url.includes("/lens/collection")) return { mode: "selected" };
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
  it("inherits gateway collection without setting a team override", async () => {
    renderWithProviders(<Teams accessToken="sk-session-test" userID="test-admin" userRole="Admin" premiumUser />);
    fireEvent.click(screen.getAllByRole("button", { name: /create team/i })[0]);
    const toggle = await screen.findByRole("switch", { name: "Override Lens collection for this resource" });
    expect(toggle).not.toBeChecked();
    fireEvent.change(screen.getByLabelText(/team name/i), { target: { value: "Tracing team" } });
    fireEvent.click(screen.getAllByRole("button", { name: /create team/i }).at(-1)!);
    await waitFor(() =>
      expect(vi.mocked(fetch).mock.calls.some(([url]) => String(url).includes("/team/new"))).toBe(true),
    );
    const request = vi.mocked(fetch).mock.calls.find(([url]) => String(url).includes("/team/new"));
    const payload = JSON.parse(String(request?.[1]?.body)) as { metadata?: Record<string, unknown> };
    expect(payload.metadata).toBeUndefined();
  });

  it("saves an administrator’s explicit off rule for a team", async () => {
    renderWithProviders(<Teams accessToken="sk-session-test" userID="test-admin" userRole="Admin" premiumUser />);
    fireEvent.click(screen.getAllByRole("button", { name: /create team/i })[0]);
    const toggle = await screen.findByRole("switch", { name: "Override Lens collection for this resource" });
    const user = userEvent.setup();
    await user.click(toggle);
    await user.click(screen.getByRole("combobox", { name: "Collection rule" }));
    await user.click(await screen.findByRole("option", { name: "Off" }));
    fireEvent.change(screen.getByLabelText(/team name/i), { target: { value: "Tracing off team" } });
    fireEvent.click(screen.getAllByRole("button", { name: /create team/i }).at(-1)!);
    await waitFor(() =>
      expect(vi.mocked(fetch).mock.calls.some(([url]) => String(url).includes("/team/new"))).toBe(true),
    );
    const request = vi.mocked(fetch).mock.calls.find(([url]) => String(url).includes("/team/new"));
    const payload = JSON.parse(String(request?.[1]?.body)) as { metadata?: Record<string, unknown> };
    expect(payload.metadata).toBeUndefined();
    await waitFor(() =>
      expect(
        vi.mocked(fetch).mock.calls.some(([input]) => input instanceof Request && input.url.includes("/rules/")),
      ).toBe(true),
    );
    const saved = vi
      .mocked(fetch)
      .mock.calls.map(([input]) => input)
      .find((input): input is Request => input instanceof Request && input.url.includes("/rules/"));
    expect(new URL(saved!.url).pathname).toBe("/lens/collection/rules/team/new-team-1");
    expect(await saved!.clone().json()).toEqual({ enabled: false });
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
