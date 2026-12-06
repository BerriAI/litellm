import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import { chooseSelectOption, renderWithProviders, screen, testQueryClient } from "../../../../tests/test-utils";
import ClientConfigurationPage from "./page";

vi.unmock("@/app/(dashboard)/hooks/useAuthorized");

function serveDashboard(list: (url: URL) => Promise<Response> | Response, individual = true) {
  const claims = {
    key: "ui-session-secret",
    exp: Date.now() / 1000 + 3600,
    disabled_non_admin_personal_key_creation: !individual,
  };
  document.cookie = `token=${btoa("{}")}.${btoa(JSON.stringify(claims))}.test; Path=/`;
  vi.stubGlobal("fetch", (input: RequestInfo | URL) => {
    const url = new URL(input instanceof Request ? input.url : String(input), window.location.origin);
    if (url.pathname.endsWith("/.well-known/litellm-ui-config")) return Response.json({ admin_ui_disabled: false });
    if (url.pathname === "/management/v1/users/me")
      return Response.json({ user_id: "member", user_role: "internal_user" });
    if (url.pathname === "/v2/team/list")
      return Response.json({
        teams: [
          { team_id: "a", team_alias: "Alpha" },
          { team_id: "b", team_alias: "Beta" },
        ],
        total_pages: 1,
      });
    if (url.pathname === "/v1/models") return list(url);
    throw new Error(`Unexpected request to ${url.pathname}`);
  });
}

afterEach(() => {
  testQueryClient.clear();
  vi.unstubAllGlobals();
  document.cookie = "token=; Max-Age=0; Path=/";
});

it("copies the selected scope's config and complete Codex catalog and hides the previous files during a switch", async () => {
  const user = userEvent.setup();
  const beta = Promise.withResolvers<Response>();
  const entry = { slug: "alpha-chat", base_instructions: "Keep the catalog metadata", supported_reasoning_levels: [] };
  serveDashboard((url) => {
    if (!url.searchParams.has("client_version")) return Response.json({ data: [] });
    if (url.searchParams.get("team_id") === "a") return Response.json({ models: [entry] });
    if (url.searchParams.get("team_id") === "b") return beta.promise;
    return Response.json({ models: [{ slug: "personal-chat" }] });
  });
  renderWithProviders(<ClientConfigurationPage />);
  await user.click(await screen.findByRole("button", { name: "Copy catalog" }));
  expect(JSON.parse(await navigator.clipboard.readText())).toEqual({ models: [entry] });
  const scope = screen.getByRole("combobox", { name: "Team or individual" });
  await chooseSelectOption(user, scope, "Beta");
  expect(screen.queryByRole("button", { name: "Copy file" })).not.toBeInTheDocument();
  expect(screen.queryByRole("button", { name: "alpha-chat" })).not.toBeInTheDocument();
  beta.resolve(Response.json({ models: [] }));
  expect(await screen.findByText("No models are available for this client in this scope.")).toBeInTheDocument();
  await chooseSelectOption(user, scope, "Individual");
  await user.click(await screen.findByRole("button", { name: "Copy file" }));
  const config = await navigator.clipboard.readText();
  expect(config).toContain('model = "personal-chat"');
  expect(config).toContain(`base_url = "${window.location.origin}/v1"`);
  expect(config).toContain(`model_catalog_url = "${window.location.origin}/v1/models"`);
  expect(config).toContain('env_key = "LITELLM_API_KEY"');
  expect(config).toContain("api_key_model_discovery = true");
  expect(config).not.toContain("ui-session-secret");
  await user.click(screen.getByRole("tab", { name: "Codex Desktop" }));
  await user.click(await screen.findByRole("button", { name: "Copy catalog" }));
  expect(JSON.parse(await navigator.clipboard.readText())).toEqual({ models: [{ slug: "personal-chat" }] });
});

it("copies the chosen Claude Code model and a discoverable Claude Desktop gateway profile without session credentials", async () => {
  const user = userEvent.setup();
  serveDashboard(
    () =>
      Response.json({
        data: [
          { id: "code-model", mode: "responses" },
          { id: "claude-alias", mode: "chat" },
          { id: "embeddings", mode: "embedding" },
        ],
      }),
    false,
  );
  renderWithProviders(<ClientConfigurationPage />, { searchParams: { client: "claudeCode" } });
  await user.click(await screen.findByRole("button", { name: "claude-alias" }));
  await user.click(screen.getByRole("button", { name: "Copy file" }));
  const settings = await navigator.clipboard.readText();
  expect(JSON.parse(settings).env).toMatchObject({
    ANTHROPIC_MODEL: "claude-alias",
    ANTHROPIC_BASE_URL: window.location.origin,
  });
  expect(settings).not.toContain("ui-session-secret");
  expect(screen.queryByText("embeddings")).not.toBeInTheDocument();
  await user.click(screen.getByRole("tab", { name: "Claude Desktop" }));
  await user.click(await screen.findByRole("button", { name: "Copy file" }));
  expect(JSON.parse(await navigator.clipboard.readText())).toEqual({
    inference: {
      provider: "gateway",
      baseUrl: window.location.origin,
      credential: { kind: "static", authScheme: "bearer" },
    },
  });
  expect(screen.queryByText("code-model")).not.toBeInTheDocument();
  await user.click(screen.getByRole("combobox", { name: "Team or individual" }));
  expect(await screen.findByRole("option", { name: "Beta" })).toBeInTheDocument();
  expect(screen.queryByRole("option", { name: "Individual" })).not.toBeInTheDocument();
});
