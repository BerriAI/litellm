import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import { chooseSelectOption, renderWithProviders, screen, testQueryClient } from "../../../../tests/test-utils";
import ClientConfigurationPage from "./page";
import { configurationFile } from "./clientFiles";

vi.unmock("@/app/(dashboard)/hooks/useAuthorized");

function serveDashboard(
  list: (url: URL) => Promise<Response> | Response,
  individual = true,
  role = "proxy_admin",
  { grants = ["personal-assistant"], teamModels = [] }: { grants?: string[]; teamModels?: string[] } = {},
) {
  const claims = {
    key: "ui-session-secret",
    exp: Date.now() / 1000 + 3600,
    disabled_non_admin_personal_key_creation: !individual,
  };
  document.cookie = `token=${btoa("{}")}.${btoa(JSON.stringify(claims))}.test; Path=/`;
  vi.stubGlobal("fetch", (input: RequestInfo | URL) => {
    const url = new URL(input instanceof Request ? input.url : String(input), window.location.origin);
    if (url.pathname.endsWith("/.well-known/litellm-ui-config")) return Response.json({ admin_ui_disabled: false });
    if (url.pathname === "/management/v1/users/me") return Response.json({ user_id: "member", user_role: role });
    if (url.pathname === "/v2/user/info")
      return Response.json({ user_id: "member", models: grants, teams: ["a", "b"] });
    if (url.pathname === "/v2/team/list")
      return Response.json({
        teams: [
          { team_id: "a", team_alias: "Alpha", models: ["unrelated"] },
          { team_id: "b", team_alias: "Beta", models: teamModels },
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
  await chooseSelectOption(user, scope, /Beta/);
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
    "internal_user",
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
  expect(screen.getByText("code-model")).toBeInTheDocument();
  expect(screen.getByRole("heading", { name: "Gateway models" })).toBeInTheDocument();
  expect(screen.getByText(/Claude Desktop selects compatible models/)).toBeInTheDocument();
  await user.click(screen.getByRole("combobox", { name: "Team or individual" }));
  expect(await screen.findByRole("option", { name: /Beta/ })).toBeInTheDocument();
  expect(screen.queryByRole("option", { name: "Individual" })).not.toBeInTheDocument();
});

it.each([[], ["all-proxy-models"], ["all-team-models"]].map((teamModels) => ({ teamModels })))(
  "exports personal assignments when a team with $teamModels follows a restricted team",
  async ({ teamModels }) => {
    const user = userEvent.setup();
    const personal = { slug: "personal-assistant", base_instructions: "Retain original instructions" };
    const extra = { slug: "claude-team-only" };
    serveDashboard(
      (url) => {
        if (url.searchParams.has("only_model_access_groups")) return Response.json({ data: [] });
        if (url.searchParams.has("client_version")) return Response.json({ models: [personal, extra] });
        if (url.searchParams.get("team_id") === "a") return Response.json({ data: [{ id: "unrelated" }] });
        return Response.json({ data: [personal, extra].map(({ slug }) => ({ id: slug })) });
      },
      true,
      "internal_user",
      { teamModels },
    );
    renderWithProviders(<ClientConfigurationPage />);
    const scope = await screen.findByRole("combobox", { name: "Team or individual" });
    await screen.findByRole("button", { name: "Copy catalog" });
    await chooseSelectOption(user, scope, "Individual");
    for (const tab of ["Codex", "Codex Desktop", "Claude Code", "Claude Desktop"]) {
      await user.click(screen.getByRole("tab", { name: tab }));
      await user.click(await screen.findByRole("button", { name: "Copy file" }));
      const config = await navigator.clipboard.readText();
      expect(screen.queryByText(extra.slug)).not.toBeInTheDocument();
      if (tab.startsWith("Codex")) {
        expect(config).toContain('model_catalog_json = "litellm-models.json"');
        expect(config).not.toContain("model_catalog_url");
        expect(screen.getByText(/remove model_catalog_url from the old provider settings/i)).toBeInTheDocument();
        await user.click(screen.getByRole("button", { name: "Copy catalog" }));
        expect(JSON.parse(await navigator.clipboard.readText())).toEqual({ models: [personal] });
      } else if (tab === "Claude Code") {
        expect(JSON.parse(config)).toMatchObject({
          availableModels: [personal.slug],
          env: { CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY: "0" },
        });
      } else {
        expect(JSON.parse(config).models).toEqual({ discoveryEnabled: false, list: [personal.slug] });
      }
    }
  },
);

it.each<[string, string[]]>([
  ["internal_user", ["only-individual"]],
  ["proxy_admin_viewer", ["only-individual"]],
  ["internal_user", ["claude-*"]],
  ["internal_user", ["group"]],
  ["internal_user", []],
])(
  "withholds Individual for %s when the complete personal assignment cannot be verified (%j)",
  async (role, grants) => {
    const user = userEvent.setup();
    serveDashboard(
      (url) => {
        if (url.searchParams.has("client_version")) return Response.json({ models: [{ slug: "team-model" }] });
        return Response.json({
          data: (url.searchParams.has("only_model_access_groups")
            ? ["group"]
            : ["group", "claude-*", "team-model"]
          ).map((id) => ({ id })),
        });
      },
      true,
      role,
      { grants },
    );
    renderWithProviders(<ClientConfigurationPage />, { searchParams: { scope: "individual" } });
    await screen.findByRole("button", { name: "Copy catalog" });
    await screen.findByText(
      role === "proxy_admin_viewer"
        ? "Personal keys are disabled for this account."
        : "Individual is available when your personal model assignments can be verified.",
    );
    await user.click(screen.getByRole("combobox", { name: "Team or individual" }));
    expect(await screen.findByRole("option", { name: /Beta/ })).toBeInTheDocument();
    expect(screen.queryByRole("option", { name: "Individual" })).not.toBeInTheDocument();
  },
);

it("copies a curated catalog and exact Claude pickers and clears selected models on scope change", async () => {
  const user = userEvent.setup();
  const one = {
    slug: "provider/model[1m]",
    context_window: 321000,
    max_context_window: 1100000,
    base_instructions: "gateway instructions",
    supported_reasoning_levels: [{ effort: "high" }],
  };
  const two = { slug: "custom-route", context_window: 72000 };
  const excluded = { slug: "not-selected" };
  serveDashboard((url) => {
    const entries = url.searchParams.get("team_id") === "b" ? [excluded] : [one, two, excluded];
    if (url.searchParams.has("client_version")) return Response.json({ models: entries });
    return Response.json({
      data: entries.map((row) => ({ id: row.slug, mode: "chat", max_input_tokens: row === one ? 1100000 : 72000 })),
    });
  });
  renderWithProviders(<ClientConfigurationPage />);
  await screen.findByRole("button", { name: "Copy file" });
  await user.click(await screen.findByRole("radio", { name: "Selected models" }));
  expect(screen.queryByRole("button", { name: "Copy file" })).not.toBeInTheDocument();
  const input = screen.getByRole("combobox", { name: "Search models" });
  await user.type(input, "provider/");
  await user.click(await screen.findByRole("option", { name: /provider\/model/ }));
  expect(await screen.findByLabelText(one.slug)).toBeInTheDocument();
  await user.type(input, "custom-route");
  await user.click(await screen.findByRole("option", { name: /custom-route/ }));
  expect(await screen.findByLabelText(two.slug)).toBeInTheDocument();
  await user.click(screen.getByRole("heading", { name: "Available models" }));
  for (const tab of ["Codex", "Codex Desktop", "Claude Code", "Claude Desktop"]) {
    await user.click(screen.getByRole("tab", { name: tab }));
    await user.click(await screen.findByRole("button", { name: "Copy file" }));
    const config = await navigator.clipboard.readText();
    if (tab.startsWith("Codex")) {
      expect(config).toContain('model_catalog_json = "litellm-models.json"');
      await user.click(screen.getByRole("button", { name: "Copy catalog" }));
      expect(JSON.parse(await navigator.clipboard.readText()).models).toEqual([one, two]);
    } else if (tab === "Claude Code") {
      expect(JSON.parse(config).env.CLAUDE_CODE_MAX_CONTEXT_TOKENS).toBeUndefined();
      const expectedSettings = {
        modelPicker: { replaceBuiltInOptions: true, options: [{ model: one.slug }, { model: two.slug }] },
        modelSettings: { "provider/model": { autoCompactWindow: 1_100_000 } },
        availableModels: [one.slug, two.slug],
        env: { CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY: "0" },
      };
      expect(JSON.parse(config)).toMatchObject(expectedSettings);
    } else {
      expect(
        screen.getByText(/one incompatible route can prevent Claude Desktop from applying the entire file/i),
      ).toBeInTheDocument();
      expect(JSON.parse(config).models).toMatchObject({
        discoveryEnabled: false,
        list: [{ name: one.slug, supports1m: true }, two.slug],
      });
    }
  }
  await chooseSelectOption(user, screen.getByRole("combobox", { name: "Team or individual" }), /Beta/);
  expect(screen.queryByRole("button", { name: "Copy file" })).not.toBeInTheDocument();
  await user.click(screen.getByRole("radio", { name: "All models (live discovery)" }));
  await user.click(await screen.findByRole("button", { name: "Copy file" }));
  expect(JSON.parse(await navigator.clipboard.readText()).models).toBeUndefined();
});

it("writes the gateway's reported context limit for a single curated Claude Code alias", async () => {
  const user = userEvent.setup();
  serveDashboard(() =>
    Response.json({
      data: [
        { id: "route-a", mode: "chat", max_input_tokens: 176000 },
        { id: "other-route", mode: "chat", max_input_tokens: 90000 },
      ],
    }),
  );
  renderWithProviders(<ClientConfigurationPage />, { searchParams: { client: "claudeCode", mode: "selected" } });
  const input = await screen.findByRole("combobox", { name: "Search models" });
  await user.type(input, "route-a");
  await user.click(await screen.findByRole("option", { name: /route-a/ }));
  await user.click(await screen.findByRole("button", { name: "Copy file" }));
  const settings = JSON.parse(await navigator.clipboard.readText());
  expect(settings.modelSettings).toEqual({ "route-a": { autoCompactWindow: 176000 } });
  expect(settings.env).toMatchObject({
    ANTHROPIC_MODEL: "route-a",
    CLAUDE_CODE_MAX_CONTEXT_TOKENS: "176000",
  });
  await user.click(screen.getByRole("button", { name: "Clear all" }));
  expect(screen.queryByRole("button", { name: "Copy file" })).not.toBeInTheDocument();
});

it.each([
  ["route", "route[1m]"],
  ["route[1m]", "route"],
])("omits conflicting compaction limits when %s precedes %s", (first, second) => {
  const limits: Record<string, number> = { route: 240000, "route[1m]": 1000000, other: 320000 };
  const models = [first, second, "other"].map((id) => ({ id, contextWindow: limits[id] }));
  const file = configurationFile("claudeCode", "https://gateway.example", first, models);
  const settings = JSON.parse(file.text);
  expect(settings.modelSettings).toEqual({ other: { autoCompactWindow: 320000 } });
  expect(settings.env.CLAUDE_CODE_MAX_CONTEXT_TOKENS).toBeUndefined();
});
