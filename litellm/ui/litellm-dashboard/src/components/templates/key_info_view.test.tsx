import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import useTeams from "@/app/(dashboard)/hooks/useTeams";
import { renderWithProviders } from "../../../tests/test-utils";
import { act, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { KeyResponse, Team } from "../key_team_helpers/key_list";
import { apiClient, keyDeleteCall, keyUpdateCall, regenerateKeyCall, teamInfoCall } from "../networking";
import { QueryClient } from "@tanstack/react-query";
import { I18nextProvider } from "react-i18next";
import i18n from "@/i18n/i18n";
import zh from "@/i18n/locales/zh-CN.json";
import KeyInfoView, { needsLifetimeSpendBackfill } from "./key_info_view";

vi.mock("@/app/(dashboard)/hooks/models/useModels", () => ({
  useModelAccessGroupNames: vi.fn(() => new Set<string>()),
}));

import { useModelAccessGroupNames } from "@/app/(dashboard)/hooks/models/useModels";

const editViewMocks = vi.hoisted(() => ({
  onSubmit: undefined as ((v: Record<string, any>) => Promise<void>) | undefined,
  editingMemberKeyAsTeamAdmin: undefined as boolean | undefined,
  isViewOnly: undefined as boolean | undefined,
}));

vi.mock("next/navigation", () => ({ useRouter: () => ({ push: vi.fn() }), usePathname: () => "/ui/alerts" }));

vi.mock("@/app/(dashboard)/hooks/organizations/useOrganizations", () => ({
  useOrganizations: () => ({ data: [] }),
}));

vi.mock("./key_edit_view", () => ({
  KeyEditView: ({
    onSubmit,
    editingMemberKeyAsTeamAdmin,
    isViewOnly,
  }: {
    onSubmit: (v: Record<string, any>) => Promise<void>;
    editingMemberKeyAsTeamAdmin?: boolean;
    isViewOnly?: boolean;
  }) => {
    editViewMocks.onSubmit = onSubmit;
    editViewMocks.editingMemberKeyAsTeamAdmin = editingMemberKeyAsTeamAdmin;
    editViewMocks.isViewOnly = isViewOnly;
    return <div data-testid="key-edit-view-stub" />;
  },
}));

import type { ActivityDateRange } from "@/app/(dashboard)/cost-optimization/_components/useDailyActivityRange";

const AnalyticsDateControl = ({ activity, keyToken }: { activity: ActivityDateRange; keyToken: string }) => (
  <div>
    <span data-testid="key-auto-router-usage">{keyToken}</span>
    <output aria-label="Selected dates">{activity.dateValue.from?.toISOString()}</output>
    {[1, 10].map((day) => (
      <button
        key={day}
        onClick={() => activity.onDateChange({ from: new Date(Date.UTC(2026, 7, day)), to: new Date(2026, 7, 20) })}
      >
        Select August {day}
      </button>
    ))}
  </div>
);

vi.mock("./KeyAutoRouterUsageTab", () => ({
  default: (props: React.ComponentProps<typeof AnalyticsDateControl>) => <AnalyticsDateControl {...props} />,
}));
vi.mock("./KeySavingsTab", () => ({
  default: (props: React.ComponentProps<typeof AnalyticsDateControl>) => <AnalyticsDateControl {...props} />,
}));

vi.mock("@/app/(dashboard)/hooks/useTeams", () => ({
  default: vi.fn(),
}));

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: vi.fn(),
}));

vi.mock("@/app/(dashboard)/hooks/projects/useProjects", () => ({
  useProjects: vi.fn().mockReturnValue({ data: [], isLoading: false }),
}));

const MCP_CATALOG = [
  { server_id: "srv-1", server_name: "deploy_tracker", alias: "deploy" },
  { server_id: "srv-2", server_name: "incident_log", alias: "incidents", mcp_access_groups: ["ops_readonly"] },
];

const MCP_TOOLSETS = [
  { toolset_id: "ts-1", toolset_name: "incidents", tools: [{ server_id: "srv-2", tool_name: "write" }] },
];

vi.mock("@/app/(dashboard)/hooks/mcpServers/useMCPServers", () => ({
  useMCPServers: vi.fn(() => ({ data: MCP_CATALOG })),
}));

vi.mock("@/app/(dashboard)/hooks/mcpServers/useMCPToolsets", () => ({
  useMCPToolsets: vi.fn(() => ({ data: MCP_TOOLSETS })),
}));

import { useMCPServers } from "@/app/(dashboard)/hooks/mcpServers/useMCPServers";
import { useMCPToolsets } from "@/app/(dashboard)/hooks/mcpServers/useMCPToolsets";

vi.mock("../networking", () => ({
  serverRootPath: "",
  getProxyBaseUrl: vi.fn(() => ""),
  getUiSettings: vi.fn().mockResolvedValue({ values: {} }),
  keyDeleteCall: vi.fn().mockResolvedValue({}),
  keyUpdateCall: vi.fn().mockResolvedValue({}),
  regenerateKeyCall: vi.fn().mockResolvedValue({ key: "sk-regenerated", token: "regenerated-token" }),
  teamInfoCall: vi.fn(),
  apiClient: { get: vi.fn() },
  getPolicyInfoWithGuardrails: vi.fn().mockResolvedValue({
    resolved_guardrails: ["guardrail-1", "guardrail-2"],
  }),
}));

const mockResetKeySpendMutate = vi.fn();
vi.mock("@/app/(dashboard)/hooks/keys/useResetKeySpend", () => ({
  useResetKeySpend: vi.fn(() => ({
    mutate: mockResetKeySpendMutate,
    isPending: false,
  })),
}));

vi.mock("@/utils/dataUtils", () => ({
  copyToClipboard: vi.fn().mockResolvedValue(true),
  formatNumberWithCommas: vi.fn((value: number, decimals?: number) => {
    return value.toFixed(decimals ?? 2);
  }),
}));

describe("KeyInfoView", () => {
  beforeEach(() => {
    vi.mocked(teamInfoCall).mockReset();
    vi.mocked(useTeams).mockReturnValue({
      teams: [],
      setTeams: vi.fn(),
    });
  });
  const MOCK_KEY_DATA: KeyResponse = {
    token: "test-token-123",
    token_id: "test-token-123",
    key_name: "sk-...TUuw",
    key_alias: "asdasdas",
    spend: 0,
    total_spend: 0,
    max_budget: 0,
    expires: "null",
    key_type: null,
    models: [],
    aliases: {},
    config: {},
    user_id: "default_user_id",
    team_id: null,
    project_id: null,
    max_parallel_requests: 10,
    metadata: {
      logging: [],
      tags: ["test-tag"],
    },
    tpm_limit: 10,
    rpm_limit: 10,
    duration: "30d",
    budget_duration: "30d",
    budget_reset_at: "never",
    allowed_cache_controls: [],
    allowed_routes: [],
    permissions: {},
    model_spend: {},
    model_max_budget: {},
    soft_budget_cooldown: false,
    blocked: false,
    litellm_budget_table: {},
    organization_id: null,
    created_at: "2025-10-29T01:26:41.613000Z",
    last_active: null,
    updated_at: "2025-10-29T01:47:33.980000Z",
    team_spend: 100,
    team_alias: "",
    team_tpm_limit: 100,
    team_rpm_limit: 100,
    team_max_budget: 100,
    team_models: [],
    team_blocked: false,
    soft_budget: 200,
    team_model_aliases: {},
    team_member_spend: 0,
    team_metadata: {},
    end_user_id: "default_user_id",
    end_user_tpm_limit: 10,
    end_user_rpm_limit: 10,
    end_user_max_budget: 0,
    last_refreshed_at: Date.now(),
    api_key: "sk-...TUuw",
    user_role: "user",
    rpm_limit_per_model: {},
    tpm_limit_per_model: {},
    user_tpm_limit: 10,
    user_rpm_limit: 10,
    user_email: "test@example.com",
    object_permission: {
      object_permission_id: "067002ed-3b01-4bb3-b942-cefa400f0049",
      mcp_servers: [],
      mcp_access_groups: [],
      mcp_tool_permissions: {},
      vector_stores: [],
    },
    auto_rotate: false,
    rotation_interval: undefined,
    last_rotation_at: undefined,
    key_rotation_at: undefined,
  };

  // Base mock for useAuthorized hook
  const baseUseAuthorizedMock = {
    accessToken: "test-token",
    userId: "test-user",
    userRole: "admin",
    userRoleLabel: "Admin",
    premiumUser: true,
    token: "test-token",
    userEmail: null,
    userAlias: null,
    disabledPersonalKeyCreation: null,
    isLoading: false,
    isAuthorized: true,
    isViewOnly: false,
    loginMethod: null,
    passwordResetRequired: false,
    showSSOBanner: false,
  };

  const authorizedForTeamBudget = {
    ...baseUseAuthorizedMock,
    isLoading: false,
    isAuthorized: true,
    userRoleLabel: "Admin",
    isViewOnly: false,
    loginMethod: null,
    passwordResetRequired: false,
  } satisfies ReturnType<typeof useAuthorized>;

  const openMoreKeyActions = async () => {
    await userEvent.click(await screen.findByRole("button", { name: /more key actions/i }));
  };

  it("shows each configured IP or network once in key settings", async () => {
    vi.mocked(useAuthorized).mockReturnValue({ ...baseUseAuthorizedMock, userRole: "Admin" });
    renderWithProviders(
      <KeyInfoView
        keyData={{ ...MOCK_KEY_DATA, allowed_ips: ["192.0.2.7", "2001:db8::/32", "192.0.2.7"] }}
        onClose={() => {}}
        keyId="test-key-id"
        teams={[]}
      />,
    );

    await userEvent.click(screen.getByRole("tab", { name: "Settings" }));

    expect(screen.getByText("Allowed IPs")).toBeVisible();
    expect(screen.getByText("192.0.2.7")).toBeVisible();
    expect(screen.getByText("2001:db8::/32")).toBeVisible();
  });

  it("shows key-scoped auto-router usage as its own admin tab", async () => {
    vi.mocked(useAuthorized).mockReturnValue({ ...baseUseAuthorizedMock, userRole: "Admin" });
    renderWithProviders(<KeyInfoView keyData={MOCK_KEY_DATA} onClose={() => {}} keyId="test-key-id" teams={[]} />);

    await userEvent.click(screen.getByRole("tab", { name: "Auto-router usage" }));

    expect(screen.getByTestId("key-auto-router-usage")).toHaveTextContent("test-token-123");
  });

  it("preserves dates in both directions across unmounted analytics panels", async () => {
    vi.mocked(useAuthorized).mockReturnValue({ ...baseUseAuthorizedMock, userRole: "Admin" });
    renderWithProviders(<KeyInfoView keyData={MOCK_KEY_DATA} onClose={() => {}} keyId="test-key-id" teams={[]} />);

    expect(screen.queryByLabelText("Selected dates")).not.toBeInTheDocument();
    await userEvent.click(screen.getByRole("tab", { name: "Savings" }));
    await userEvent.click(screen.getByRole("button", { name: "Select August 1" }));
    await userEvent.click(screen.getByRole("tab", { name: "Auto-router usage" }));
    expect(screen.getByLabelText("Selected dates")).toHaveTextContent("2026-08-01T00:00:00.000Z");
    await userEvent.click(screen.getByRole("button", { name: "Select August 10" }));
    await userEvent.click(screen.getByRole("tab", { name: "Settings" }));
    expect(screen.queryByLabelText("Selected dates")).not.toBeInTheDocument();
    await userEvent.click(screen.getByRole("tab", { name: "Savings" }));
    expect(screen.getByLabelText("Selected dates")).toHaveTextContent("2026-08-10T00:00:00.000Z");
  });

  it("does not offer the admin-only auto-router usage tab to an internal user", () => {
    vi.mocked(useAuthorized).mockReturnValue({ ...baseUseAuthorizedMock, userRole: "Internal User" });
    renderWithProviders(<KeyInfoView keyData={MOCK_KEY_DATA} onClose={() => {}} keyId="test-key-id" teams={[]} />);

    expect(screen.queryByRole("tab", { name: "Auto-router usage" })).not.toBeInTheDocument();
  });

  describe("last updated", () => {
    const renderWithTimestamps = (overrides: Partial<KeyResponse>, locale = i18n) => {
      vi.mocked(useAuthorized).mockReturnValue(baseUseAuthorizedMock);

      return renderWithProviders(
        <I18nextProvider i18n={locale}>
          <KeyInfoView
            keyData={{
              ...MOCK_KEY_DATA,
              created_at: "2021-06-15T12:00:00Z",
              updated_at: "2023-06-15T12:00:00Z",
              ...overrides,
            }}
            onClose={() => {}}
            keyId={"test-key-id"}
            onKeyDataUpdate={() => {}}
            teams={[]}
          />
        </I18nextProvider>,
      );
    };

    const lifecycleStep = async (label: string) => {
      const lifecycle = await screen.findByTestId("key-lifecycle-card");
      return within(lifecycle).queryByText(label)?.closest("li") ?? null;
    };

    it("updates key overview labels and dates when switching languages", async () => {
      const locale = i18n.cloneInstance({ forkResourceStore: true });
      locale.addResourceBundle("zh-CN", "translation", zh);
      await locale.changeLanguage("en");
      const dates = { expires: "2053-11-29T12:00:00Z", budget_reset_at: "2026-12-12T13:45:00Z", max_budget: 10 };
      renderWithTimestamps(dates, locale);

      expect(await screen.findByRole("button", { name: "Open activity" })).toBeInTheDocument();
      expect(await lifecycleStep("Created")).toHaveTextContent(/Jun \d+, 2021/);
      expect(screen.getByTestId("key-can-still-spend")).toHaveTextContent("Resets Dec 12, 2026 at 1:45 PM UTC");
      expect(screen.getByTestId("applied-budgets")).toHaveTextContent("Resets Dec 12, 2026 at 1:45 PM UTC");

      await act(() => locale.changeLanguage("zh-CN"));
      expect(screen.getByRole("button", { name: "查看活动" })).toBeInTheDocument();
      expect(screen.getByText("剩余可用费用")).toBeInTheDocument();
      expect(await lifecycleStep("创建时间")).toHaveTextContent(/2021年6月\d+日/);
      expect(await lifecycleStep("到期时间")).toHaveTextContent(/2053年11月\d+日/);
      expect(screen.getByTestId("key-can-still-spend")).toHaveTextContent("于 2026年12月12日 13:45 UTC 重置");
      expect(screen.getByTestId("applied-budgets")).toHaveTextContent("于 2026年12月12日 13:45 UTC 重置");

      await act(() => locale.changeLanguage("en"));
      expect(screen.getByRole("button", { name: "Open activity" })).toBeInTheDocument();
      expect(await lifecycleStep("Expires")).toHaveTextContent(/Nov \d+, 2053/);
    });

    it("should show when the key was last configured, not when it last recorded spend", async () => {
      renderWithTimestamps({ settings_updated_at: "2022-06-15T12:00:00Z" });

      expect(await lifecycleStep("Last updated")).toHaveTextContent(/Jun \d+, 2022/);
      expect(screen.queryByText(/Jun \d+, 2023/)).not.toBeInTheDocument();
    });

    it("should leave the last update out of the timeline for a key that was never reconfigured", async () => {
      renderWithTimestamps({ settings_updated_at: null });

      expect(await lifecycleStep("Created")).toHaveTextContent(/Jun \d+, 2021/);
      expect(await lifecycleStep("Last updated")).toBeNull();
      expect(screen.queryByText(/Jun \d+, 2023/)).not.toBeInTheDocument();
    });
  });

  it("shows lifetime spend separately from the resettable period spend", async () => {
    vi.mocked(useAuthorized).mockReturnValue(baseUseAuthorizedMock);

    renderWithProviders(
      <KeyInfoView
        keyData={{ ...MOCK_KEY_DATA, spend: 0.25, total_spend: 340.5 }}
        onClose={() => {}}
        keyId={"test-key-id"}
        onKeyDataUpdate={() => {}}
        teams={[]}
      />,
    );

    expect(await screen.findByTestId("key-period-spend")).toHaveTextContent("$0.25");
    expect(screen.getByTestId("key-lifetime-spend")).toHaveTextContent("Lifetime$340.50");
  });

  it("shows lifetime spend for a key that never resets, since it can be edited to reset later", async () => {
    vi.mocked(useAuthorized).mockReturnValue(baseUseAuthorizedMock);
    const neverResets = { ...MOCK_KEY_DATA, spend: 12, total_spend: 12, budget_duration: null, budget_reset_at: null };

    renderWithProviders(
      <KeyInfoView
        keyData={neverResets}
        onClose={() => {}}
        keyId="test-key-id"
        onKeyDataUpdate={() => {}}
        teams={[]}
      />,
    );

    expect(await screen.findByTestId("key-period-spend")).toHaveTextContent("$12.00");
    expect(screen.getByTestId("key-lifetime-spend")).toHaveTextContent("Lifetime$12.00");
  });

  it("shows a team-member budget for a key without its own budget", async () => {
    vi.mocked(useAuthorized).mockReturnValue(authorizedForTeamBudget);
    vi.mocked(teamInfoCall).mockResolvedValue({
      team_info: {
        team_id: "member-budget-info-team",
        team_alias: "Test Team",
        team_member_budget_table: { max_budget: 50, budget_duration: "30d" },
      },
      team_memberships: [],
    } as never);
    vi.mocked(apiClient.get).mockResolvedValue({
      data: [{ user_id: "owner-user-id", spend: 45, litellm_budget_table: null }],
    });

    renderWithProviders(
      <KeyInfoView
        keyData={
          {
            ...MOCK_KEY_DATA,
            max_budget: null,
            team_id: "member-budget-info-team",
            user_id: "owner-user-id",
            user: { user_id: "owner-user-id", user_email: "owner@example.com", user_alias: null },
          } as unknown as KeyResponse
        }
        onClose={() => {}}
        keyId="test-key-id"
        teams={[]}
      />,
    );

    const memberRow = (await within(await screen.findByTestId("applied-budgets")).findByText(/in Test Team$/)).closest(
      "li",
    );
    expect(memberRow).toHaveTextContent("Team member budget");
    expect(memberRow).toHaveTextContent("$45.00 of $50.00");
    expect(screen.getByTestId("key-can-still-spend")).toHaveTextContent("$5.00");
    expect(teamInfoCall).toHaveBeenCalledWith("test-token", "member-budget-info-team", {
      includeMembers: false,
      keyLimit: 1,
    });
    expect(apiClient.get).toHaveBeenCalledWith("/management/v1/teams/member-budget-info-team/members", {
      accessToken: "test-token",
      query: { "filter[user_id][in]": "owner-user-id", page_size: 100 },
    });

    await userEvent.click(screen.getByRole("tab", { name: "Settings" }));
    expect(await screen.findByText("$50.00 (team member budget)")).toBeInTheDocument();
  });

  it("keeps an own key budget in the Overview and still lists the team-member budget that applies", async () => {
    vi.mocked(useAuthorized).mockReturnValue(authorizedForTeamBudget);
    vi.mocked(teamInfoCall).mockResolvedValue({
      team_info: {
        team_id: "own-budget-info-team",
        team_alias: "Test Team",
        team_member_budget_table: { max_budget: 50, budget_duration: "30d" },
      },
      team_memberships: [],
    } as never);

    renderWithProviders(
      <KeyInfoView
        keyData={{ ...MOCK_KEY_DATA, max_budget: 20, team_id: "own-budget-info-team", user_id: "owner-user-id" }}
        onClose={() => {}}
        keyId="test-key-id"
        teams={[]}
      />,
    );

    expect(await screen.findByText("of $20.00")).toBeInTheDocument();
    expect(await within(screen.getByTestId("applied-budgets")).findByText(/in Test Team$/)).toBeInTheDocument();
  });

  it("shows the backfill hint when lifetime spend trails the period spend", async () => {
    vi.mocked(useAuthorized).mockReturnValue(baseUseAuthorizedMock);

    renderWithProviders(
      <KeyInfoView
        keyData={{ ...MOCK_KEY_DATA, spend: 10, total_spend: 4 }}
        onClose={() => {}}
        keyId={"test-key-id"}
        onKeyDataUpdate={() => {}}
        teams={[]}
      />,
    );

    expect(await screen.findByTestId("key-lifetime-spend-backfill-hint")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /lifetime spend is below/i })).toBeInTheDocument();
    expect(screen.getByTestId("key-lifetime-spend")).toHaveTextContent("Lifetime$4.00");
  });

  it("hides the backfill hint when lifetime spend covers the period spend", async () => {
    vi.mocked(useAuthorized).mockReturnValue(baseUseAuthorizedMock);

    renderWithProviders(
      <KeyInfoView
        keyData={{ ...MOCK_KEY_DATA, spend: 0.25, total_spend: 340.5 }}
        onClose={() => {}}
        keyId={"test-key-id"}
        onKeyDataUpdate={() => {}}
        teams={[]}
      />,
    );

    expect(await screen.findByTestId("key-lifetime-spend")).toBeInTheDocument();
    expect(screen.queryByTestId("key-lifetime-spend-backfill-hint")).not.toBeInTheDocument();
  });

  describe("needsLifetimeSpendBackfill", () => {
    it("returns true when total spend is below the period spend", () => {
      expect(needsLifetimeSpendBackfill(10, 4)).toBe(true);
    });

    it("returns false when total spend equals or exceeds the period spend", () => {
      expect(needsLifetimeSpendBackfill(10, 10)).toBe(false);
      expect(needsLifetimeSpendBackfill(10, 12)).toBe(false);
    });

    it("treats a missing total spend as zero", () => {
      expect(needsLifetimeSpendBackfill(10, null)).toBe(true);
      expect(needsLifetimeSpendBackfill(10, undefined)).toBe(true);
      expect(needsLifetimeSpendBackfill(0, null)).toBe(false);
    });
  });

  it("should render the key's saved router fallbacks", async () => {
    vi.mocked(useAuthorized).mockReturnValue(baseUseAuthorizedMock);

    renderWithProviders(
      <KeyInfoView
        keyData={{ ...MOCK_KEY_DATA, router_settings: { num_retries: 2, fallbacks: [{ "gpt-4": ["gpt-4o"] }] } }}
        onClose={() => {}}
        keyId={"test-key-id"}
        onKeyDataUpdate={() => {}}
        teams={[]}
      />,
    );

    expect(await screen.findByText("Router Settings")).toBeInTheDocument();
    expect(screen.getByText("gpt-4")).toBeInTheDocument();
    expect(screen.getByText("gpt-4o")).toBeInTheDocument();
    expect(screen.getByText("Number of Retries: 2")).toBeInTheDocument();
  });

  it("should render tags", async () => {
    vi.mocked(useAuthorized).mockReturnValue(baseUseAuthorizedMock);

    renderWithProviders(
      <KeyInfoView
        keyData={MOCK_KEY_DATA}
        onClose={() => {}}
        keyId={"test-key-id"}
        onKeyDataUpdate={() => {}}
        teams={[]}
      />,
    );
    expect(await within(await screen.findByTestId("key-other-settings")).findByText("test-tag")).toBeInTheDocument();
  });

  it("lists each model alias the key routes to its target model", async () => {
    vi.mocked(useAuthorized).mockReturnValue(baseUseAuthorizedMock);

    renderWithProviders(
      <KeyInfoView
        keyData={{ ...MOCK_KEY_DATA, aliases: { "team-fast": "gpt-4o-mini", "team-smart": "gpt-4o" } }}
        onClose={() => {}}
        keyId={"test-key-id"}
        onKeyDataUpdate={() => {}}
        teams={[]}
      />,
    );
    const aliases = await screen.findByTestId("key-model-aliases");
    expect(aliases).toHaveTextContent("team-fast -> gpt-4o-mini");
    expect(aliases).toHaveTextContent("team-smart -> gpt-4o");
  });

  it("says no model aliases are configured for a key without aliases", async () => {
    vi.mocked(useAuthorized).mockReturnValue(baseUseAuthorizedMock);

    renderWithProviders(
      <KeyInfoView
        keyData={{ ...MOCK_KEY_DATA, aliases: {} }}
        onClose={() => {}}
        keyId={"test-key-id"}
        onKeyDataUpdate={() => {}}
        teams={[]}
      />,
    );
    expect(await screen.findByTestId("key-model-aliases")).toHaveTextContent("No model aliases configured");
  });

  it("should not render tags in metadata textarea", async () => {
    vi.mocked(useAuthorized).mockReturnValue(baseUseAuthorizedMock);

    const { container } = renderWithProviders(
      <KeyInfoView
        keyData={MOCK_KEY_DATA}
        onClose={() => {}}
        keyId={"test-key-id"}
        onKeyDataUpdate={() => {}}
        teams={[]}
      />,
    );
    await waitFor(() => {
      expect(screen.getByText("Metadata")).toBeInTheDocument();
      const metadataBlock = container.querySelector("pre");
      expect(metadataBlock).toBeInTheDocument();
      expect(metadataBlock?.textContent?.trim()).toBe("{}");
    });
  });

  it("should render the estimated output token settings from key metadata", async () => {
    vi.mocked(useAuthorized).mockReturnValue(baseUseAuthorizedMock);

    const keyData = {
      ...MOCK_KEY_DATA,
      metadata: {
        ...MOCK_KEY_DATA.metadata,
        default_estimated_output_tokens: 512,
        default_estimated_output_tokens_per_model: { "gpt-4": 4096 },
      },
    };
    renderWithProviders(
      <KeyInfoView keyData={keyData} onClose={() => {}} keyId={"test-key-id"} onKeyDataUpdate={() => {}} teams={[]} />,
    );

    expect(await screen.findByText("Estimated Output Tokens: 512")).toBeInTheDocument();
    expect(await screen.findByText('Estimated Output Tokens Per Model: {"gpt-4":4096}')).toBeInTheDocument();
  });

  it("should fall back to Default when no estimated output tokens are configured", async () => {
    vi.mocked(useAuthorized).mockReturnValue(baseUseAuthorizedMock);

    renderWithProviders(
      <KeyInfoView
        keyData={MOCK_KEY_DATA}
        onClose={() => {}}
        keyId={"test-key-id"}
        onKeyDataUpdate={() => {}}
        teams={[]}
      />,
    );

    expect(await screen.findByText("Estimated Output Tokens: Default")).toBeInTheDocument();
    expect(await screen.findByText("Estimated Output Tokens Per Model: Default")).toBeInTheDocument();
  });

  it("should allow proxy admin to modify key", async () => {
    vi.mocked(useTeams).mockReturnValue({
      teams: [],
      setTeams: vi.fn(),
    });

    vi.mocked(useAuthorized).mockReturnValue({
      ...baseUseAuthorizedMock,
      userId: "proxy-admin-user",
      userRole: "proxy_admin",
    });

    const keyData = { ...MOCK_KEY_DATA, user_id: "other-user-id" };
    renderWithProviders(
      <KeyInfoView keyData={keyData} onClose={() => {}} keyId={"test-key-id"} onKeyDataUpdate={() => {}} teams={[]} />,
    );

    await waitFor(() => {
      expect(screen.getByText("Regenerate key")).toBeInTheDocument();
    });
    await openMoreKeyActions();
    expect(await screen.findByRole("menuitem", { name: /delete key/i })).toBeInTheDocument();
  });

  it("should allow team admin to modify key", async () => {
    const teamId = "test-team-id";
    const teamAdminUserId = "team-admin-user";
    const mockTeam: Team = {
      team_id: teamId,
      team_alias: "Test Team",
      models: [],
      max_budget: null,
      budget_duration: null,
      tpm_limit: null,
      rpm_limit: null,
      organization_id: "org-1",
      created_at: "2025-01-01T00:00:00Z",
      keys: [],
      members_with_roles: [
        {
          user_id: teamAdminUserId,
          role: "admin",
        },
      ],
      spend: 0,
    };

    vi.mocked(useTeams).mockReturnValue({
      teams: [mockTeam],
      setTeams: vi.fn(),
    });

    vi.mocked(useAuthorized).mockReturnValue({
      ...baseUseAuthorizedMock,
      userId: teamAdminUserId,
      userRole: "user",
    });

    const keyData = { ...MOCK_KEY_DATA, team_id: teamId, user_id: "other-user-id" };
    renderWithProviders(
      <KeyInfoView keyData={keyData} onClose={() => {}} keyId={"test-key-id"} onKeyDataUpdate={() => {}} teams={[]} />,
    );

    await waitFor(() => {
      expect(screen.getByText("Regenerate key")).toBeInTheDocument();
    });
    await openMoreKeyActions();
    expect(await screen.findByRole("menuitem", { name: /delete key/i })).toBeInTheDocument();
  });

  it("should allow owner to modify their own key", async () => {
    vi.mocked(useTeams).mockReturnValue({
      teams: [],
      setTeams: vi.fn(),
    });

    vi.mocked(useAuthorized).mockReturnValue({
      ...baseUseAuthorizedMock,
      userId: "owner-user-id",
      userRole: "user",
    });

    const ownerUserId = "owner-user-id";
    const keyData = { ...MOCK_KEY_DATA, user_id: ownerUserId };
    renderWithProviders(
      <KeyInfoView keyData={keyData} onClose={() => {}} keyId={"test-key-id"} onKeyDataUpdate={() => {}} teams={[]} />,
    );

    await waitFor(() => {
      expect(screen.getByText("Regenerate key")).toBeInTheDocument();
    });
    await openMoreKeyActions();
    expect(await screen.findByRole("menuitem", { name: /delete key/i })).toBeInTheDocument();
  });

  it("should not allow other user to modify key", async () => {
    vi.mocked(useTeams).mockReturnValue({
      teams: [],
      setTeams: vi.fn(),
    });

    vi.mocked(useAuthorized).mockReturnValue({
      ...baseUseAuthorizedMock,
      userId: "other-user-id",
      userRole: "user",
    });

    const keyData = { ...MOCK_KEY_DATA, user_id: "owner-user-id" };
    renderWithProviders(
      <KeyInfoView keyData={keyData} onClose={() => {}} keyId={"test-key-id"} onKeyDataUpdate={() => {}} teams={[]} />,
    );

    await waitFor(() => {
      expect(screen.queryByText("Regenerate key")).not.toBeInTheDocument();
      expect(screen.queryByRole("button", { name: /more key actions/i })).not.toBeInTheDocument();
    });
  });

  it("should not allow Internal Viewer to modify key even if they own it", async () => {
    vi.mocked(useTeams).mockReturnValue({
      teams: [],
      setTeams: vi.fn(),
    });

    vi.mocked(useAuthorized).mockReturnValue({
      ...baseUseAuthorizedMock,
      userId: "internal-viewer-user-id",
      userRole: "Internal Viewer",
    });

    const ownerUserId = "internal-viewer-user-id";
    const keyData = { ...MOCK_KEY_DATA, user_id: ownerUserId };
    renderWithProviders(
      <KeyInfoView keyData={keyData} onClose={() => {}} keyId={"test-key-id"} onKeyDataUpdate={() => {}} teams={[]} />,
    );

    await waitFor(() => {
      expect(screen.queryByText("Regenerate key")).not.toBeInTheDocument();
      expect(screen.queryByRole("button", { name: /more key actions/i })).not.toBeInTheDocument();
    });
  });

  it("should handle case when teamsData exists but no team matches key team_id", async () => {
    const differentTeamId = "different-team-id";
    const mockTeam: Team = {
      team_id: differentTeamId,
      team_alias: "Different Team",
      models: [],
      max_budget: null,
      budget_duration: null,
      tpm_limit: null,
      rpm_limit: null,
      organization_id: "org-1",
      created_at: "2025-01-01T00:00:00Z",
      keys: [],
      members_with_roles: [
        {
          user_id: "team-admin-user",
          role: "admin",
        },
      ],
      spend: 0,
    };

    vi.mocked(useTeams).mockReturnValue({
      teams: [mockTeam],
      setTeams: vi.fn(),
    });

    vi.mocked(useAuthorized).mockReturnValue({
      ...baseUseAuthorizedMock,
      userId: "team-admin-user",
      userRole: "user",
    });

    const keyData = { ...MOCK_KEY_DATA, team_id: "non-matching-team-id", user_id: "other-user-id" };
    renderWithProviders(
      <KeyInfoView keyData={keyData} onClose={() => {}} keyId={"test-key-id"} onKeyDataUpdate={() => {}} teams={[]} />,
    );

    await waitFor(() => {
      expect(screen.queryByText("Regenerate key")).not.toBeInTheDocument();
      expect(screen.queryByRole("button", { name: /more key actions/i })).not.toBeInTheDocument();
    });
  });

  describe("entity links in the header", () => {
    const mockTeam: Team = {
      team_id: "linked-team-id",
      team_alias: "Linked Team",
      models: [],
      max_budget: null,
      budget_duration: null,
      tpm_limit: null,
      rpm_limit: null,
      organization_id: "org-1",
      created_at: "2025-01-01T00:00:00Z",
      keys: [],
      members_with_roles: [],
      spend: 0,
    };

    beforeEach(() => {
      vi.mocked(useTeams).mockReturnValue({ teams: [mockTeam], setTeams: vi.fn() });
      vi.mocked(useAuthorized).mockReturnValue(baseUseAuthorizedMock);
      vi.mocked(useModelAccessGroupNames).mockReturnValue(new Set());
    });

    it("links the key's team by alias, resolved from the teams list, to the team page", async () => {
      const keyData = { ...MOCK_KEY_DATA, team_id: "linked-team-id" };
      renderWithProviders(
        <KeyInfoView keyData={keyData} onClose={() => {}} keyId="test-key-id" onKeyDataUpdate={() => {}} teams={[]} />,
      );

      const teamLinks = await screen.findAllByRole("link", { name: "Linked Team" });
      expect(teamLinks.length).toBeGreaterThan(0);
      teamLinks.forEach((link) =>
        expect(link).toHaveAttribute("href", expect.stringContaining("/teams?team=linked-team-id")),
      );
    });

    it("links the key's user and creator to their user pages by id", async () => {
      const keyData = {
        ...MOCK_KEY_DATA,
        user_id: "owner-user-id",
        user_email: "owner@example.com",
        created_by: "creator-user-id",
        created_by_user: { user_id: "creator-user-id", user_email: "creator@example.com", user_alias: null },
      };
      renderWithProviders(
        <KeyInfoView keyData={keyData} onClose={() => {}} keyId="test-key-id" onKeyDataUpdate={() => {}} teams={[]} />,
      );

      expect(await screen.findByRole("link", { name: "owner@example.com" })).toHaveAttribute(
        "href",
        expect.stringContaining("/users?user=owner-user-id"),
      );
      expect(screen.getByRole("link", { name: "creator@example.com" })).toHaveAttribute(
        "href",
        expect.stringContaining("/users?user=creator-user-id"),
      );
    });

    it("links the key's organization by id, falling back to the team's organization", async () => {
      const keyData = { ...MOCK_KEY_DATA, team_id: "linked-team-id", organization_id: null };
      renderWithProviders(
        <KeyInfoView keyData={keyData} onClose={() => {}} keyId="test-key-id" onKeyDataUpdate={() => {}} teams={[]} />,
      );

      expect(await screen.findByRole("link", { name: "org-1" })).toHaveAttribute(
        "href",
        expect.stringContaining("/organizations?org=org-1"),
      );
    });

    it("links each model chip to the models page filtered to that model group", async () => {
      const keyData = { ...MOCK_KEY_DATA, models: ["gpt-4.1", "anthropic/*"] };
      renderWithProviders(
        <KeyInfoView keyData={keyData} onClose={() => {}} keyId="test-key-id" onKeyDataUpdate={() => {}} teams={[]} />,
      );

      expect(await screen.findByRole("link", { name: "gpt-4.1" })).toHaveAttribute(
        "href",
        expect.stringContaining("/models-and-endpoints?model_group=gpt-4.1"),
      );
      expect(screen.getByRole("link", { name: "anthropic/*" })).toHaveAttribute(
        "href",
        expect.stringContaining("/models-and-endpoints?model_group=anthropic%2F*"),
      );
    });

    it("links access-group model chips to the access-group filter", async () => {
      vi.mocked(useModelAccessGroupNames).mockReturnValue(new Set(["repro-access-group"]));
      const keyData = { ...MOCK_KEY_DATA, models: ["repro-access-group"] };
      renderWithProviders(
        <KeyInfoView keyData={keyData} onClose={() => {}} keyId="test-key-id" onKeyDataUpdate={() => {}} teams={[]} />,
      );

      expect(await screen.findByRole("link", { name: "repro-access-group" })).toHaveAttribute(
        "href",
        expect.stringMatching(/\?access_group=repro-access-group$/),
      );

      await userEvent.setup({ delay: null }).click(screen.getByRole("tab", { name: "Settings" }));
      const settings = await screen.findByRole("tabpanel", { name: "Settings" });
      expect(within(settings).getByRole("link", { name: "repro-access-group" })).toHaveAttribute(
        "href",
        expect.stringMatching(/\?access_group=repro-access-group$/),
      );
    });

    it("keeps access-group model chips unlinked while access-group names are loading", async () => {
      vi.mocked(useModelAccessGroupNames).mockReturnValue(undefined);
      const keyData = { ...MOCK_KEY_DATA, models: ["repro-access-group"] };
      renderWithProviders(
        <KeyInfoView keyData={keyData} onClose={() => {}} keyId="test-key-id" onKeyDataUpdate={() => {}} teams={[]} />,
      );

      expect(await screen.findAllByText("repro-access-group")).not.toHaveLength(0);
      expect(screen.queryByRole("link", { name: "repro-access-group" })).not.toBeInTheDocument();
    });

    it("keeps the all-proxy-models grant chip non-clickable", async () => {
      const keyData = { ...MOCK_KEY_DATA, models: ["all-proxy-models"] };
      renderWithProviders(
        <KeyInfoView keyData={keyData} onClose={() => {}} keyId="test-key-id" onKeyDataUpdate={() => {}} teams={[]} />,
      );

      expect((await screen.findAllByText("all-proxy-models")).length).toBeGreaterThan(0);
      expect(screen.queryByRole("link", { name: "all-proxy-models" })).not.toBeInTheDocument();
    });

    it("renders no team link when the key has no team", async () => {
      renderWithProviders(
        <KeyInfoView
          keyData={{ ...MOCK_KEY_DATA, team_id: null }}
          onClose={() => {}}
          keyId="test-key-id"
          onKeyDataUpdate={() => {}}
          teams={[]}
        />,
      );

      await screen.findByTestId("key-spend-card");
      expect(screen.queryByRole("link", { name: /team/i })).not.toBeInTheDocument();
    });
  });

  it("should call onClose when back button is clicked", async () => {
    vi.mocked(useAuthorized).mockReturnValue(baseUseAuthorizedMock);
    const onCloseMock = vi.fn();

    renderWithProviders(
      <KeyInfoView
        keyData={MOCK_KEY_DATA}
        onClose={onCloseMock}
        keyId={"test-key-id"}
        onKeyDataUpdate={() => {}}
        teams={[]}
      />,
    );

    await waitFor(() => {
      expect(screen.getByRole("button", { name: /back to keys/i })).toBeInTheDocument();
    });

    const backButton = screen.getByRole("button", { name: /back to keys/i });
    await userEvent.click(backButton);

    expect(onCloseMock).toHaveBeenCalledTimes(1);
  });

  describe("'Edit Settings' button visibility in the Settings tab", () => {
    const renderAndOpenSettingsTab = async (keyData = MOCK_KEY_DATA) => {
      renderWithProviders(
        <KeyInfoView keyData={keyData} onClose={() => {}} keyId="test-key-id" onKeyDataUpdate={() => {}} teams={[]} />,
      );
      await waitFor(() => {
        expect(screen.getByRole("tab", { name: /settings/i })).toBeInTheDocument();
      });
      await userEvent.click(screen.getByRole("tab", { name: /settings/i }));
    };

    it("should show the Edit Settings button when the user is a proxy admin for a key they do not own", async () => {
      vi.mocked(useAuthorized).mockReturnValue({
        ...baseUseAuthorizedMock,
        userId: "proxy-admin-user-id",
        userRole: "proxy_admin",
      });

      await renderAndOpenSettingsTab({ ...MOCK_KEY_DATA, user_id: "someone-else-id" });

      await userEvent.click(screen.getByRole("button", { name: /edit settings/i }));
      expect(await screen.findByTestId("key-edit-view-stub")).toBeInTheDocument();
      expect(editViewMocks.editingMemberKeyAsTeamAdmin).toBe(false);
    });

    it.each([true, false])("opens the edit form as view only %s for an admin session that is", async (isViewOnly) => {
      vi.mocked(useAuthorized).mockReturnValue({ ...baseUseAuthorizedMock, userRole: "Admin", isViewOnly });

      await renderAndOpenSettingsTab();

      await userEvent.click(screen.getByRole("button", { name: /edit settings/i }));
      expect(await screen.findByTestId("key-edit-view-stub")).toBeInTheDocument();
      expect(editViewMocks.isViewOnly).toBe(isViewOnly);
    });

    it("should show the Edit Settings button when the user is the key owner", async () => {
      vi.mocked(useAuthorized).mockReturnValue({
        ...baseUseAuthorizedMock,
        userId: "owner-user-id",
        userRole: "Internal User",
      });

      await renderAndOpenSettingsTab({ ...MOCK_KEY_DATA, user_id: "owner-user-id" });

      expect(screen.getByRole("button", { name: /edit settings/i })).toBeInTheDocument();
    });

    it("should not show the Edit Settings button when an Internal User does not own the key", async () => {
      vi.mocked(useAuthorized).mockReturnValue({
        ...baseUseAuthorizedMock,
        userId: "non-owner-user-id",
        userRole: "Internal User",
      });

      await renderAndOpenSettingsTab({ ...MOCK_KEY_DATA, user_id: "owner-user-id" });

      expect(screen.queryByRole("button", { name: /edit settings/i })).not.toBeInTheDocument();
    });

    it("should not show the Edit Settings button when the user is an Internal Viewer even if they own the key", async () => {
      vi.mocked(useAuthorized).mockReturnValue({
        ...baseUseAuthorizedMock,
        userId: "owner-user-id",
        userRole: "Internal Viewer",
      });

      await renderAndOpenSettingsTab({ ...MOCK_KEY_DATA, user_id: "owner-user-id" });

      expect(screen.queryByRole("button", { name: /edit settings/i })).not.toBeInTheDocument();
    });

    it("should show the Edit Settings button when the user is a team admin for the key's team", async () => {
      const teamId = "test-team-id";
      const teamAdminUserId = "team-admin-user";
      vi.mocked(useTeams).mockReturnValue({
        teams: [
          {
            team_id: teamId,
            team_alias: "Test Team",
            models: [],
            max_budget: null,
            budget_duration: null,
            tpm_limit: null,
            rpm_limit: null,
            organization_id: "org-1",
            created_at: "2025-01-01T00:00:00Z",
            keys: [],
            members_with_roles: [{ user_id: teamAdminUserId, role: "admin" }],
            spend: 0,
          },
        ],
        setTeams: vi.fn(),
      });
      vi.mocked(useAuthorized).mockReturnValue({
        ...baseUseAuthorizedMock,
        userId: teamAdminUserId,
        userRole: "user",
      });

      await renderAndOpenSettingsTab({ ...MOCK_KEY_DATA, team_id: teamId, user_id: "other-user-id" });

      await userEvent.click(screen.getByRole("button", { name: /edit settings/i }));
      expect(await screen.findByTestId("key-edit-view-stub")).toBeInTheDocument();
      expect(editViewMocks.editingMemberKeyAsTeamAdmin).toBe(true);
    });

    describe("for a user-role member of the key's team", () => {
      const teamId = "test-team-id";
      const memberUserId = "team-member-user";
      const ownerlessTeamKey = { ...MOCK_KEY_DATA, team_id: teamId, user_id: null } as unknown as typeof MOCK_KEY_DATA;
      const signInAsMemberOfTeamGranting = (teamMemberPermissions: string[]) => {
        vi.mocked(useTeams).mockReturnValue({
          teams: [
            {
              team_id: teamId,
              team_alias: "Test Team",
              models: [],
              max_budget: null,
              budget_duration: null,
              tpm_limit: null,
              rpm_limit: null,
              organization_id: "org-1",
              created_at: "2025-01-01T00:00:00Z",
              keys: [],
              members_with_roles: [{ user_id: memberUserId, role: "user" }],
              team_member_permissions: teamMemberPermissions,
              spend: 0,
            },
          ],
          setTeams: vi.fn(),
        });
        vi.mocked(useAuthorized).mockReturnValue({
          ...baseUseAuthorizedMock,
          userId: memberUserId,
          userRole: "Internal User",
        });
      };

      it("should open the edit form, and keep Regenerate hidden, when the team grants /key/update", async () => {
        signInAsMemberOfTeamGranting(["/key/info", "/key/update"]);

        await renderAndOpenSettingsTab(ownerlessTeamKey);

        expect(screen.queryByRole("button", { name: /regenerate/i })).not.toBeInTheDocument();
        await userEvent.click(screen.getByRole("button", { name: /edit settings/i }));
        expect(await screen.findByTestId("key-edit-view-stub")).toBeInTheDocument();
        expect(editViewMocks.editingMemberKeyAsTeamAdmin).toBe(false);
      });

      it("should offer Regenerate alone, and send only the grace period, when the team grants /key/regenerate", async () => {
        vi.mocked(regenerateKeyCall).mockClear();
        signInAsMemberOfTeamGranting(["/key/info", "/key/regenerate"]);

        await renderAndOpenSettingsTab(ownerlessTeamKey);

        expect(screen.queryByRole("button", { name: /edit settings/i })).not.toBeInTheDocument();
        expect(screen.queryByRole("button", { name: /more key actions/i })).not.toBeInTheDocument();
        await userEvent.click(screen.getByRole("button", { name: /regenerate key/i }));
        await userEvent.click(await screen.findByRole("button", { name: /^regenerate$/i }));
        await waitFor(() => expect(regenerateKeyCall).toHaveBeenCalledOnce());
        expect(vi.mocked(regenerateKeyCall).mock.calls[0][2]).toStrictEqual({ grace_period: "" });
      });

      it("should not show the Edit Settings button when the team does not grant /key/update", async () => {
        signInAsMemberOfTeamGranting(["/key/info"]);

        await renderAndOpenSettingsTab(ownerlessTeamKey);

        expect(screen.queryByRole("button", { name: /edit settings/i })).not.toBeInTheDocument();
      });
    });
  });

  it("should display guardrails when present", async () => {
    vi.mocked(useAuthorized).mockReturnValue(baseUseAuthorizedMock);

    const keyDataWithGuardrails = {
      ...MOCK_KEY_DATA,
      metadata: {
        ...MOCK_KEY_DATA.metadata,
        guardrails: ["guardrail-1", "guardrail-2"],
      },
    };

    renderWithProviders(
      <KeyInfoView
        keyData={keyDataWithGuardrails}
        onClose={() => {}}
        keyId={"test-key-id"}
        onKeyDataUpdate={() => {}}
        teams={[]}
      />,
    );

    const guardrails = await screen.findByTestId("key-guardrails-card");
    expect(within(guardrails).getByText("guardrail-1")).toBeInTheDocument();
    expect(within(guardrails).getByText("guardrail-2")).toBeInTheDocument();
  });

  it("should display policies when present", async () => {
    vi.mocked(useAuthorized).mockReturnValue(baseUseAuthorizedMock);

    const keyDataWithPolicies = {
      ...MOCK_KEY_DATA,
      metadata: {
        ...MOCK_KEY_DATA.metadata,
        policies: ["policy-1"],
      },
    };

    renderWithProviders(
      <KeyInfoView
        keyData={keyDataWithPolicies}
        onClose={() => {}}
        keyId={"test-key-id"}
        onKeyDataUpdate={() => {}}
        teams={[]}
      />,
    );

    const guardrails = await screen.findByTestId("key-guardrails-card");
    expect(within(guardrails).getByText("From policies")).toBeInTheDocument();
    expect(within(guardrails).getByText("policy-1")).toBeInTheDocument();
  });

  it("should display no key found message when keyData is undefined", async () => {
    vi.mocked(useAuthorized).mockReturnValue(baseUseAuthorizedMock);

    renderWithProviders(
      <KeyInfoView
        keyData={undefined}
        onClose={() => {}}
        keyId={"test-key-id"}
        onKeyDataUpdate={() => {}}
        teams={[]}
      />,
    );

    await waitFor(() => {
      expect(screen.getByText("Key not found")).toBeInTheDocument();
    });
  });

  describe("Reset Spend button visibility", () => {
    it("should show Reset Spend button for proxy admin", async () => {
      vi.mocked(useTeams).mockReturnValue({ teams: [], setTeams: vi.fn() });
      vi.mocked(useAuthorized).mockReturnValue({
        ...baseUseAuthorizedMock,
        userId: "proxy-admin-user",
        userRole: "proxy_admin",
      });

      renderWithProviders(
        <KeyInfoView
          keyData={MOCK_KEY_DATA}
          onClose={() => {}}
          keyId={"test-key-id"}
          onKeyDataUpdate={() => {}}
          teams={[]}
        />,
      );

      await openMoreKeyActions();
      expect(await screen.findByRole("menuitem", { name: /reset spend/i })).toBeInTheDocument();
    });

    it("should show Reset Spend button for team admin of key's team", async () => {
      const teamId = "test-team-id";
      const teamAdminUserId = "team-admin-user";
      const mockTeam: Team = {
        team_id: teamId,
        team_alias: "Test Team",
        models: [],
        max_budget: null,
        budget_duration: null,
        tpm_limit: null,
        rpm_limit: null,
        organization_id: "org-1",
        created_at: "2025-01-01T00:00:00Z",
        keys: [],
        members_with_roles: [{ user_id: teamAdminUserId, role: "admin" }],
        spend: 0,
      };

      vi.mocked(useTeams).mockReturnValue({ teams: [mockTeam], setTeams: vi.fn() });
      vi.mocked(useAuthorized).mockReturnValue({
        ...baseUseAuthorizedMock,
        userId: teamAdminUserId,
        userRole: "user",
      });

      const keyData = { ...MOCK_KEY_DATA, team_id: teamId, user_id: "other-user-id" };
      renderWithProviders(
        <KeyInfoView
          keyData={keyData}
          onClose={() => {}}
          keyId={"test-key-id"}
          onKeyDataUpdate={() => {}}
          teams={[]}
        />,
      );

      await openMoreKeyActions();
      expect(await screen.findByRole("menuitem", { name: /reset spend/i })).toBeInTheDocument();
    });

    it("should not show Reset Spend button for regular key owner", async () => {
      vi.mocked(useTeams).mockReturnValue({ teams: [], setTeams: vi.fn() });
      vi.mocked(useAuthorized).mockReturnValue({
        ...baseUseAuthorizedMock,
        userId: "owner-user-id",
        userRole: "user",
      });

      const keyData = { ...MOCK_KEY_DATA, user_id: "owner-user-id" };
      renderWithProviders(
        <KeyInfoView
          keyData={keyData}
          onClose={() => {}}
          keyId={"test-key-id"}
          onKeyDataUpdate={() => {}}
          teams={[]}
        />,
      );

      await openMoreKeyActions();
      expect(await screen.findByRole("menuitem", { name: /delete key/i })).toBeInTheDocument();
      expect(screen.queryByRole("menuitem", { name: /reset spend/i })).not.toBeInTheDocument();
    });
  });

  describe("Reset Spend modal flow", () => {
    it("should open confirmation modal when Reset Spend is clicked", async () => {
      vi.mocked(useTeams).mockReturnValue({ teams: [], setTeams: vi.fn() });
      vi.mocked(useAuthorized).mockReturnValue({
        ...baseUseAuthorizedMock,
        userId: "proxy-admin-user",
        userRole: "proxy_admin",
      });

      renderWithProviders(
        <KeyInfoView
          keyData={MOCK_KEY_DATA}
          onClose={() => {}}
          keyId={"test-key-id"}
          onKeyDataUpdate={() => {}}
          teams={[]}
        />,
      );

      await openMoreKeyActions();
      await userEvent.click(await screen.findByRole("menuitem", { name: /reset spend/i }));

      await waitFor(() => {
        expect(screen.getByText("Reset Key Spend")).toBeInTheDocument();
        expect(screen.getByRole("button", { name: /^reset$/i })).toBeInTheDocument();
      });
    });

    it("should call mutate with token on confirm", async () => {
      vi.mocked(useTeams).mockReturnValue({ teams: [], setTeams: vi.fn() });
      vi.mocked(useAuthorized).mockReturnValue({
        ...baseUseAuthorizedMock,
        userId: "proxy-admin-user",
        userRole: "proxy_admin",
      });

      const keyDataWithSpend = { ...MOCK_KEY_DATA, spend: 5.0 };
      renderWithProviders(
        <KeyInfoView
          keyData={keyDataWithSpend}
          onClose={() => {}}
          keyId={"test-key-id"}
          onKeyDataUpdate={() => {}}
          teams={[]}
        />,
      );

      await openMoreKeyActions();
      await userEvent.click(await screen.findByRole("menuitem", { name: /reset spend/i }));

      await waitFor(() => {
        expect(screen.getByText("Reset Key Spend")).toBeInTheDocument();
      });

      // Click the confirm button in the modal
      await userEvent.click(screen.getByRole("button", { name: /^reset$/i }));

      await waitFor(() => {
        expect(mockResetKeySpendMutate).toHaveBeenCalledWith(
          MOCK_KEY_DATA.token,
          expect.objectContaining({ onSuccess: expect.any(Function), onError: expect.any(Function) }),
        );
      });
    });
  });

  describe("premium metadata payload normalization", () => {
    const enterEditMode = async (keyData: KeyResponse) => {
      vi.mocked(useAuthorized).mockReturnValue({
        ...baseUseAuthorizedMock,
        userId: "proxy-admin-user",
        userRole: "proxy_admin",
      });
      renderWithProviders(
        <KeyInfoView keyData={keyData} onClose={() => {}} keyId="test-key-id" onKeyDataUpdate={() => {}} teams={[]} />,
      );
      await userEvent.click(screen.getByRole("tab", { name: /settings/i }));
      await userEvent.click(screen.getByRole("button", { name: /edit settings/i }));
      await waitFor(() => expect(editViewMocks.onSubmit).toBeDefined());
    };

    beforeEach(() => {
      editViewMocks.onSubmit = undefined;
      vi.mocked(keyUpdateCall).mockClear();
      vi.mocked(keyUpdateCall).mockResolvedValue({});
    });

    it.each([{ "067002ed-server": "build" }, "unreadable", "unavailable"] as const)(
      "saves a key whose account map reads %o without sending it back",
      async (stored) => {
        const keyData: KeyResponse = {
          ...MOCK_KEY_DATA,
          user_id: "proxy-admin-user",
          object_permission: { ...MOCK_KEY_DATA.object_permission, mcp_auth_profiles: stored },
        };

        await enterEditMode(keyData);
        await editViewMocks.onSubmit!({ key: keyData.token, token: keyData.token, vector_stores: ["store-1"] });

        expect(vi.mocked(keyUpdateCall).mock.calls.at(-1)?.[1].object_permission).toStrictEqual({
          ...MOCK_KEY_DATA.object_permission,
          vector_stores: ["store-1"],
        });
      },
    );

    it("should drop an empty policies field when the key previously had no policies", async () => {
      // Reproduces the real bug: after a successful /key/update, the response echoes
      // top-level `policies: []` into client state. Without stripping, the next save
      // resends `[]` and trips the premium gate in prepare_metadata_fields.
      const keyData: KeyResponse = {
        ...MOCK_KEY_DATA,
        user_id: "proxy-admin-user",
        metadata: {},
        policies: [],
      } as KeyResponse;

      await enterEditMode(keyData);
      await editViewMocks.onSubmit!({ key: keyData.token, token: keyData.token, policies: [] });

      expect(keyUpdateCall).toHaveBeenCalledWith(
        expect.anything(),
        expect.not.objectContaining({ policies: expect.anything() }),
      );
    });

    it("should keep an empty policies field when the key previously had policies set", async () => {
      // Premium users must still be able to clear existing policies by sending `[]`.
      const keyData: KeyResponse = {
        ...MOCK_KEY_DATA,
        user_id: "proxy-admin-user",
        metadata: { policies: ["existing-policy"] },
        policies: ["existing-policy"],
      } as KeyResponse;

      await enterEditMode(keyData);
      await editViewMocks.onSubmit!({ key: keyData.token, token: keyData.token, policies: [] });

      expect(keyUpdateCall).toHaveBeenCalledWith(expect.anything(), expect.objectContaining({ policies: [] }));
    });

    it("should keep an empty policies field when the previous value lives only at the top level of keyData", async () => {
      // Defensive: some premium fields may be present at the top level but not
      // mirrored into metadata. A genuine clear must still be forwarded.
      const keyData: KeyResponse = {
        ...MOCK_KEY_DATA,
        user_id: "proxy-admin-user",
        metadata: {},
        policies: ["existing-policy"],
      } as KeyResponse;

      await enterEditMode(keyData);
      await editViewMocks.onSubmit!({ key: keyData.token, token: keyData.token, policies: [] });

      expect(keyUpdateCall).toHaveBeenCalledWith(expect.anything(), expect.objectContaining({ policies: [] }));
    });

    it("puts the key identifier and an explicit null max_budget on the wire when the edit view hands over a cleared budget", async () => {
      await enterEditMode({ ...MOCK_KEY_DATA, user_id: "proxy-admin-user" } as KeyResponse);
      await editViewMocks.onSubmit!({ token: MOCK_KEY_DATA.token, max_budget: "" });

      expect(keyUpdateCall).toHaveBeenCalledWith(
        expect.anything(),
        expect.objectContaining({ key: "test-token-123", max_budget: null }),
      );
    });
  });

  describe("MCP tool permissions on save", () => {
    const KEY_WITH_TOOL_PERMISSIONS: KeyResponse = {
      ...MOCK_KEY_DATA,
      user_id: "proxy-admin-user",
      object_permission: {
        ...MOCK_KEY_DATA.object_permission,
        mcp_servers: ["srv-1", "srv-2"],
        mcp_access_groups: [],
        mcp_tool_permissions: { "srv-1": ["read"], "srv-2": ["write"] },
      },
    } as KeyResponse;

    const enterEditMode = async (keyData: KeyResponse) => {
      vi.mocked(useAuthorized).mockReturnValue({
        ...baseUseAuthorizedMock,
        userId: "proxy-admin-user",
        userRole: "proxy_admin",
      });
      renderWithProviders(
        <KeyInfoView keyData={keyData} onClose={() => {}} keyId="test-key-id" onKeyDataUpdate={() => {}} teams={[]} />,
      );
      await userEvent.click(screen.getByRole("tab", { name: /settings/i }));
      await userEvent.click(screen.getByRole("button", { name: /edit settings/i }));
      await waitFor(() => expect(editViewMocks.onSubmit).toBeDefined());
    };

    const submittedToolPermissions = () => {
      const payload = vi.mocked(keyUpdateCall).mock.calls.at(-1)?.[1] as Record<string, any>;
      return payload.object_permission.mcp_tool_permissions;
    };

    beforeEach(() => {
      editViewMocks.onSubmit = undefined;
      vi.mocked(keyUpdateCall).mockClear();
      vi.mocked(keyUpdateCall).mockResolvedValue({});
      vi.mocked(useMCPServers).mockReturnValue({ data: MCP_CATALOG } as unknown as ReturnType<typeof useMCPServers>);
      vi.mocked(useMCPToolsets).mockReturnValue({ data: MCP_TOOLSETS } as unknown as ReturnType<typeof useMCPToolsets>);
    });

    it("drops the allowlist of every deselected server instead of leaving it entitled", async () => {
      await enterEditMode(KEY_WITH_TOOL_PERMISSIONS);
      await editViewMocks.onSubmit!({
        key: KEY_WITH_TOOL_PERMISSIONS.token,
        token: KEY_WITH_TOOL_PERMISSIONS.token,
        mcp_servers_and_groups: { servers: [], accessGroups: [], toolsets: [] },
        mcp_tool_permissions: { "srv-1": ["read"], "srv-2": ["write"] },
      });

      expect(submittedToolPermissions()).toEqual({});
    });

    it("drops only the deselected server and keeps the one still granted", async () => {
      await enterEditMode(KEY_WITH_TOOL_PERMISSIONS);
      await editViewMocks.onSubmit!({
        key: KEY_WITH_TOOL_PERMISSIONS.token,
        token: KEY_WITH_TOOL_PERMISSIONS.token,
        mcp_servers_and_groups: { servers: ["srv-1"], accessGroups: [], toolsets: [] },
        mcp_tool_permissions: { "srv-1": ["read"], "srv-2": ["write"] },
      });

      expect(submittedToolPermissions()).toEqual({ "srv-1": ["read"] });
    });

    it("keeps an allowlist whose server is reachable through a retained access group", async () => {
      await enterEditMode(KEY_WITH_TOOL_PERMISSIONS);
      await editViewMocks.onSubmit!({
        key: KEY_WITH_TOOL_PERMISSIONS.token,
        token: KEY_WITH_TOOL_PERMISSIONS.token,
        mcp_servers_and_groups: { servers: [], accessGroups: ["ops_readonly"], toolsets: [] },
        mcp_tool_permissions: { "srv-2": ["write"] },
      });

      expect(submittedToolPermissions()).toEqual({ "srv-2": ["write"] });
    });

    it("drops an allowlist the retained access group does not reach", async () => {
      await enterEditMode(KEY_WITH_TOOL_PERMISSIONS);
      await editViewMocks.onSubmit!({
        key: KEY_WITH_TOOL_PERMISSIONS.token,
        token: KEY_WITH_TOOL_PERMISSIONS.token,
        mcp_servers_and_groups: { servers: [], accessGroups: ["ops_readonly"], toolsets: [] },
        mcp_tool_permissions: { "srv-1": ["read"], "srv-2": ["write"] },
      });

      expect(submittedToolPermissions()).toEqual({ "srv-2": ["write"] });
    });

    it("drops an allowlist the retained toolset does not cover", async () => {
      await enterEditMode(KEY_WITH_TOOL_PERMISSIONS);
      await editViewMocks.onSubmit!({
        key: KEY_WITH_TOOL_PERMISSIONS.token,
        token: KEY_WITH_TOOL_PERMISSIONS.token,
        mcp_servers_and_groups: { servers: [], accessGroups: [], toolsets: ["ts-1"] },
        mcp_tool_permissions: { "srv-1": ["read"], "srv-2": ["write"] },
      });

      expect(submittedToolPermissions()).toEqual({ "srv-2": ["write"] });
    });

    it("refuses to save a permission change while a selected toolset is unresolvable", async () => {
      vi.mocked(useMCPToolsets).mockReturnValue({ data: undefined } as unknown as ReturnType<typeof useMCPToolsets>);
      await enterEditMode(KEY_WITH_TOOL_PERMISSIONS);
      await editViewMocks.onSubmit!({
        key: KEY_WITH_TOOL_PERMISSIONS.token,
        token: KEY_WITH_TOOL_PERMISSIONS.token,
        mcp_servers_and_groups: { servers: [], accessGroups: [], toolsets: ["ts-1"] },
        mcp_tool_permissions: { "srv-1": ["read"], "srv-2": ["write"] },
      });

      expect(keyUpdateCall).not.toHaveBeenCalled();
    });

    it("resolves a name-keyed allowlist against the server catalog", async () => {
      await enterEditMode(KEY_WITH_TOOL_PERMISSIONS);
      await editViewMocks.onSubmit!({
        key: KEY_WITH_TOOL_PERMISSIONS.token,
        token: KEY_WITH_TOOL_PERMISSIONS.token,
        mcp_servers_and_groups: { servers: ["srv-1"], accessGroups: [], toolsets: [] },
        mcp_tool_permissions: { deploy_tracker: ["read"], incident_log: ["write"] },
      });

      expect(submittedToolPermissions()).toEqual({ deploy_tracker: ["read"] });
    });

    it("clears every allowlist when the admin picks the no-MCP-servers sentinel", async () => {
      await enterEditMode(KEY_WITH_TOOL_PERMISSIONS);
      await editViewMocks.onSubmit!({
        key: KEY_WITH_TOOL_PERMISSIONS.token,
        token: KEY_WITH_TOOL_PERMISSIONS.token,
        mcp_servers_and_groups: { servers: ["no-mcp-servers"], accessGroups: [], toolsets: [] },
        mcp_tool_permissions: { "srv-1": ["read"], "srv-2": ["write"] },
      });

      expect(submittedToolPermissions()).toEqual({});
    });

    it("keeps every allowlist when the admin grants all proxy servers", async () => {
      await enterEditMode(KEY_WITH_TOOL_PERMISSIONS);
      await editViewMocks.onSubmit!({
        key: KEY_WITH_TOOL_PERMISSIONS.token,
        token: KEY_WITH_TOOL_PERMISSIONS.token,
        mcp_servers_and_groups: { servers: ["all-proxy-mcpservers"], accessGroups: [], toolsets: [] },
        mcp_tool_permissions: { "srv-1": ["read"], "srv-2": ["write"] },
      });

      expect(submittedToolPermissions()).toEqual({ "srv-1": ["read"], "srv-2": ["write"] });
    });

    it("refuses to save a permission change it cannot compute without the server catalog", async () => {
      vi.mocked(useMCPServers).mockReturnValue({ data: undefined } as ReturnType<typeof useMCPServers>);
      await enterEditMode(KEY_WITH_TOOL_PERMISSIONS);
      await editViewMocks.onSubmit!({
        key: KEY_WITH_TOOL_PERMISSIONS.token,
        token: KEY_WITH_TOOL_PERMISSIONS.token,
        mcp_servers_and_groups: { servers: [], accessGroups: [], toolsets: [] },
        mcp_tool_permissions: { "srv-1": ["read"], "srv-2": ["write"] },
      });

      expect(keyUpdateCall).not.toHaveBeenCalled();
    });

    it("preserves a vector-store edit made in the same save", async () => {
      await enterEditMode(KEY_WITH_TOOL_PERMISSIONS);
      await editViewMocks.onSubmit!({
        key: KEY_WITH_TOOL_PERMISSIONS.token,
        token: KEY_WITH_TOOL_PERMISSIONS.token,
        vector_stores: ["vs-1"],
        mcp_servers_and_groups: { servers: ["srv-1"], accessGroups: [], toolsets: [] },
        mcp_tool_permissions: { "srv-1": ["read"] },
      });

      const payload = vi.mocked(keyUpdateCall).mock.calls.at(-1)?.[1] as Record<string, any>;
      expect(payload.object_permission.vector_stores).toEqual(["vs-1"]);
    });
  });

  describe("delete flow", () => {
    it("invalidates the keys list query after a successful delete so active filters survive (LIT-4080)", async () => {
      const invalidateSpy = vi.spyOn(QueryClient.prototype, "invalidateQueries");
      vi.mocked(useAuthorized).mockReturnValue({
        ...baseUseAuthorizedMock,
        userId: "proxy-admin-user",
        userRole: "proxy_admin",
      });

      renderWithProviders(
        <KeyInfoView
          keyData={MOCK_KEY_DATA}
          onClose={() => {}}
          keyId="test-key-id"
          onKeyDataUpdate={() => {}}
          teams={[]}
        />,
      );

      await openMoreKeyActions();
      await userEvent.click(await screen.findByRole("menuitem", { name: /delete key/i }));

      const confirmInput = await screen.findByPlaceholderText(MOCK_KEY_DATA.key_alias);
      await userEvent.type(confirmInput, MOCK_KEY_DATA.key_alias);
      await userEvent.click(screen.getByRole("button", { name: /^delete$/i }));

      await waitFor(() => {
        expect(keyDeleteCall).toHaveBeenCalledWith("test-token", MOCK_KEY_DATA.token);
        expect(invalidateSpy).toHaveBeenCalledWith({ queryKey: ["keys", "list"] });
      });

      invalidateSpy.mockRestore();
    });
  });

  describe("regenerate on a German-locale browser", () => {
    const isoLikeLocaleString = vi.mocked(Date.prototype.toLocaleString).getMockImplementation();
    const numericDateTime: Intl.DateTimeFormatOptions = {
      year: "numeric",
      month: "numeric",
      day: "numeric",
      hour: "numeric",
      minute: "numeric",
      second: "numeric",
    };
    const germanDateTime = new Intl.DateTimeFormat("de-DE", numericDateTime);

    beforeEach(() => {
      vi.useFakeTimers({ toFake: ["Date"] });
      vi.setSystemTime(new Date("2026-01-20T12:00:00Z"));
      vi.mocked(Date.prototype.toLocaleString).mockImplementation(function (this: Date) {
        return germanDateTime.format(this);
      });
    });

    afterEach(() => {
      vi.useRealTimers();
      if (isoLikeLocaleString) {
        vi.mocked(Date.prototype.toLocaleString).mockImplementation(isoLikeLocaleString);
      }
    });

    it("shows the regeneration time as the key's created time", async () => {
      vi.mocked(useAuthorized).mockReturnValue({
        ...baseUseAuthorizedMock,
        userId: "proxy-admin-user",
        userRole: "proxy_admin",
      });
      renderWithProviders(
        <KeyInfoView
          keyData={MOCK_KEY_DATA}
          onClose={() => {}}
          keyId="test-key-id"
          onKeyDataUpdate={() => {}}
          teams={[]}
        />,
      );

      await userEvent.click(await screen.findByRole("button", { name: "Regenerate key" }));
      await userEvent.click(await screen.findByRole("button", { name: "Regenerate" }));
      await waitFor(() => expect(regenerateKeyCall).toHaveBeenCalled());
      await userEvent.keyboard("{Escape}");
      await userEvent.click(screen.getByRole("tab", { name: "Settings" }));

      const settings = within(screen.getByRole("tabpanel"));
      const lastRegenerated = within(settings.getByText("Last Regenerated").parentElement!).getByText(/ at /);
      expect(lastRegenerated).toHaveTextContent("2026");
      expect(settings.getByText("Created").nextElementSibling).toHaveTextContent(lastRegenerated.textContent!);
    });

    it("hands the parent the regeneration time as an ISO timestamp", async () => {
      vi.mocked(useAuthorized).mockReturnValue({
        ...baseUseAuthorizedMock,
        userId: "proxy-admin-user",
        userRole: "proxy_admin",
      });
      const onKeyDataUpdate = vi.fn();
      renderWithProviders(
        <KeyInfoView
          keyData={MOCK_KEY_DATA}
          onClose={() => {}}
          keyId="test-key-id"
          onKeyDataUpdate={onKeyDataUpdate}
          teams={[]}
        />,
      );

      await userEvent.click(await screen.findByRole("button", { name: "Regenerate key" }));
      await userEvent.click(await screen.findByRole("button", { name: "Regenerate" }));
      await waitFor(() => expect(regenerateKeyCall).toHaveBeenCalled());
      await userEvent.keyboard("{Escape}");

      expect(onKeyDataUpdate).toHaveBeenCalledWith(
        expect.objectContaining({ token: "regenerated-token", created_at: "2026-01-20T12:00:00.000Z" }),
      );
    });
  });
});
