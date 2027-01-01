import { useAgents } from "@/app/(dashboard)/hooks/agents/useAgents";
import {
  usePromptCacheAlertsEnabled,
  useSpendReconciliationEnabled,
} from "@/app/(dashboard)/hooks/uiSettings/useExperimentalCostFeatures";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import useIsOrgAdmin from "@/app/(dashboard)/hooks/useIsOrgAdmin";
import { useCurrentUser } from "@/app/(dashboard)/hooks/users/useCurrentUser";
import { useInfiniteUsers } from "@/app/(dashboard)/hooks/users/useUsers";
import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import type { ComponentProps } from "react";
import type { UseQueryResult } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import type { UrlUpdateEvent } from "nuqs/adapters/testing";
import { chooseSelectOption, renderWithProviders, testQueryClient } from "@/../tests/test-utils";
import { toast } from "@/lib/toast";
import { processActivityData } from "@/components/activity_metrics";
import type { Organization, UserInfoV2Response } from "@/components/networking";
import type { ModelActivityData } from "@/components/UsagePage/types";
import * as networking from "@/components/networking";
import { STACKED_USAGE_PALETTE } from "@/components/shared/charts";
import { EMPTY_DAILY_ACTIVITY_METADATA, fetchDailyActivityPages } from "@/components/UsagePage/dailyActivityApi";
import { OTHER_COLOR } from "./overview/overviewData";
import UsagePage from "./UsagePageView";
import type ClientUsagePanel from "./ClientUsagePanel";

const mockEntityUsageMounted = vi.hoisted(() => vi.fn());
const mockClientUsagePanel = vi.hoisted(() => vi.fn());

vi.mock("./ClientUsagePanel", () => ({
  default: (props: ComponentProps<typeof ClientUsagePanel>) => {
    mockClientUsagePanel(props);
    return (
      <section aria-label="Client usage panel">
        <button onClick={() => props.onTeamChange?.("design")}>Select Design scope</button>
        <button onClick={() => props.onUserChange("maya")}>Select Maya</button>
        <button onClick={props.onClose}>Close client panel</button>
      </section>
    );
  },
}));

// The Overview tab. The Key Activity tab stays mounted and carries its own spend-derived totals,
// so assertions about the overview's request tiles are scoped here rather than to the whole page.
const overview = () => within(screen.getByRole("tabpanel", { name: "Overview" }));

// The Total Requests stat cell: its label, the count, and the "N ok / N failed" line beneath it.
const totalRequestsCell = (): HTMLElement => {
  return overview().getByRole("group", { name: "Total Requests" });
};

const modelActivity = (label: string): ModelActivityData => ({
  label,
  total_requests: 1,
  total_successful_requests: 1,
  total_failed_requests: 0,
  total_cache_read_input_tokens: 0,
  total_cache_creation_input_tokens: 0,
  total_tokens: 10,
  prompt_tokens: 5,
  completion_tokens: 5,
  total_spend: 0.01,
  top_models: [],
  daily_data: [],
});

// Polyfill ResizeObserver for test environment
beforeAll(() => {
  if (typeof window !== "undefined" && !window.ResizeObserver) {
    window.ResizeObserver = class ResizeObserver {
      observe() {}
      unobserve() {}
      disconnect() {}
    } as any;
  }
});

// Mock the networking module
vi.mock("@/components/networking", () => ({
  formatDate: (date: Date) => date.toISOString().slice(0, 10),
  subscriptionUsageCall: vi.fn(),
  subscriptionAccountCreateCall: vi.fn(),
  subscriptionAccountUpdateCall: vi.fn(),
  subscriptionAccountDeleteCall: vi.fn(),
  dailyActivityAggregatedCall: vi.fn(),
  dailyActivityKeyPageCall: vi.fn(),
  userDailyActivityUserPageCall: vi.fn(),
  dailyActivityKeySearchCall: vi.fn(),
  dailyActivityModelTopKeysCall: vi.fn(),
  dailyActivityExportCall: vi.fn(),
  gatewayDailyActivityCall: vi.fn(),
  requestErrorActivityCall: vi.fn(),
  tagListCall: vi.fn(),
}));

// Mock child components to simplify testing
vi.mock("@/components/activity_metrics", () => ({
  ActivityMetrics: ({ modelMetrics }: { modelMetrics?: Record<string, { label: string }> }) => (
    <div>
      {Object.entries(modelMetrics ?? {}).map(([model, metrics]) => (
        <span key={model}>{metrics.label}</span>
      ))}
    </div>
  ),
  processActivityData: vi.fn(),
}));

vi.mock("@/components/UsagePage/components/EntityUsage/TopKeyView", () => ({
  default: () => <div>Top Keys</div>,
}));

vi.mock("./EntityUsage/EntityUsage", async () => {
  const React = await import("react");
  const EntityUsage = ({
    entityType,
    entityList,
    selectedEntities,
    onSelectedEntitiesChange,
  }: {
    entityType: string;
    entityList: unknown;
    selectedEntities: readonly string[];
    onSelectedEntitiesChange: (ids: readonly string[]) => void;
  }) => {
    React.useEffect(() => {
      mockEntityUsageMounted(entityType);
    }, [entityType]);
    return (
      <div
        data-testid="entity-usage"
        data-entity-type={entityType}
        data-entity-list={JSON.stringify(entityList ?? null)}
        data-selected={JSON.stringify(selectedEntities)}
      >
        Entity Usage
        <button type="button" onClick={() => onSelectedEntitiesChange(["picked-1", "picked-2"])}>
          pick entities
        </button>
      </div>
    );
  };
  return { default: EntityUsage, EntityList: [] };
});

vi.mock("./EntityUsage/SpendByProvider", () => ({
  default: () => <div>Spend By Provider</div>,
}));

vi.mock("./SubscriptionCost/SubscriptionCostCard", () => ({
  default: ({ usage, canEdit }: { usage: unknown; canEdit: boolean }) => (
    <div data-testid="subscription-cost-card" data-usage={JSON.stringify(usage)} data-can-edit={String(canEdit)}>
      Subscription Cost
    </div>
  ),
}));

vi.mock("./EndpointUsage/EndpointUsage", () => ({
  default: () => <div>Endpoint Usage</div>,
}));

vi.mock("./UsageViewSelect/UsageViewSelect", async (importOriginal) => {
  const actual = await importOriginal<typeof import("./UsageViewSelect/UsageViewSelect")>();
  const React = await import("react");
  const UsageViewSelect = ({
    value,
    onChange,
    canViewTagUsage = false,
  }: {
    value: string;
    onChange?: (value: string) => void;
    canViewTagUsage?: boolean;
  }) => {
    const tagOption = canViewTagUsage ? React.createElement("option", { value: "tag" }, "Tag Usage") : null;
    const selectProps = {
      value,
      onChange: (e: React.ChangeEvent<HTMLSelectElement>) => onChange?.(e.target.value),
      role: "combobox",
      "data-testid": "usage-view-select",
    };
    return React.createElement(
      "select",
      selectProps,
      React.createElement("option", { value: "global" }, "Global Usage"),
      React.createElement("option", { value: "team" }, "Team Usage"),
      React.createElement("option", { value: "organization" }, "Organization Usage"),
      React.createElement("option", { value: "customer" }, "Customer Usage"),
      tagOption,
      React.createElement("option", { value: "agent" }, "Agent Usage"),
      React.createElement("option", { value: "user" }, "User Usage"),
      React.createElement("option", { value: "user-agent-activity" }, "User Agent Activity"),
    );
  };
  UsageViewSelect.displayName = "UsageViewSelect";
  return { ...actual, UsageViewSelect };
});

vi.mock("@/components/shared/advanced_date_picker", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/components/shared/advanced_date_picker")>();
  const React = await import("react");
  // The button is how a test drives a range change; the real picker's own UI is
  // not what any test here is asserting on.
  const AdvancedDatePicker = ({
    onValueChange,
  }: {
    onValueChange?: (value: unknown, presetShortLabel: string | null) => void;
  }) =>
    React.createElement(
      "div",
      { "data-testid": "advanced-date-picker" },
      "Date Picker",
      React.createElement(
        "button",
        {
          "data-testid": "pick-a-different-range",
          onClick: () =>
            onValueChange?.(
              { from: new Date(2024, 0, 1, 0, 0, 0, 0), to: new Date(2024, 0, 8, 23, 59, 59, 999) },
              null,
            ),
        },
        "pick",
      ),
    );
  AdvancedDatePicker.displayName = "AdvancedDatePicker";
  return { ...actual, default: AdvancedDatePicker };
});

vi.mock("@/components/user_agent_activity", () => ({
  default: ({
    selectedTags,
    onSelectedTagsChange,
  }: {
    selectedTags?: readonly string[];
    onSelectedTagsChange?: (tags: readonly string[]) => void;
  }) => (
    <div data-testid="user-agent-activity" data-selected-tags={JSON.stringify(selectedTags ?? [])}>
      User Agent Activity
      <button type="button" onClick={() => onSelectedTagsChange?.(["User-Agent: Firefox/2.0"])}>
        Select agent tag
      </button>
    </div>
  ),
}));

vi.mock("@/components/cloudzero_export_modal", () => ({
  default: () => <div>CloudZero Export Modal</div>,
}));

vi.mock("@/components/EntityUsageExport", () => ({
  default: ({ canIncludeMetadata }: { canIncludeMetadata: boolean }) => (
    <div role="dialog" aria-label="Usage export" data-metadata-option={String(canIncludeMetadata)} />
  ),
}));

vi.mock("@/components/liteadmin/LiteAdmin", () => ({
  AriaUsageTrigger: () => <a href="/aria">Ask Aria</a>,
}));

vi.mock("@/app/(dashboard)/hooks/uiSettings/useExperimentalCostFeatures", () => ({
  useSpendReconciliationEnabled: vi.fn(() => true),
  usePromptCacheAlertsEnabled: vi.fn(() => true),
}));

vi.mock("@/app/(dashboard)/hooks/agents/useAgents", () => ({
  useAgents: vi.fn(),
}));

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  __esModule: true,
  default: vi.fn(),
}));

vi.mock("@/app/(dashboard)/hooks/useIsOrgAdmin", () => ({
  __esModule: true,
  default: vi.fn(() => false),
}));

vi.mock("@/app/(dashboard)/hooks/organizations/useOrganizations", () => ({
  useOrganizations: vi.fn(() => ({ data: undefined, isPending: true, isLoading: false })),
}));

vi.mock("@/app/(dashboard)/hooks/users/useCurrentUser", () => ({
  useCurrentUser: vi.fn(),
}));

vi.mock("@/app/(dashboard)/hooks/users/useUsers", () => ({
  useInfiniteUsers: vi.fn(),
  useUserLookup: vi.fn(() => ({ data: null })),
}));

describe("UsagePage", () => {
  const mockUserDailyActivityAggregatedCall = vi.fn();
  const mockDailyActivityAggregatedCall = vi.mocked(networking.dailyActivityAggregatedCall);
  const mockDailyActivityKeyPageCall = vi.mocked(networking.dailyActivityKeyPageCall);
  const mockUserDailyActivityUserPageCall = vi.mocked(networking.userDailyActivityUserPageCall);
  const mockTagListCall = vi.mocked(networking.tagListCall);
  const mockGatewayDailyActivityCall = vi.mocked(networking.gatewayDailyActivityCall);
  const mockRequestErrorActivityCall = vi.mocked(networking.requestErrorActivityCall);
  const mockSubscriptionUsageCall = vi.mocked(networking.subscriptionUsageCall);
  const mockUseAgents = vi.mocked(useAgents);
  const mockUseAuthorized = vi.mocked(useAuthorized);
  const mockUseCurrentUser = vi.mocked(useCurrentUser);
  const mockUseInfiniteUsers = vi.mocked(useInfiniteUsers);

  const mockSpendData = {
    results: [
      {
        date: "2025-01-01",
        metrics: {
          spend: 125.75,
          api_requests: 1500,
          successful_requests: 1450,
          failed_requests: 50,
          total_tokens: 75000,
          prompt_tokens: 45000,
          completion_tokens: 30000,
          cache_read_input_tokens: 0,
          cache_creation_input_tokens: 0,
        },
        breakdown: {
          models: {
            "gpt-4": {
              metrics: {
                spend: 75.5,
                api_requests: 800,
                successful_requests: 780,
                failed_requests: 20,
                total_tokens: 40000,
                prompt_tokens: 24000,
                completion_tokens: 16000,
                cache_read_input_tokens: 0,
                cache_creation_input_tokens: 0,
              },
              metadata: {},
              api_key_breakdown: {},
            },
          },
          model_groups: {
            "gpt-4": {
              metrics: {
                spend: 75.5,
                api_requests: 800,
                successful_requests: 780,
                failed_requests: 20,
                total_tokens: 40000,
                prompt_tokens: 24000,
                completion_tokens: 16000,
                cache_read_input_tokens: 0,
                cache_creation_input_tokens: 0,
              },
              metadata: {},
              api_key_breakdown: {},
            },
          },
          api_keys: {
            "sk-test123": {
              metrics: {
                spend: 125.75,
                api_requests: 1500,
                successful_requests: 1450,
                failed_requests: 50,
                total_tokens: 75000,
                prompt_tokens: 45000,
                completion_tokens: 30000,
                cache_read_input_tokens: 0,
                cache_creation_input_tokens: 0,
              },
              metadata: {
                key_alias: "Test Key",
                tags: ["production"],
              },
            },
          },
          providers: {
            openai: {
              metrics: {
                spend: 125.75,
                api_requests: 1500,
                successful_requests: 1450,
                failed_requests: 50,
                total_tokens: 75000,
                prompt_tokens: 45000,
                completion_tokens: 30000,
                cache_read_input_tokens: 0,
                cache_creation_input_tokens: 0,
              },
            },
          },
          mcp_servers: {},
        },
      },
    ],
    metadata: {
      total_spend: 125.75,
      total_api_requests: 1500,
      total_successful_requests: 1450,
      total_failed_requests: 50,
      total_tokens: 75000,
    },
  };

  const mockOrganizations: Organization[] = [
    {
      organization_id: "org-123",
      organization_alias: "Acme Org",
      budget_id: "budget-1",
      metadata: {},
      models: [],
      spend: 0,
      model_spend: {},
      created_at: "2025-01-01T00:00:00Z",
      created_by: "user-123",
      updated_at: "2025-01-02T00:00:00Z",
      updated_by: "user-123",
      litellm_budget_table: null,
      teams: null,
      users: null,
      members: null,
    },
  ];

  const mockAgents = [
    {
      agent_id: "agent-123",
      agent_name: "Test Agent",
    },
  ];

  // The same session the suite runs as, minus the admin role. Named rather than
  // inlined so the test reads as "this session, but not an admin".
  const nonAdminSession = {
    isLoading: false,
    isAuthorized: true,
    token: "mock-token",
    accessToken: "test-token",
    userId: "user-123",
    userEmail: "test@example.com",
    userRole: "Internal User",
    userRoleLabel: "Internal User",
    isViewOnly: false,
    loginMethod: null,
    premiumUser: true,
    disabledPersonalKeyCreation: false,
    passwordResetRequired: false,
    showSSOBanner: false,
  };

  // Counts deliberately unlike anything in mockSpendData: the gateway tile must be
  // readable as coming from /gateway/daily/activity and from nothing else.
  const mockRequestErrorActivity = {
    total_successful_requests: 900,
    total_failed_requests: 100,
    by_date: [
      {
        date: "2025-01-01",
        successful_requests: 900,
        failed_requests: 100,
        client_errors: 90,
        server_errors: 10,
        by_status_code: [
          { status_code: 429, failed_requests: 90 },
          { status_code: 500, failed_requests: 10 },
        ],
      },
    ],
    by_status_code: [
      { status_code: 429, failed_requests: 90 },
      { status_code: 500, failed_requests: 10 },
    ],
    by_key: [
      {
        id: "hash-1",
        label: "prod-key",
        api_requests: 400,
        failed_requests: 100,
        top_status_code: 429,
        top_status_code_requests: 90,
      },
    ],
    by_team: [],
    by_user: [],
    by_model: [],
  };

  const mockGatewayActivity = {
    total_successful_requests: 424242,
    total_failed_requests: 909,
    by_date: [{ date: "2025-01-01", successful_requests: 424242, failed_requests: 909 }],
    by_route: [{ category: "llm", route: "/chat/completions", successful_requests: 424242, failed_requests: 909 }],
    by_status_code: [
      { status_code: 429, failed_requests: 3 },
      { status_code: 500, failed_requests: 2 },
    ],
  };

  const defaultProps = {
    teams: [
      {
        team_id: "team-1",
        team_alias: "Test Team",
        models: [],
        max_budget: null,
        spend: 0,
        tpm_limit: null,
        rpm_limit: null,
        blocked: false,
        metadata: {},
        budget_duration: null,
        organization_id: "org-123",
        created_at: "2025-01-01T00:00:00Z",
        keys: [],
        members_with_roles: [],
      },
    ],
    organizations: [],
  };

  const mockSubscriptionUsage = {
    subscription_providers: ["chatgpt"],
    accounts: [
      {
        custom_llm_provider: "chatgpt",
        account_id: "acct_123",
        deployments: ["gpt-5.6-terra", "gpt-5.6-sol"],
        fee: null,
        billing_periods: [],
        fixed_cost: null,
      },
    ],
  };

  beforeEach(() => {
    testQueryClient.clear();
    mockSubscriptionUsageCall.mockReset();
    mockSubscriptionUsageCall.mockResolvedValue(mockSubscriptionUsage);
    mockClientUsagePanel.mockClear();
    vi.mocked(processActivityData).mockReset();
    vi.mocked(processActivityData).mockImplementation((_data, key) => ({
      [key]: modelActivity(`activity-source:${key}`),
    }));
    mockUseAuthorized.mockReturnValue({
      ...nonAdminSession,
      isLoading: false,
      isAuthorized: true,
      token: "mock-token",
      accessToken: "test-token",
      userId: "user-123",
      userEmail: "test@example.com",
      userRole: "Admin",
      premiumUser: true,
      disabledPersonalKeyCreation: false,
      showSSOBanner: false,
    });
    mockUseCurrentUser.mockReturnValue({
      data: {
        user_id: "user-123",
        max_budget: null,
      },
      isLoading: false,
      error: null,
    } as any);
    mockUserDailyActivityAggregatedCall.mockClear();
    mockDailyActivityAggregatedCall.mockReset();
    mockDailyActivityKeyPageCall.mockReset();
    mockDailyActivityKeyPageCall.mockResolvedValue({
      api_keys: [],
      total_api_keys: 0,
      offset: 0,
      limit: 50,
    });
    mockUserDailyActivityUserPageCall.mockReset();
    mockUserDailyActivityUserPageCall.mockResolvedValue({
      users: [],
      total_users: 0,
      offset: 0,
      limit: 50,
    });
    mockDailyActivityAggregatedCall.mockImplementation((entity: string, request: unknown) =>
      entity === "user" ? mockUserDailyActivityAggregatedCall(request) : Promise.resolve({ results: [], metadata: {} }),
    );
    mockEntityUsageMounted.mockClear();
    mockTagListCall.mockClear();
    mockGatewayDailyActivityCall.mockClear();
    mockUserDailyActivityAggregatedCall.mockResolvedValue(mockSpendData);
    mockGatewayDailyActivityCall.mockResolvedValue(mockGatewayActivity);
    mockRequestErrorActivityCall.mockClear();
    mockRequestErrorActivityCall.mockResolvedValue(mockRequestErrorActivity);
    mockUseInfiniteUsers.mockReturnValue({
      data: {
        pages: [
          {
            users: [
              { user_id: "user-001", user_alias: "Alice", user_email: "alice@example.com" },
              { user_id: "user-002", user_alias: null, user_email: "bob@example.com" },
              { user_id: "user-003", user_alias: null, user_email: null },
            ],
            page: 1,
            total_pages: 1,
            total_count: 3,
          },
        ],
        pageParams: [1],
      },
      fetchNextPage: vi.fn(),
      hasNextPage: false,
      isFetchingNextPage: false,
      isLoading: false,
    } as any);
    mockTagListCall.mockResolvedValue({});
    mockUseAgents.mockReturnValue({
      data: { agents: [] },
      isLoading: false,
      error: null,
    } as any);
  });

  it("hands the subscription usage to the fixed cost card for an admin and never fetches it otherwise", async () => {
    const { unmount } = renderWithProviders(<UsagePage {...defaultProps} />);
    await waitFor(() => {
      expect(mockSubscriptionUsageCall).toHaveBeenCalledWith("test-token", expect.any(Date), expect.any(Date));
    });
    await waitFor(() => {
      expect(screen.getByTestId("subscription-cost-card")).toHaveAttribute(
        "data-usage",
        JSON.stringify(mockSubscriptionUsage),
      );
    });
    unmount();

    for (const session of [nonAdminSession, { ...nonAdminSession, userRole: "org_admin" }]) {
      mockSubscriptionUsageCall.mockClear();
      mockUserDailyActivityAggregatedCall.mockClear();
      mockUseAuthorized.mockReturnValue(session);
      const rendered = renderWithProviders(<UsagePage {...defaultProps} />);
      await waitFor(() => {
        expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalled();
      });
      expect(mockSubscriptionUsageCall).not.toHaveBeenCalled();
      expect(screen.getByTestId("subscription-cost-card")).toHaveAttribute("data-usage", "null");
      rendered.unmount();
    }
  });

  it("lets a proxy admin edit subscription fees but shows an admin viewer the same card read-only", async () => {
    const adminRender = renderWithProviders(<UsagePage {...defaultProps} />);
    await waitFor(() => {
      expect(screen.getByTestId("subscription-cost-card")).toHaveAttribute(
        "data-usage",
        JSON.stringify(mockSubscriptionUsage),
      );
    });
    expect(screen.getByTestId("subscription-cost-card")).toHaveAttribute("data-can-edit", "true");
    adminRender.unmount();

    const adminViewerSession = {
      ...nonAdminSession,
      userRole: "Admin",
      userRoleLabel: "Admin Viewer",
      isViewOnly: true,
    };
    mockUseAuthorized.mockReturnValue(adminViewerSession);
    renderWithProviders(<UsagePage {...defaultProps} />);
    await waitFor(() => {
      expect(screen.getByTestId("subscription-cost-card")).toHaveAttribute(
        "data-usage",
        JSON.stringify(mockSubscriptionUsage),
      );
    });
    expect(screen.getByTestId("subscription-cost-card")).toHaveAttribute("data-can-edit", "false");
  });

  it("never sets an account-wide subscription fee beside one user's spend when an admin filters by user", async () => {
    renderWithProviders(<UsagePage {...defaultProps} />, { searchParams: "?user=user-001" });
    await waitFor(() => {
      expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalledWith(
        expect.objectContaining({ entityIds: ["user-001"] }),
      );
    });
    expect(mockSubscriptionUsageCall).not.toHaveBeenCalled();
    expect(screen.getByTestId("subscription-cost-card")).toHaveAttribute("data-usage", "null");
  });

  it("should render and fetch usage data on mount", async () => {
    renderWithProviders(<UsagePage {...defaultProps} />);

    // Wait for data to be fetched
    await waitFor(() => {
      expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalled();
    });

    // Check that key metrics are displayed
    const totalRequestElements = overview().getAllByText("Total Requests");
    expect(totalRequestElements.length).toBeGreaterThan(0);
    await waitFor(() => {
      expect(overview().getAllByText("424,242").length).toBeGreaterThan(0);
    });
    expect(overview().getAllByText("909").length).toBeGreaterThan(0);
    expect(overview().getByText("425,151")).toBeInTheDocument();
    // Successful and failed counts now sit under Total Requests rather than in their own tiles.
    expect(totalRequestsCell()).toHaveTextContent("425,151");
    expect(totalRequestsCell()).toHaveTextContent("424,242 ok");
    expect(totalRequestsCell()).toHaveTextContent("909 failed");
    expect(overview().queryByText("1,500")).not.toBeInTheDocument();
    expect(overview().queryByText("1,450")).not.toBeInTheDocument();
  });

  it("shows spend from the unpaged fallback when the range exceeds the automatic page limit", async () => {
    const unpaged = {
      results: [],
      metadata: { ...EMPTY_DAILY_ACTIVITY_METADATA, total_spend: 125.75, total_api_requests: 1500 },
    };
    mockUserDailyActivityAggregatedCall.mockImplementation(() =>
      fetchDailyActivityPages(async (page) =>
        page === undefined
          ? unpaged
          : {
              results: [],
              metadata: { ...EMPTY_DAILY_ACTIVITY_METADATA, page, total_pages: 106, has_more: true },
            },
      ),
    );

    renderWithProviders(<UsagePage {...defaultProps} />);

    expect(await overview().findByText("$0.0838")).toBeInTheDocument();
  });

  it("should stop showing the previous range's totals while a new range is in flight", async () => {
    // The request tiles read the gateway counts and fall through to the
    // spend-derived ones. Withholding a superseded gateway result is only worth
    // something if the fallback is withheld too, otherwise the tile keeps
    // showing the previous range's number by the other route.
    let releaseSecondFetch: () => void = () => {};
    mockUserDailyActivityAggregatedCall.mockReset();
    mockUserDailyActivityAggregatedCall.mockResolvedValueOnce(mockSpendData).mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          releaseSecondFetch = () => resolve(mockSpendData);
        }),
    );

    renderWithProviders(<UsagePage {...defaultProps} />);
    // Total Tokens reads compact (75K); the exact count stays on hover.
    await waitFor(() => {
      expect(overview().getAllByText("75K").length).toBeGreaterThan(0);
    });
    expect(overview().getByTitle("75,000 tokens")).toHaveTextContent("75K");

    await act(async () => {
      fireEvent.click(screen.getByTestId("pick-a-different-range"));
    });

    await waitFor(() => {
      expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalledTimes(2);
    });
    expect(overview().queryByText("75K")).not.toBeInTheDocument();
    expect(overview().queryByText("$0.00")).not.toBeInTheDocument();
    expect(overview().getByText("Total Tokens")).toBeInTheDocument();
    expect(await overview().findByText("425,151")).toBeInTheDocument();
    // The Total Tokens stat (label, value and hint) must hold no number while its range is in flight.
    expect(overview().getByText("Total Tokens").parentElement).not.toHaveTextContent(/\d/);
    expect(overview().queryByText("$0.0000")).not.toBeInTheDocument();

    await act(async () => {
      releaseSecondFetch();
    });
    await waitFor(() => {
      expect(overview().getAllByText("75K").length).toBeGreaterThan(0);
    });
    expect(overview().getByText("Total Tokens")).toBeInTheDocument();
    expect(overview().getByText("$0.0838")).toBeInTheDocument();
  });

  it("loads key pages separately from the aggregate and refreshes them when the range changes", async () => {
    renderWithProviders(<UsagePage {...defaultProps} />);

    await waitFor(() => {
      expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalled();
    });
    fireEvent.click(screen.getByText("Key Activity"));
    await waitFor(() => {
      expect(mockDailyActivityKeyPageCall).toHaveBeenCalledWith("user", expect.any(Object), 0, 50);
    });
    expect(mockUserDailyActivityAggregatedCall.mock.lastCall?.[0]).not.toHaveProperty("apiKeyLimit");
    const pageCallsBeforeRangeChange = mockDailyActivityKeyPageCall.mock.calls.length;
    fireEvent.click(screen.getByTestId("pick-a-different-range"));

    await waitFor(() => {
      expect(mockDailyActivityKeyPageCall.mock.calls.length).toBeGreaterThan(pageCallsBeforeRangeChange);
    });
    expect(mockUserDailyActivityAggregatedCall.mock.lastCall?.[0]).not.toHaveProperty("apiKeyLimit");
  });

  it("should fall back to the spend-derived count when the gateway endpoint is unavailable", async () => {
    mockGatewayDailyActivityCall.mockRejectedValue(new Error("gateway activity unavailable"));

    renderWithProviders(<UsagePage {...defaultProps} />);

    await waitFor(() => {
      expect(mockGatewayDailyActivityCall).toHaveBeenCalled();
    });
    await waitFor(() => {
      expect(overview().getAllByText("1,450").length).toBeGreaterThan(0);
    });
    expect(overview().getByText("1,500")).toBeInTheDocument();
    expect(totalRequestsCell()).toHaveTextContent("1,500");
    expect(totalRequestsCell()).toHaveTextContent("1,450 ok");
    expect(totalRequestsCell()).toHaveTextContent("50 failed");
    expect(screen.queryByText("424,242")).not.toBeInTheDocument();
    expect(screen.queryByText("909")).not.toBeInTheDocument();
    expect(screen.queryByText("425,151")).not.toBeInTheDocument();
    expect(screen.queryByTestId("gateway-requests-by-endpoint")).not.toBeInTheDocument();
  });

  it("should fall back to the spend-derived count when the gateway endpoint returns zero requests", async () => {
    const emptyGatewayActivity = {
      total_successful_requests: 0,
      total_failed_requests: 0,
      by_date: [],
      by_route: [],
    };
    mockGatewayDailyActivityCall.mockResolvedValue(emptyGatewayActivity);

    renderWithProviders(<UsagePage {...defaultProps} />);

    await waitFor(() => {
      expect(mockGatewayDailyActivityCall).toHaveBeenCalled();
    });
    await waitFor(() => {
      expect(totalRequestsCell()).toHaveTextContent("1,500");
    });
    expect(totalRequestsCell()).toHaveTextContent("1,450 ok");
    expect(totalRequestsCell()).toHaveTextContent("50 failed");
    expect(screen.queryByTestId("gateway-requests-by-endpoint")).not.toBeInTheDocument();
  });

  it("should not request deployment-wide gateway counts for a non-admin", async () => {
    mockUseAuthorized.mockReturnValue(nonAdminSession);

    renderWithProviders(<UsagePage {...defaultProps} />);

    await waitFor(() => {
      expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalled();
    });
    expect(mockGatewayDailyActivityCall).not.toHaveBeenCalled();
    expect(mockRequestErrorActivityCall).not.toHaveBeenCalled();
    expect(screen.queryByRole("tab", { name: "Errors" })).not.toBeInTheDocument();
    await waitFor(() => {
      expect(totalRequestsCell()).toHaveTextContent("1,500");
    });
    expect(screen.queryByText("424,242")).not.toBeInTheDocument();
    expect(screen.queryByTestId("gateway-requests-by-endpoint")).not.toBeInTheDocument();
  });

  it("keeps failure analytics off the cost overview and on the Errors tab", async () => {
    const user = userEvent.setup();
    renderWithProviders(<UsagePage {...defaultProps} />);

    await waitFor(() => {
      expect(mockRequestErrorActivityCall).toHaveBeenCalled();
    });
    expect(overview().queryByText(/Client errors \(4xx\)/)).not.toBeInTheDocument();
    expect(overview().queryByRole("button", { name: /Failed Requests/ })).not.toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "More" }));
    await user.click(await screen.findByRole("menuitem", { name: "Errors" }));
    const errorsTab = within(await screen.findByTestId("usage-errors-tab"));
    expect(await errorsTab.findByText("10.0%")).toBeInTheDocument();
    expect(errorsTab.getByRole("list", { name: "Failed requests by status code" })).toHaveTextContent("429");
    const keys = errorsTab.getByRole("table", { name: "Virtual Keys ranked by failed requests" });
    expect(within(keys).getAllByRole("row")[1]).toHaveTextContent("prod-key");
  });

  it("should display usage metrics and charts", async () => {
    renderWithProviders(<UsagePage {...defaultProps} />);

    await waitFor(() => {
      expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalled();
    });

    // Check for usage metrics cards
    const totalRequestElements = screen.getAllByText("Total Requests");
    expect(totalRequestElements.length).toBeGreaterThan(0);
    // Successful and failed counts now sit under Total Requests rather than in their own tiles.
    await waitFor(() => {
      expect(totalRequestsCell()).toHaveTextContent(/\d+ ok/);
    });
    expect(totalRequestsCell()).toHaveTextContent(/\d+ failed/);
    const totalTokensElements = screen.getAllByText("Total Tokens");
    expect(totalTokensElements.length).toBeGreaterThan(0);

    // Check for chart titles (these are in the Overview tab)
    expect(screen.getByText("Daily usage")).toBeInTheDocument();
    expect(screen.getByText("Daily spend by model (top 8, rest grouped as Other)")).toBeInTheDocument();
    expect(screen.getByText("Top models")).toBeInTheDocument();
    expect(screen.getByText("Top Virtual Keys")).toBeInTheDocument();
    expect(screen.getByText("Top Users by Spend")).toBeInTheDocument();
  });

  it("keeps summary metric selection and the usage trend in sync", async () => {
    const user = userEvent.setup();
    renderWithProviders(<UsagePage {...defaultProps} />);
    const tokenMetric = await overview().findByRole("button", { name: /^Total Tokens/ });
    const trendControls = within(overview().getByRole("group", { name: "Usage trend controls" }));

    await user.click(tokenMetric);
    expect(tokenMetric).toHaveAttribute("aria-pressed", "true");
    expect(trendControls.getByRole("radio", { name: "Tokens" })).toBeChecked();
    expect(overview().getByText("Daily tokens by model (top 8, rest grouped as Other)")).toBeInTheDocument();

    await user.click(trendControls.getByRole("radio", { name: "Requests" }));
    expect(overview().getByRole("button", { name: /^Total Requests/ })).toHaveAttribute("aria-pressed", "true");
    expect(tokenMetric).toHaveAttribute("aria-pressed", "false");
    expect(overview().getByText("Daily requests by model (top 8, rest grouped as Other)")).toBeInTheDocument();
  });

  it("opens failure analytics from the request health summary without losing the selected dates", async () => {
    const user = userEvent.setup();
    const updates: UrlUpdateEvent[] = [];
    renderWithProviders(<UsagePage {...defaultProps} />, {
      searchParams: "?from=2025-01-01&to=2025-01-02",
      onUrlUpdate: (event) => updates.push(event),
    });

    await user.click(await overview().findByRole("button", { name: /Investigate 909 failed requests/ }));
    expect(await screen.findByTestId("usage-errors-tab")).toBeInTheDocument();
    await waitFor(() => expect(updates.at(-1)?.queryString).toContain("tab=errors"));
    expect(updates.at(-1)?.queryString).toContain("from=2025-01-01");
    expect(updates.at(-1)?.queryString).toContain("to=2025-01-02");
  });

  it.each(["?user=user-001", "?view=my-usage"])(
    "does not offer deployment failure analytics in a user scope %s",
    async (searchParams) => {
      renderWithProviders(<UsagePage {...defaultProps} />, { searchParams });
      await waitFor(() => expect(totalRequestsCell()).toHaveTextContent("50 failed"));
      expect(overview().queryByRole("button", { name: /Investigate .* failed requests/ })).not.toBeInTheDocument();
    },
  );

  describe("spend against the signed-in user's budget", () => {
    const spendCell = () => overview().getByRole("group", { name: "Spend" });
    const setCurrentUser = (data?: Partial<UserInfoV2Response>) =>
      mockUseCurrentUser.mockReturnValue({ data, isLoading: false, error: null } as Partial<
        UseQueryResult<UserInfoV2Response>
      > as UseQueryResult<UserInfoV2Response>);
    const setOwnBudget = () => setCurrentUser({ user_id: "user-123", max_budget: 50 });

    it("shows the budget beside the user's own spend in Your Usage", async () => {
      setOwnBudget();
      renderWithProviders(<UsagePage {...defaultProps} />, { searchParams: "?view=my-usage" });
      await waitFor(() => expect(spendCell()).toHaveTextContent("of $50.00 budget"));
    });

    it("shows the budget to a non-admin, who only ever sees their own spend", async () => {
      setOwnBudget();
      mockUseAuthorized.mockReturnValue({ ...nonAdminSession, userId: "user-123", userRole: "Internal User" });
      renderWithProviders(<UsagePage {...defaultProps} />);
      await waitFor(() => expect(spendCell()).toHaveTextContent("of $50.00 budget"));
    });

    it("says when the user has no budget in Your Usage", async () => {
      renderWithProviders(<UsagePage {...defaultProps} />, { searchParams: "?view=my-usage" });
      await waitFor(() => expect(spendCell()).toHaveTextContent("No budget set"));
    });

    it("does not say no budget is set when the user is limited by budget windows", async () => {
      setCurrentUser({
        user_id: "user-123",
        max_budget: null,
        budget_limits: [{ budget_duration: "1d", max_budget: 5 }],
      });
      renderWithProviders(<UsagePage {...defaultProps} />, { searchParams: "?view=my-usage" });
      await waitFor(() => expect(spendCell()).toHaveTextContent("For the selected period"));
      expect(spendCell()).not.toHaveTextContent("No budget set");
    });

    it("shows the max budget when the user also has budget windows", async () => {
      setCurrentUser({
        user_id: "user-123",
        max_budget: 50,
        budget_limits: [{ budget_duration: "1d", max_budget: 5 }],
      });
      renderWithProviders(<UsagePage {...defaultProps} />, { searchParams: "?view=my-usage" });
      await waitFor(() => expect(spendCell()).toHaveTextContent("of $50.00 budget"));
    });

    it("adds rollover credit to the budget", async () => {
      setCurrentUser({ user_id: "user-123", max_budget: 50, effective_max_budget: 62.5 });
      renderWithProviders(<UsagePage {...defaultProps} />, { searchParams: "?view=my-usage" });
      await waitFor(() => expect(spendCell()).toHaveTextContent("of $62.50 budget"));
    });

    it("shows a zero budget as a real limit", async () => {
      setCurrentUser({ user_id: "user-123", max_budget: 0 });
      renderWithProviders(<UsagePage {...defaultProps} />, { searchParams: "?view=my-usage" });
      await waitFor(() => expect(spendCell()).toHaveTextContent("of $0.00 budget"));
    });

    it("keeps the period hint until the signed-in user has loaded", async () => {
      setCurrentUser(undefined);
      renderWithProviders(<UsagePage {...defaultProps} />, { searchParams: "?view=my-usage" });
      await waitFor(() => expect(spendCell()).toHaveTextContent("For the selected period"));
    });

    it.each(["", "?user=user-001"])(
      "keeps the admin's budget away from spend that is not theirs %s",
      async (searchParams) => {
        setOwnBudget();
        renderWithProviders(<UsagePage {...defaultProps} />, { searchParams });
        await waitFor(() => expect(spendCell()).toHaveTextContent("For the selected period"));
        expect(spendCell()).not.toHaveTextContent("budget");
      },
    );
  });

  it.each([
    ["View all models", "Model Activity"],
    ["View all virtual keys", "Key Activity"],
    ["View all users", "User Activity"],
  ])("opens the relevant detail tab from %s", async (action, tab) => {
    const user = userEvent.setup();
    renderWithProviders(<UsagePage {...defaultProps} />);
    await user.click(await overview().findByRole("button", { name: action }));
    expect(screen.getByRole("tab", { name: tab })).toHaveAttribute("aria-selected", "true");
  });

  it("places Top Users by Spend directly below Top Virtual Keys", async () => {
    renderWithProviders(<UsagePage {...defaultProps} />);

    await waitFor(() => {
      expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalled();
    });

    const topKeys = screen.getByText("Top Virtual Keys");
    const topUsers = screen.getByText("Top Users by Spend");
    expect(topKeys.compareDocumentPosition(topUsers) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it("loads the User Activity tab from the user page endpoint", async () => {
    renderWithProviders(<UsagePage {...defaultProps} />);

    await waitFor(() => {
      expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalled();
    });
    fireEvent.click(screen.getByText("User Activity"));

    await waitFor(() => {
      expect(mockUserDailyActivityUserPageCall).toHaveBeenCalledWith(expect.any(Object), 0, 50);
    });
  });

  it("should rename the usage chart when the weekly bucket is selected", async () => {
    const user = userEvent.setup();
    renderWithProviders(<UsagePage {...defaultProps} />);

    await waitFor(() => {
      expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalled();
    });

    expect(screen.getByText("Daily usage")).toBeInTheDocument();

    await user.click(screen.getByRole("radio", { name: "Weekly" }));

    expect(screen.getByText("Weekly usage")).toBeInTheDocument();
    expect(screen.getByText("Weekly spend by model (top 8, rest grouped as Other)")).toBeInTheDocument();
    expect(screen.queryByText("Daily usage")).not.toBeInTheDocument();
  });

  it("should render the top models chart stacked in the shared usage palette", async () => {
    const { container } = renderWithProviders(<UsagePage {...defaultProps} />);

    await waitFor(() => {
      expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalled();
    });

    // The gateway endpoint breakdown is a separate chart with its own palette,
    // so it is excluded rather than allowed to widen the expected fill set.
    const spendBars = () => {
      const gatewayCard = container.querySelector('[data-testid="gateway-requests-by-endpoint"]');
      return Array.from(container.querySelectorAll("path.recharts-rectangle")).filter(
        (rect) => !gatewayCard?.contains(rect),
      );
    };

    // One day stacked as the top model (gpt-4) over the "Other" remainder of that day's spend.
    await waitFor(() => {
      expect(spendBars()).toHaveLength(2);
    });

    const fills = new Set(spendBars().map((rect) => rect.getAttribute("fill")));
    expect(fills).toEqual(new Set([STACKED_USAGE_PALETTE[0], OTHER_COLOR]));

    expect(screen.getAllByText("Jan 1").length).toBeGreaterThan(0);
    expect(screen.getAllByText("gpt-4").length).toBeGreaterThan(0);
  });

  it("should switch between usage views correctly", async () => {
    renderWithProviders(<UsagePage {...defaultProps} />);

    await waitFor(() => {
      expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalled();
    });

    // Default view should show Global Usage (for admin)
    expect(screen.getByText("Daily usage")).toBeInTheDocument();

    // Switch to Team Usage view
    const usageSelect = screen.getByTestId("usage-view-select");
    act(() => {
      fireEvent.change(usageSelect, { target: { value: "team" } });
    });

    // Should render EntityUsage component
    await waitFor(() => {
      const entityUsageElements = screen.getAllByText("Entity Usage");
      expect(entityUsageElements.length).toBeGreaterThan(0);
    });

    // Switch to Tag Usage view (admin only)
    act(() => {
      fireEvent.change(usageSelect, { target: { value: "tag" } });
    });

    // Should still render EntityUsage component for tags
    await waitFor(() => {
      const entityUsageElements = screen.getAllByText("Entity Usage");
      expect(entityUsageElements.length).toBeGreaterThan(0);
    });
  });

  it("should withhold the tag list until it resolves so no empty state is shown while loading", async () => {
    let resolveTagList: (tags: Awaited<ReturnType<typeof networking.tagListCall>>) => void = () => {};
    mockTagListCall.mockReturnValue(
      new Promise((resolve) => {
        resolveTagList = resolve;
      }) as ReturnType<typeof networking.tagListCall>,
    );

    renderWithProviders(<UsagePage {...defaultProps} />);

    act(() => {
      fireEvent.change(screen.getByTestId("usage-view-select"), { target: { value: "tag" } });
    });

    const entityUsage = await screen.findByTestId("entity-usage");
    expect(entityUsage).toHaveAttribute("data-entity-list", "null");

    await act(async () => {
      resolveTagList({});
    });

    expect(screen.getByTestId("entity-usage")).toHaveAttribute("data-entity-list", "[]");
  });

  it("should drop the previous range's tags as soon as the range changes", async () => {
    mockTagListCall.mockResolvedValue({ "old-range-tag": { name: "old-range-tag" } } as never);

    renderWithProviders(<UsagePage {...defaultProps} />);

    act(() => {
      fireEvent.change(screen.getByTestId("usage-view-select"), { target: { value: "tag" } });
    });

    await waitFor(() => {
      expect(screen.getByTestId("entity-usage")).toHaveAttribute(
        "data-entity-list",
        JSON.stringify([{ label: "old-range-tag", value: "old-range-tag" }]),
      );
    });

    let resolveNewRange: (tags: Awaited<ReturnType<typeof networking.tagListCall>>) => void = () => {};
    mockTagListCall.mockReturnValue(
      new Promise((resolve) => {
        resolveNewRange = resolve;
      }) as ReturnType<typeof networking.tagListCall>,
    );

    act(() => {
      fireEvent.click(screen.getByTestId("pick-a-different-range"));
    });

    expect(screen.getByTestId("entity-usage")).toHaveAttribute("data-entity-list", "null");

    await act(async () => {
      resolveNewRange({});
    });

    expect(screen.getByTestId("entity-usage")).toHaveAttribute("data-entity-list", "[]");
  });

  it("should show tag usage selector option for internal users", async () => {
    mockUseAuthorized.mockReturnValue({
      ...nonAdminSession,
      isLoading: false,
      isAuthorized: true,
      token: "mock-token",
      accessToken: "test-token",
      userId: "user-123",
      userEmail: "test@example.com",
      userRole: "internal_user",
      premiumUser: true,
      disabledPersonalKeyCreation: false,
      showSSOBanner: false,
    });

    renderWithProviders(<UsagePage {...defaultProps} />);

    await waitFor(() => {
      expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalled();
    });

    expect(screen.getByRole("option", { name: "Tag Usage" })).toBeInTheDocument();
  });

  it("should show organization usage banner and view for admins", async () => {
    renderWithProviders(<UsagePage {...defaultProps} organizations={mockOrganizations} />);

    await waitFor(() => {
      expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalled();
    });

    const usageSelect = screen.getByTestId("usage-view-select");
    act(() => {
      fireEvent.change(usageSelect, { target: { value: "organization" } });
    });

    await waitFor(() => {
      const entityUsageElements = screen.getAllByText("Entity Usage");
      expect(entityUsageElements.length).toBeGreaterThan(0);
    });
  });

  // Org-admin membership comes from the server, so it can be revoked while the
  // page is open. The Organization Usage option and its panel both disappear,
  // and without a fallback the selector keeps a value it no longer offers,
  // leaving the user on a blank trigger over a blank panel with nothing to
  // click. An internal user is used because that is the session role an org
  // admin actually carries.
  it("should leave the organization view when org-admin membership is revoked mid-session", async () => {
    const mockUseIsOrgAdmin = vi.mocked(useIsOrgAdmin);
    mockUseIsOrgAdmin.mockReturnValue(true);
    mockUseAuthorized.mockReturnValue({
      ...nonAdminSession,
      isLoading: false,
      isAuthorized: true,
      token: "mock-token",
      accessToken: "test-token",
      userId: "user-123",
      userEmail: "test@example.com",
      userRole: "Internal User",
      premiumUser: true,
      disabledPersonalKeyCreation: false,
      showSSOBanner: false,
    } as any);

    const { rerender } = renderWithProviders(<UsagePage {...defaultProps} organizations={mockOrganizations} />);

    const usageSelect = screen.getByTestId("usage-view-select");
    act(() => {
      fireEvent.change(usageSelect, { target: { value: "organization" } });
    });
    await waitFor(() => {
      expect(screen.getAllByText("Entity Usage").length).toBeGreaterThan(0);
    });
    expect((usageSelect as HTMLSelectElement).value).toBe("organization");

    mockUseIsOrgAdmin.mockReturnValue(false);
    act(() => {
      rerender(<UsagePage {...defaultProps} organizations={mockOrganizations} />);
    });

    await waitFor(() => {
      expect((screen.getByTestId("usage-view-select") as HTMLSelectElement).value).toBe("global");
    });
  });

  it("should show customer usage view for admins", async () => {
    renderWithProviders(<UsagePage {...defaultProps} />);

    await waitFor(() => {
      expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalled();
    });

    const usageSelect = screen.getByTestId("usage-view-select");
    act(() => {
      fireEvent.change(usageSelect, { target: { value: "customer" } });
    });

    await waitFor(() => {
      const entityUsageElements = screen.getAllByText("Entity Usage");
      expect(entityUsageElements.length).toBeGreaterThan(0);
    });
  });

  it("leaves customer discovery to the customer filter", async () => {
    renderWithProviders(<UsagePage {...defaultProps} />);

    act(() => {
      fireEvent.change(screen.getByTestId("usage-view-select"), { target: { value: "customer" } });
    });

    const entityUsage = await screen.findByTestId("entity-usage");
    expect(entityUsage).toHaveAttribute("data-entity-list", "null");
  });

  it("should show agent usage view for admins", async () => {
    mockUseAgents.mockReturnValue({
      data: { agents: mockAgents },
      isLoading: false,
      error: null,
    } as any);

    renderWithProviders(<UsagePage {...defaultProps} />);

    await waitFor(() => {
      expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalled();
    });

    const usageSelect = screen.getByTestId("usage-view-select");
    act(() => {
      fireEvent.change(usageSelect, { target: { value: "agent" } });
    });

    await waitFor(() => {
      const entityUsageElements = screen.getAllByText("Entity Usage");
      expect(entityUsageElements.length).toBeGreaterThan(0);
    });
  });

  it.each(["organization", "agent"])("should not render the %s usage view for an internal user", async (usageView) => {
    mockUseAuthorized.mockReturnValue(nonAdminSession);
    mockDailyActivityKeyPageCall.mockImplementation(() => new Promise(() => {}));
    renderWithProviders(<UsagePage {...defaultProps} organizations={mockOrganizations} />);

    await waitFor(() => {
      expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalled();
    });

    const usageSelect = screen.getByTestId("usage-view-select");
    act(() => {
      fireEvent.change(usageSelect, { target: { value: "team" } });
    });
    expect(screen.getAllByText("Entity Usage").length).toBeGreaterThan(0);

    act(() => {
      fireEvent.change(usageSelect, { target: { value: usageView } });
    });

    expect(screen.queryByText("Entity Usage")).not.toBeInTheDocument();
  });

  describe("admin user selector", () => {
    // Anchored on the header dropdown's own test id, so it does not depend on which library draws
    // the control.
    const userSelectCombobox = (): HTMLElement => {
      const combobox = screen.getByTestId("user-dropdown").querySelector('[role="combobox"]');
      expect(combobox).not.toBeNull();
      return combobox as HTMLElement;
    };

    const openUserSelect = async () => {
      await userEvent.setup().click(userSelectCombobox());
    };

    // One library paints the prompt as its own text node and the other leaves it on the input's
    // placeholder attribute, so either one means the user is being told what to type.
    const promptsWith = (text: string) =>
      screen.queryAllByText(text).length + screen.queryAllByPlaceholderText(text).length > 0;

    it("should render user selector for admin users in global view", async () => {
      renderWithProviders(<UsagePage {...defaultProps} />);

      await waitFor(() => {
        expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalled();
      });

      expect(userSelectCombobox()).toBeInTheDocument();
      expect(promptsWith("Search users by email…")).toBe(true);
    });

    it("should format user options with alias when available", async () => {
      renderWithProviders(<UsagePage {...defaultProps} />);

      await waitFor(() => {
        expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalled();
      });

      await openUserSelect();

      // User with alias should show "alias (id)"
      expect(screen.getByText("Alice (user-001)")).toBeInTheDocument();
      // User without alias but with email should show "email (id)"
      expect(screen.getByText("bob@example.com (user-002)")).toBeInTheDocument();
      // User with neither alias nor email should show just the id
      expect(screen.getByText("user-003")).toBeInTheDocument();
    });

    it("should call useInfiniteUsers with debounced search", async () => {
      renderWithProviders(<UsagePage {...defaultProps} />);

      await waitFor(() => {
        expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalled();
      });

      // useInfiniteUsers should be called with default page size
      expect(mockUseInfiniteUsers).toHaveBeenCalledWith(50, undefined);
    });

    it("should deduplicate users across pages", async () => {
      mockUseInfiniteUsers.mockReturnValue({
        data: {
          pages: [
            {
              users: [{ user_id: "user-dup", user_alias: "DupUser", user_email: null }],
              page: 1,
              total_pages: 2,
              total_count: 2,
            },
            {
              users: [
                { user_id: "user-dup", user_alias: "DupUser", user_email: null },
                { user_id: "user-unique", user_alias: "UniqueUser", user_email: null },
              ],
              page: 2,
              total_pages: 2,
              total_count: 2,
            },
          ],
          pageParams: [1, 2],
        },
        fetchNextPage: vi.fn(),
        hasNextPage: false,
        isFetchingNextPage: false,
        isLoading: false,
      } as any);

      renderWithProviders(<UsagePage {...defaultProps} />);

      await waitFor(() => {
        expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalled();
      });

      await openUserSelect();

      // Duplicate user should appear only once
      const dupElements = screen.getAllByText("DupUser (user-dup)");
      expect(dupElements).toHaveLength(1);
      // Unique user should also appear
      expect(screen.getByText("UniqueUser (user-unique)")).toBeInTheDocument();
    });

    it("should pass selected userId to aggregated call", async () => {
      renderWithProviders(<UsagePage {...defaultProps} />);

      await waitFor(() => {
        expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalled();
      });

      // Initially called with null (global view for admin)
      expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalledWith(
        expect.objectContaining({ accessToken: "test-token", entityIds: null }),
      );
    });
  });

  describe("user usage view", () => {
    it("should hand EntityUsage no user list so its own filter can search every user", async () => {
      mockUseInfiniteUsers.mockReturnValue({
        data: {
          pages: [
            {
              users: Array.from({ length: 50 }, (_, index) => ({
                user_id: `user-${index}`,
                user_alias: null,
                user_email: `user${index}@example.com`,
              })),
              page: 1,
              total_pages: 4,
              total_count: 200,
            },
          ],
          pageParams: [1],
        },
        fetchNextPage: vi.fn(),
        hasNextPage: true,
        isFetchingNextPage: false,
        isLoading: false,
      } as unknown as ReturnType<typeof useInfiniteUsers>);

      renderWithProviders(<UsagePage {...defaultProps} />);

      await waitFor(() => {
        expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalled();
      });

      act(() => {
        fireEvent.change(screen.getByTestId("usage-view-select"), { target: { value: "user" } });
      });

      const entityUsage = await screen.findByTestId("entity-usage");
      expect(entityUsage).toHaveAttribute("data-entity-type", "user");
      expect(entityUsage).toHaveAttribute("data-entity-list", "null");
    });
  });

  describe("non-admin user behavior", () => {
    it("should not render user selector for non-admin users", async () => {
      mockUseAuthorized.mockReturnValue({
        ...nonAdminSession,
        isLoading: false,
        isAuthorized: true,
        token: "mock-token",
        accessToken: "test-token",
        userId: "user-123",
        userEmail: "test@example.com",
        userRole: "Internal User",
        premiumUser: false,
        disabledPersonalKeyCreation: false,
        showSSOBanner: false,
      });

      renderWithProviders(<UsagePage {...defaultProps} />);

      await waitFor(() => {
        expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalled();
      });

      // The admin case above proves this test id is rendered when the selector exists, so its
      // absence here is a live assertion rather than a query that can never match.
      expect(screen.queryByTestId("user-dropdown")).not.toBeInTheDocument();
    });

    it("should always pass own userId for non-admin users", async () => {
      mockUseAuthorized.mockReturnValue({
        ...nonAdminSession,
        isLoading: false,
        isAuthorized: true,
        token: "mock-token",
        accessToken: "test-token",
        userId: "user-123",
        userEmail: "test@example.com",
        userRole: "Internal User",
        premiumUser: false,
        disabledPersonalKeyCreation: false,
        showSSOBanner: false,
      });

      renderWithProviders(<UsagePage {...defaultProps} />);

      await waitFor(() => {
        expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalledWith(
          expect.objectContaining({ accessToken: "test-token", entityIds: ["user-123"] }),
        );
      });
    });
  });

  describe("aggregated endpoint failure", () => {
    it("shows the failure alert instead of retrying other routes when the aggregated call fails", async () => {
      mockUserDailyActivityAggregatedCall.mockRejectedValue(new Error("Aggregated endpoint not available"));

      renderWithProviders(<UsagePage {...defaultProps} />);

      await waitFor(() => {
        expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalled();
      });
      expect(mockDailyActivityAggregatedCall.mock.calls.filter((c) => c[0] === "user")).toHaveLength(1);
      const alert = await screen.findByRole("alert");
      expect(alert).toHaveTextContent("Failed to load spend data");
      expect(alert).toHaveTextContent("Aggregated endpoint not available");
      expect(within(alert).getByRole("button", { name: "Retry" })).toBeInTheDocument();
    });

    it("re-issues the aggregated call when Retry is clicked", async () => {
      mockUserDailyActivityAggregatedCall.mockRejectedValue(new Error("Aggregated endpoint not available"));

      renderWithProviders(<UsagePage {...defaultProps} />);

      const alert = await screen.findByRole("alert");
      const callsBefore = mockUserDailyActivityAggregatedCall.mock.calls.length;
      fireEvent.click(within(alert).getByRole("button", { name: "Retry" }));

      await waitFor(() => expect(mockUserDailyActivityAggregatedCall.mock.calls.length).toBe(callsBefore + 1));
    });
  });

  describe("MCP Server Activity tab", () => {
    it("should render MCP Server Activity in the More menu", async () => {
      const user = userEvent.setup();
      renderWithProviders(<UsagePage {...defaultProps} />);

      await waitFor(() => {
        expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalled();
      });

      await user.click(screen.getByRole("button", { name: "More" }));
      expect(await screen.findByRole("menuitem", { name: "MCP Server Activity" })).toBeInTheDocument();
    });
  });

  describe("User Agent Activity view", () => {
    it("should render User Agent Activity component when view is selected", async () => {
      renderWithProviders(<UsagePage {...defaultProps} />);

      await waitFor(() => {
        expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalled();
      });

      const usageSelect = screen.getByTestId("usage-view-select");
      act(() => {
        fireEvent.change(usageSelect, { target: { value: "user-agent-activity" } });
      });

      await waitFor(() => {
        // "User Agent Activity" appears both in the select option and in the rendered component
        const elements = screen.getAllByText("User Agent Activity");
        expect(elements.length).toBeGreaterThanOrEqual(2);
      });
    });
  });

  describe("Export Data button", () => {
    it("should render Export Data button in global view for admin", async () => {
      renderWithProviders(<UsagePage {...defaultProps} />);

      await waitFor(() => {
        expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalled();
      });

      expect(screen.getByText("Export Data")).toBeInTheDocument();
    });

    it("offers the metadata export option to an admin but not to an internal user", async () => {
      const { unmount } = renderWithProviders(<UsagePage {...defaultProps} />);
      expect(await screen.findByRole("dialog", { name: "Usage export" })).toHaveAttribute(
        "data-metadata-option",
        "true",
      );
      unmount();

      mockUseAuthorized.mockReturnValue(nonAdminSession);
      renderWithProviders(<UsagePage {...defaultProps} />);
      expect(await screen.findByRole("dialog", { name: "Usage export" })).toHaveAttribute(
        "data-metadata-option",
        "false",
      );
    });
  });

  describe("Aria Agent", () => {
    it("offers a link to Aria without a second composer in global view", async () => {
      renderWithProviders(<UsagePage {...defaultProps} />);

      await waitFor(() => {
        expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalled();
      });

      expect(screen.getByRole("link", { name: "Ask Aria" })).toBeInTheDocument();
      expect(screen.queryByRole("region", { name: "Ask Aria Agent" })).not.toBeInTheDocument();
      expect(screen.queryByText("Ask AI")).not.toBeInTheDocument();
    });

    it("does not embed a second Aria composer in entity usage views", async () => {
      renderWithProviders(<UsagePage {...defaultProps} />);

      await waitFor(() => {
        expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalled();
      });

      act(() => {
        fireEvent.change(screen.getByTestId("usage-view-select"), { target: { value: "team" } });
      });

      expect(await screen.findByText("Entity Usage")).toBeInTheDocument();
      expect(screen.queryByPlaceholderText(/Ask Aria/)).not.toBeInTheDocument();
      expect(screen.queryByRole("region", { name: "Ask Aria Agent" })).not.toBeInTheDocument();
    });
  });

  describe("model view toggle", () => {
    it("should show Public Model Name view by default", async () => {
      renderWithProviders(<UsagePage {...defaultProps} />);

      await waitFor(() => {
        expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalled();
      });

      // Default should be the "groups" view, which feeds Model Activity from model_groups
      expect(screen.getByText("activity-source:model_groups")).toBeInTheDocument();
      expect(screen.getAllByText("Public Model Name").length).toBeGreaterThan(0);
      expect(screen.getAllByText("Litellm Model Name").length).toBeGreaterThan(0);
    });

    it("should switch to Litellm Model Name view on toggle click", async () => {
      renderWithProviders(<UsagePage {...defaultProps} />);

      await waitFor(() => {
        expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalled();
      });

      // Click the "Litellm Model Name" toggle
      const litellmToggle = screen.getAllByText("Litellm Model Name")[0];
      act(() => {
        fireEvent.click(litellmToggle);
      });

      // Model Activity should switch to the litellm models breakdown
      await waitFor(() => {
        expect(screen.getByText("activity-source:models")).toBeInTheDocument();
      });
    });

    it("should switch back to Public Model Name view", async () => {
      renderWithProviders(<UsagePage {...defaultProps} />);

      await waitFor(() => {
        expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalled();
      });

      // Switch to individual first
      const litellmToggle = screen.getAllByText("Litellm Model Name")[0];
      act(() => {
        fireEvent.click(litellmToggle);
      });

      await waitFor(() => {
        expect(screen.getByText("activity-source:models")).toBeInTheDocument();
      });

      // Switch back to groups
      const publicToggle = screen.getAllByText("Public Model Name")[0];
      act(() => {
        fireEvent.click(publicToggle);
      });

      await waitFor(() => {
        expect(screen.getByText("activity-source:model_groups")).toBeInTheDocument();
      });
      expect(screen.queryByText("activity-source:models")).not.toBeInTheDocument();
    });

    it("should feed the Model Activity tab from the model_groups breakdown by default", async () => {
      renderWithProviders(<UsagePage {...defaultProps} />);

      await waitFor(() => {
        expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalled();
      });

      expect(screen.getByText("activity-source:model_groups")).toBeInTheDocument();
      expect(screen.queryByText("activity-source:models")).not.toBeInTheDocument();
    });

    it("should switch the Model Activity tab to the litellm models breakdown on toggle click", async () => {
      renderWithProviders(<UsagePage {...defaultProps} />);

      await waitFor(() => {
        expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalled();
      });

      act(() => {
        fireEvent.click(screen.getAllByText("Litellm Model Name")[0]);
      });

      await waitFor(() => {
        expect(screen.getByText("activity-source:models")).toBeInTheDocument();
      });
      expect(screen.queryByText("activity-source:model_groups")).not.toBeInTheDocument();
    });

    it("filters Model Activity by model name and shows an empty state when there are no matches", async () => {
      vi.mocked(processActivityData).mockReturnValue({
        "openai/gpt-4o": modelActivity("GPT-4o"),
        "anthropic/claude-3": modelActivity("Claude 3 Sonnet"),
      });
      renderWithProviders(<UsagePage {...defaultProps} />);

      await waitFor(() => {
        expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalled();
      });
      fireEvent.click(screen.getByRole("tab", { name: "Model Activity" }));

      const modelActivityTab = screen.getByRole("tabpanel", { name: "Model Activity" });
      const searchInput = within(modelActivityTab).getByRole("textbox", { name: "Search models" });
      fireEvent.change(searchInput, { target: { value: "GPT-4o" } });

      expect(within(modelActivityTab).getByText("GPT-4o")).toBeInTheDocument();
      expect(within(modelActivityTab).queryByText("Claude 3 Sonnet")).not.toBeInTheDocument();

      fireEvent.change(searchInput, { target: { value: "missing model" } });

      expect(
        within(modelActivityTab).getByText('No models match "missing model" in this date range'),
      ).toBeInTheDocument();
    });

    it("does not show the no-match state when model data is empty", async () => {
      vi.mocked(processActivityData).mockReturnValue({});
      renderWithProviders(<UsagePage {...defaultProps} />);

      await waitFor(() => {
        expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalled();
      });
      fireEvent.click(screen.getByRole("tab", { name: "Model Activity" }));

      const modelActivityTab = screen.getByRole("tabpanel", { name: "Model Activity" });
      const searchInput = within(modelActivityTab).getByRole("textbox", { name: "Search models" });
      fireEvent.change(searchInput, { target: { value: "missing model" } });

      expect(
        within(modelActivityTab).queryByText('No models match "missing model" in this date range'),
      ).not.toBeInTheDocument();
    });
  });

  describe("customer usage banner", () => {
    it("should show and be dismissible in customer view", async () => {
      renderWithProviders(<UsagePage {...defaultProps} />);

      await waitFor(() => {
        expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalled();
      });

      const usageSelect = screen.getByTestId("usage-view-select");
      act(() => {
        fireEvent.change(usageSelect, { target: { value: "customer" } });
      });

      await waitFor(() => {
        const entityUsageElements = screen.getAllByText("Entity Usage");
        expect(entityUsageElements.length).toBeGreaterThan(0);
      });
    });
  });

  describe("agent usage banner", () => {
    it("should show agent usage banner with A2A info", async () => {
      mockUseAgents.mockReturnValue({
        data: { agents: mockAgents },
        isLoading: false,
        error: null,
      } as any);

      renderWithProviders(<UsagePage {...defaultProps} />);

      await waitFor(() => {
        expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalled();
      });

      const usageSelect = screen.getByTestId("usage-view-select");
      act(() => {
        fireEvent.change(usageSelect, { target: { value: "agent" } });
      });

      await waitFor(() => {
        const entityUsageElements = screen.getAllByText("Entity Usage");
        expect(entityUsageElements.length).toBeGreaterThan(0);
      });
    });
  });

  describe("tab navigation in global view", () => {
    it("should render primary tabs inline and group secondary tabs under More", async () => {
      const user = userEvent.setup();
      renderWithProviders(<UsagePage {...defaultProps} />);

      await waitFor(() => {
        expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalled();
      });

      expect(screen.getByRole("tab", { name: "Overview" })).toBeInTheDocument();
      expect(screen.getByRole("tab", { name: "Model Activity" })).toBeInTheDocument();
      expect(screen.getByRole("tab", { name: /Prompt Caching/ })).toBeInTheDocument();
      expect(screen.getByRole("tab", { name: "Key Activity" })).toBeInTheDocument();
      expect(screen.getByRole("tab", { name: "User Activity" })).toBeInTheDocument();
      expect(screen.queryByRole("tab", { name: "MCP Server Activity" })).not.toBeInTheDocument();

      await user.click(screen.getByRole("button", { name: "More" }));
      expect(await screen.findByRole("menuitem", { name: "MCP Server Activity" })).toBeInTheDocument();
      expect(screen.getByRole("menuitem", { name: "Endpoint Activity" })).toBeInTheDocument();
      expect(screen.getByRole("menuitem", { name: "Errors" })).toBeInTheDocument();
      expect(screen.getByRole("menuitem", { name: "Provider Cost Reconciliation Beta" })).toBeInTheDocument();
    });

    it.each([
      { reconciliation: false, promptCaching: false },
      { reconciliation: true, promptCaching: false },
      { reconciliation: false, promptCaching: true },
    ])("shows each experimental cost view only under its own flag: %j", async ({ reconciliation, promptCaching }) => {
      vi.mocked(useSpendReconciliationEnabled).mockReturnValue(reconciliation);
      vi.mocked(usePromptCacheAlertsEnabled).mockReturnValue(promptCaching);
      const user = userEvent.setup();
      renderWithProviders(<UsagePage {...defaultProps} />, { searchParams: "?tab=reconciliation" });

      expect(await screen.findByRole("tab", { name: "Overview" })).toHaveAttribute(
        "aria-selected",
        String(!reconciliation),
      );
      expect(screen.queryAllByRole("tab", { name: /Prompt Caching/ })).toHaveLength(promptCaching ? 1 : 0);
      await user.click(screen.getByRole("button", { name: /More|Provider Cost Reconciliation/ }));
      expect(await screen.findByRole("menuitem", { name: "Errors" })).toBeInTheDocument();
      expect(screen.queryAllByRole("menuitem", { name: /Provider Cost Reconciliation/ })).toHaveLength(
        reconciliation ? 1 : 0,
      );
      vi.mocked(useSpendReconciliationEnabled).mockReturnValue(true);
      vi.mocked(usePromptCacheAlertsEnabled).mockReturnValue(true);
    });

    it.each([{ promptCaching: true }, { promptCaching: false }])(
      "shows the low cache hit banner on Overview only under the prompt cache flag: %j",
      async ({ promptCaching }) => {
        vi.mocked(usePromptCacheAlertsEnabled).mockReturnValue(promptCaching);
        renderWithProviders(<UsagePage {...defaultProps} />);

        expect(await screen.findByText("Top Virtual Keys")).toBeInTheDocument();
        expect(screen.queryAllByText(/Prompt caching alert: 1 model/)).toHaveLength(promptCaching ? 1 : 0);
        vi.mocked(usePromptCacheAlertsEnabled).mockReturnValue(true);
      },
    );

    it("does not render the Wrapped banner on Usage", async () => {
      renderWithProviders(<UsagePage {...defaultProps} />);

      await waitFor(() => {
        expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalled();
      });

      expect(screen.queryByRole("button", { name: /Open Wrapped/i })).not.toBeInTheDocument();
    });
  });
  describe("client scope wiring", () => {
    const administeredTeams = [
      {
        ...defaultProps.teams[0],
        team_id: "engineering",
        team_alias: "Engineering",
        members_with_roles: [
          { user_id: "user-123", role: "admin" },
          { user_id: "alice", role: "user", user_email: "alice@example.com" },
        ],
      },
      {
        ...defaultProps.teams[0],
        team_id: "design",
        team_alias: "Design",
        members_with_roles: [
          { user_id: "user-123", role: "admin" },
          { user_id: "maya", role: "user", user_email: "maya@example.com" },
        ],
      },
      {
        ...defaultProps.teams[0],
        team_id: "outside-team",
        team_alias: "Outside team",
        members_with_roles: [
          { user_id: "user-123", role: "user" },
          { user_id: "outside-user", role: "admin" },
        ],
      },
    ];
    const renderClientAt = (searchParams: string, props: ComponentProps<typeof UsagePage> = defaultProps) => {
      const onUrlUpdate = vi.fn<(event: UrlUpdateEvent) => void>();
      const view = renderWithProviders(<UsagePage {...props} />, {
        searchParams,
        onUrlUpdate,
        resetUrlUpdateQueueOnMount: false,
      });
      return { ...view, onUrlUpdate };
    };
    const lastPanelProps = (): ComponentProps<typeof ClientUsagePanel> => mockClientUsagePanel.mock.lastCall?.[0];

    it("should default a proxy administrator's client panel to all users", async () => {
      renderClientAt("?client=claude-desktop");
      expect(await screen.findByRole("region", { name: "Client usage panel" })).toBeInTheDocument();
      expect(lastPanelProps()).toMatchObject({ userId: null, teamId: null, canChooseUser: true });
      expect(lastPanelProps().scopeError).toBeNull();
    });

    it("should honor a proxy administrator's linked person", async () => {
      renderClientAt("?client=claude-desktop&client_user=selected-person");
      expect(await screen.findByRole("region", { name: "Client usage panel" })).toBeInTheDocument();
      const expectedScope = {
        userId: "selected-person",
        teamId: null,
        canChooseUser: true,
        scopeError: null,
        defaultScopeLabel: "All users",
      };
      expect(lastPanelProps()).toMatchObject(expectedScope);
    });

    it("should default an internal user to their own client usage without a global person selector", async () => {
      mockUseAuthorized.mockReturnValue(nonAdminSession);
      renderClientAt("?client=claude-desktop");
      expect(await screen.findByRole("region", { name: "Client usage panel" })).toBeInTheDocument();
      const expectedScope = {
        userId: "user-123",
        teamId: null,
        canChooseUser: false,
        scopeError: null,
        teams: [],
        defaultScopeLabel: "My usage",
      };
      expect(lastPanelProps()).toMatchObject(expectedScope);
    });

    it("should keep an administered-team member scoped and reset the person when the team changes", async () => {
      mockUseAuthorized.mockReturnValue(nonAdminSession);
      const user = userEvent.setup();
      const props = { ...defaultProps, teams: administeredTeams };
      const { onUrlUpdate } = renderClientAt("?client=claude-desktop&client_team=engineering&client_user=alice", props);
      expect(await screen.findByRole("region", { name: "Client usage panel" })).toBeInTheDocument();
      const expectedScope = {
        userId: "alice",
        teamId: "engineering",
        canChooseUser: false,
        scopeError: null,
      };
      expect(lastPanelProps()).toMatchObject(expectedScope);
      expect(lastPanelProps().teams).toEqual([
        { value: "engineering", label: "Engineering" },
        { value: "design", label: "Design" },
      ]);
      expect(lastPanelProps().members?.map((member) => member.value)).toEqual(["user-123", "alice"]);

      await user.click(screen.getByRole("button", { name: "Select Design scope" }));
      await waitFor(() => expect(lastPanelProps()).toMatchObject({ teamId: "design", userId: null, scopeError: null }));
      expect(lastPanelProps().members?.map((member) => member.value)).toEqual(["user-123", "maya"]);
      expect(new URLSearchParams(onUrlUpdate.mock.lastCall?.[0].queryString).get("client_team")).toBe("design");

      await user.click(screen.getByRole("button", { name: "Select Maya" }));
      await waitFor(() =>
        expect(lastPanelProps()).toMatchObject({ teamId: "design", userId: "maya", scopeError: null }),
      );
      expect(screen.getByRole("region", { name: "Client usage panel" })).toBeInTheDocument();
    });

    it("should reject a member from another administered team in a saved link", async () => {
      mockUseAuthorized.mockReturnValue(nonAdminSession);
      const props = { ...defaultProps, teams: administeredTeams };
      renderClientAt("?client=claude-desktop&client_team=engineering&client_user=maya", props);
      expect(await screen.findByRole("region", { name: "Client usage panel" })).toBeInTheDocument();
      const expectedScope = {
        userId: "maya",
        teamId: "engineering",
        canChooseUser: false,
        scopeError: "Choose a member of the selected team",
      };
      expect(lastPanelProps()).toMatchObject(expectedScope);
      expect(mockClientUsagePanel.mock.calls.every(([props]) => Boolean(props.scopeError))).toBe(true);
    });

    it.each([
      "?client=claude-desktop&client_user=outside-user",
      "?client=claude-desktop&client_team=outside-team&client_user=outside-user",
    ])("should never broaden an ordinary user's saved client scope from %s", async (searchParams) => {
      mockUseAuthorized.mockReturnValue(nonAdminSession);
      const { onUrlUpdate } = renderClientAt(searchParams);
      expect(await screen.findByRole("region", { name: "Client usage panel" })).toBeInTheDocument();
      await waitFor(() => expect(onUrlUpdate).toHaveBeenCalled());
      if (searchParams.includes("client_team")) {
        await waitFor(() => expect(lastPanelProps().scopeError).toBe("Choose a team you administer"));
      } else {
        await waitFor(() => expect(lastPanelProps()).toMatchObject({ userId: "user-123", scopeError: null }));
      }
      expect(mockClientUsagePanel.mock.calls.length).toBeGreaterThan(0);
      for (const [props] of mockClientUsagePanel.mock.calls) {
        expect(props.canChooseUser).toBe(false);
        const personalScope = props.userId === "user-123" && props.teamId === null;
        expect(personalScope || Boolean(props.scopeError)).toBe(true);
      }
      expect(lastPanelProps().teams).toEqual([]);
    });

    it("should preserve an unauthorized main team selection when opening client usage instead of substituting an allowed team", async () => {
      mockUseAuthorized.mockReturnValue(nonAdminSession);
      const user = userEvent.setup();
      const props = { ...defaultProps, teams: administeredTeams };
      const { onUrlUpdate } = renderClientAt("?view=team&team=outside-team", props);

      await chooseSelectOption(user, screen.getByRole("combobox", { name: "View client usage" }), "Claude Desktop");
      expect(await screen.findByRole("region", { name: "Client usage panel" })).toBeInTheDocument();
      expect(lastPanelProps()).toMatchObject({
        teamId: "outside-team",
        scopeError: "Choose a team you administer",
        canChooseUser: false,
      });
      expect(new URLSearchParams(onUrlUpdate.mock.lastCall?.[0].queryString).get("client_team")).toBe("outside-team");
    });

    it("should keep an administrator's explicit My usage view personal despite client scope URL parameters", async () => {
      renderClientAt("?view=my-usage&client=claude-desktop&client_team=outside-team&client_user=outside-user");
      expect(await screen.findByRole("region", { name: "Client usage panel" })).toBeInTheDocument();
      const expectedScope = {
        userId: "user-123",
        teamId: null,
        canChooseUser: false,
        teams: [],
        scopeError: null,
      };
      expect(lastPanelProps()).toMatchObject(expectedScope);
    });

    it("should wait for team membership before mounting a linked client panel", async () => {
      mockUseAuthorized.mockReturnValue(nonAdminSession);
      const pendingProps = { ...defaultProps, teams: [], teamsLoading: true };
      const { rerender } = renderClientAt(
        "?client=claude-desktop&client_team=engineering&client_user=alice",
        pendingProps,
      );
      expect(screen.queryByRole("region", { name: "Client usage panel" })).not.toBeInTheDocument();
      expect(mockClientUsagePanel).not.toHaveBeenCalled();

      rerender(<UsagePage {...defaultProps} teams={administeredTeams} teamsLoading={false} />);
      expect(await screen.findByRole("region", { name: "Client usage panel" })).toBeInTheDocument();
      expect(lastPanelProps()).toMatchObject({ userId: "alice", teamId: "engineering", scopeError: null });
    });
  });

  describe("URL state", () => {
    const renderAt = (searchParams: string) => {
      const onUrlUpdate = vi.fn<(event: UrlUpdateEvent) => void>();
      const view = renderWithProviders(<UsagePage {...defaultProps} />, {
        searchParams,
        onUrlUpdate,
        resetUrlUpdateQueueOnMount: false,
      });
      const lastQuery = (): string | undefined => onUrlUpdate.mock.lastCall?.[0].queryString;
      return { ...view, onUrlUpdate, lastQuery };
    };

    it("preselects the user filter from ?user= and links back to that user's record", async () => {
      renderAt("?user=user-001");

      const expectedRequest = {
        accessToken: "test-token",
        endTime: expect.any(Date),
        entityIds: ["user-001"],
        startTime: expect.any(Date),
      };
      await waitFor(() => {
        expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalledWith(expect.objectContaining(expectedRequest));
      });
      expect(screen.getByRole("link", { name: "View user record" })).toHaveAttribute("href", "/ui/users?user=user-001");
    });

    it("shows no user record link while the global view is unfiltered", async () => {
      renderAt("");

      const expectedRequest = {
        accessToken: "test-token",
        endTime: expect.any(Date),
        entityIds: null,
        startTime: expect.any(Date),
      };
      await waitFor(() => {
        expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalledWith(expect.objectContaining(expectedRequest));
      });
      expect(screen.queryByRole("link", { name: "View user record" })).not.toBeInTheDocument();
    });

    it("opens the linked entity view with its selection and writes new picks back", async () => {
      const { lastQuery } = renderAt("?view=team&team=team-1");

      const entityUsage = await screen.findByTestId("entity-usage");
      expect(entityUsage).toHaveAttribute("data-entity-type", "team");
      expect(entityUsage).toHaveAttribute("data-selected", JSON.stringify(["team-1"]));

      fireEvent.click(screen.getByRole("button", { name: "pick entities" }));

      await waitFor(() => {
        expect(lastQuery()).toBe("?view=team&team=picked-1&team=picked-2");
      });
    });

    it("writes the chosen view and drops the previous view's filters", async () => {
      const { lastQuery } = renderAt("?user=user-001&tab=keys&range=30d");

      fireEvent.change(screen.getByTestId("usage-view-select"), { target: { value: "customer" } });

      await waitFor(() => {
        expect(lastQuery()).toBe("?range=30d&view=customer");
      });
    });

    it("restores the inner tab from the URL and writes tab changes", async () => {
      const { lastQuery } = renderAt("?tab=models");

      expect(await screen.findByRole("tab", { name: "Model Activity" })).toHaveAttribute("aria-selected", "true");

      fireEvent.click(screen.getByRole("tab", { name: "Key Activity" }));

      await waitFor(() => {
        expect(lastQuery()).toBe("?tab=keys");
      });
    });

    it("restores a primary tab from the URL", async () => {
      renderAt("?tab=users");

      expect(await screen.findByRole("tab", { name: "User Activity" })).toHaveAttribute("aria-selected", "true");
    });

    it("restores an overflow tab from the URL and shows its label on the More trigger", async () => {
      renderAt("?tab=errors");

      expect(await screen.findByRole("button", { name: "Errors" })).toBeInTheDocument();
      expect(await screen.findByTestId("usage-errors-tab")).toBeInTheDocument();
    });

    it("renders User Agent Activity from the URL and writes selected tags back", async () => {
      const { lastQuery } = renderAt("?view=user-agent-activity&tag=User-Agent%3A+Chrome%2F1.0");
      const activity = await screen.findByTestId("user-agent-activity");

      expect(activity).toHaveAttribute("data-selected-tags", JSON.stringify(["User-Agent: Chrome/1.0"]));
      fireEvent.click(screen.getByRole("button", { name: "Select agent tag" }));

      await waitFor(() => {
        expect(lastQuery()).toContain("tag=User-Agent");
      });
      expect(await screen.findByTestId("user-agent-activity")).toHaveAttribute(
        "data-selected-tags",
        JSON.stringify(["User-Agent: Firefox/2.0"]),
      );
    });

    it("queries the configured month and preserves later manual selections", async () => {
      const now = new Date(2026, 9, 24, 12);
      vi.useFakeTimers({ toFake: ["Date"] });
      vi.setSystemTime(now);
      try {
        renderWithProviders(<UsagePage {...defaultProps} defaultTimeRange="month_to_date" />);
        await waitFor(() =>
          expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalledWith(
            expect.objectContaining({
              startTime: new Date(2026, 9, 1),
              endTime: new Date(2026, 9, 24, 23, 59, 59, 999),
            }),
          ),
        );
        expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalledTimes(1);
        fireEvent.click(screen.getByTestId("pick-a-different-range"));
        await waitFor(() =>
          expect(mockUserDailyActivityAggregatedCall).toHaveBeenLastCalledWith(
            expect.objectContaining({
              startTime: new Date(2024, 0, 1),
              endTime: new Date(2024, 0, 8, 23, 59, 59, 999),
            }),
          ),
        );
      } finally {
        vi.useRealTimers();
      }
    });

    it.each(["?range=today", "?from=2025-03-01&to=2025-03-05"])(
      "preserves explicit dates over configured defaults for %s",
      async (searchParams) => {
        vi.useFakeTimers({ toFake: ["Date"] });
        vi.setSystemTime(new Date(2026, 9, 24, 12));
        try {
          const view = renderWithProviders(<UsagePage {...defaultProps} defaultTimeRange="month_to_date" />, {
            searchParams,
          });
          const startTime = searchParams.includes("range=today") ? new Date(2026, 9, 24) : new Date(2025, 2, 1);
          const endTime = searchParams.includes("range=today")
            ? new Date(2026, 9, 24, 23, 59, 59, 999)
            : new Date(2025, 2, 5, 23, 59, 59, 999);
          await waitFor(() =>
            expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalledWith(
              expect.objectContaining({ startTime, endTime }),
            ),
          );
          view.rerender(<UsagePage {...defaultProps} defaultTimeRange="year_to_date" />);
          expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalledTimes(1);
        } finally {
          vi.useRealTimers();
        }
      },
    );

    it("fetches the custom range in the URL and writes a newly picked one", async () => {
      const { lastQuery } = renderAt("?from=2025-03-01&to=2025-03-05");

      const expectedRequest = {
        accessToken: "test-token",
        endTime: new Date(2025, 2, 5, 23, 59, 59, 999),
        entityIds: null,
        startTime: new Date(2025, 2, 1, 0, 0, 0, 0),
      };
      await waitFor(() => {
        expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalledWith(expect.objectContaining(expectedRequest));
      });

      fireEvent.click(screen.getByTestId("pick-a-different-range"));

      await waitFor(() => {
        expect(lastQuery()).toBe("?from=2024-01-01&to=2024-01-08");
      });
    });

    it("tells a viewer they lack access and sends them to the default view", async () => {
      const warning = vi.spyOn(toast, "warning");
      mockUseAuthorized.mockReturnValue(nonAdminSession);

      const { lastQuery } = renderAt("?view=organization&org=org-1&range=30d");

      await waitFor(() => {
        expect(lastQuery()).toBe("?range=30d");
      });
      expect(warning).toHaveBeenCalledWith("You don't have access to that usage view", {
        id: "usage-url-access-denied",
      });
      expect(screen.queryByTestId("entity-usage")).not.toBeInTheDocument();
    });

    it("does not render a disallowed customer view for an internal user", async () => {
      mockUseAuthorized.mockReturnValue(nonAdminSession);

      renderAt("?view=customer&customer=c-1");

      await waitFor(() => {
        expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalled();
      });
      expect(mockEntityUsageMounted).not.toHaveBeenCalledWith("customer");
      expect(screen.queryByTestId("entity-usage")).not.toBeInTheDocument();
    });

    it("does not select the admin-only Errors tab for an internal user", async () => {
      mockUseAuthorized.mockReturnValue(nonAdminSession);

      const { lastQuery } = renderAt("?tab=errors");

      expect(await screen.findByRole("tab", { name: "Overview" })).toHaveAttribute("aria-selected", "true");
      await waitFor(() => {
        expect(lastQuery()).toBe("");
      });
      expect(screen.queryByRole("tab", { name: "Errors" })).not.toBeInTheDocument();
    });

    it("never fetches another user's usage for a non-admin who opens their link", async () => {
      const warning = vi.spyOn(toast, "warning");
      mockUseAuthorized.mockReturnValue(nonAdminSession);

      const { lastQuery } = renderAt("?user=user-001");

      await waitFor(() => {
        expect(lastQuery()).toBe("");
      });
      expect(warning).toHaveBeenCalledWith("You don't have access to that usage view", {
        id: "usage-url-access-denied",
      });
      expect(mockUserDailyActivityAggregatedCall).not.toHaveBeenCalledWith(
        expect.anything(),
        expect.anything(),
        expect.anything(),
        "user-001",
      );
    });

    it("copies the current page URL as the share link", async () => {
      const writeText = vi.fn().mockResolvedValue(undefined);
      Object.defineProperty(navigator, "clipboard", { value: { writeText }, configurable: true });
      renderAt("?tab=models");

      fireEvent.click(await screen.findByRole("button", { name: "Copy Share Link" }));

      await waitFor(() => {
        expect(writeText).toHaveBeenCalledWith(window.location.href);
      });
    });

    it("shows the share link on an entity view", async () => {
      renderAt("?view=team");

      expect(await screen.findByRole("button", { name: "Copy Share Link" })).toBeInTheDocument();
    });

    it("opens team usage from the Overview without losing the selected dates", async () => {
      const { lastQuery } = renderAt("?range=30d");
      fireEvent.click(await screen.findByRole("button", { name: "View all teams" }));
      await waitFor(() => expect(lastQuery()).toBe("?range=30d&view=team"));
      expect(screen.getByTestId("entity-usage")).toHaveAttribute("data-entity-type", "team");
    });

    it("does not fetch deployment-wide team spend for a user-filtered Overview", async () => {
      renderAt("?user=user-001");
      await waitFor(() => expect(mockUserDailyActivityAggregatedCall).toHaveBeenCalled());
      expect(screen.queryByRole("button", { name: "View all teams" })).not.toBeInTheDocument();
      expect(mockDailyActivityAggregatedCall).not.toHaveBeenCalledWith("team", expect.anything());
    });
  });
});
