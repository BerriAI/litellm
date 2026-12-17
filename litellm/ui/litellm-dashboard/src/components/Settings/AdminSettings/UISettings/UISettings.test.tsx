import { render, screen, fireEvent, act } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { chooseSelectOption } from "@/../tests/test-utils";
import userEvent from "@testing-library/user-event";
import UISettings from "./UISettings";
import { toast } from "@/lib/toast";

vi.mock("./BackgroundChatSettings", () => ({ default: () => null }));

const mockUseAuthorized = vi.hoisted(() => vi.fn());
const mockUseUISettings = vi.hoisted(() => vi.fn());
const mockUseUpdateUISettings = vi.hoisted(() => vi.fn());

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  __esModule: true,
  default: mockUseAuthorized,
}));

vi.mock("@/app/(dashboard)/hooks/uiSettings/useUISettings", () => ({
  useUISettings: mockUseUISettings,
}));

vi.mock("@/app/(dashboard)/hooks/uiSettings/useUpdateUISettings", () => ({
  useUpdateUISettings: mockUseUpdateUISettings,
}));

const buildSettingsResponse = (overrides?: Partial<Record<string, unknown>>) => ({
  data: {
    field_schema: {
      description: "UI settings description",
      properties: {
        disable_model_add_for_internal_users: {
          description: "Disable model add for internal users",
        },
        disable_team_admin_delete_team_user: {
          description: "Disable team admin delete team user",
        },
        show_agents_and_mcp_on_public_ai_hub: { description: "List published agents and MCP servers." },
        require_auth_for_public_ai_hub: {
          description: "Require authentication for public AI Hub",
        },
      },
    },
    values: {
      disable_model_add_for_internal_users: false,
      disable_team_admin_delete_team_user: false,
      require_auth_for_public_ai_hub: false,
    },
  },
  isLoading: false,
  isError: false,
  error: null,
  ...overrides,
});

describe("UISettings", () => {
  it("lets a proxy admin enable Lens self-service", () => {
    mockUseAuthorized.mockReturnValue({ accessToken: "test-token", userRole: "proxy_admin" });
    const mutate = vi.fn();
    mockUseUpdateUISettings.mockReturnValue({ mutate, isPending: false, error: null });
    render(<UISettings />);

    const toggle = screen.getByRole("switch", { name: "Allow users to opt out of Lens collection" });
    expect(toggle).not.toBeChecked();
    fireEvent.click(toggle);
    expect(mutate).toHaveBeenCalledWith({ allow_lens_self_opt_out: true }, expect.any(Object));
  });

  it.each([
    ["No access", "none"],
    ["Own and team usage", "own_and_team_usage"],
  ])("saves internal Aria access %s", async (label, value) => {
    const mutate = vi.fn();
    mockUseUISettings.mockReturnValue(buildSettingsResponse());
    mockUseUpdateUISettings.mockReturnValue({ mutate, isPending: false, error: null });
    render(<UISettings />);
    const select = screen.getByRole("combobox", { name: "Aria access for internal users" });
    expect(select).toHaveTextContent("Own usage only");
    await chooseSelectOption(userEvent.setup(), select, label);
    expect(mutate).toHaveBeenCalledWith({ aria_internal_user_access: value }, expect.any(Object));
  });

  it("keeps configuration-owned internal Aria access read-only", () => {
    mockUseUISettings.mockReturnValue(
      buildSettingsResponse({
        data: {
          values: { aria_internal_user_access: "none" },
          source: { aria_internal_user_access: "config" },
        },
      }),
    );
    render(<UISettings />);
    expect(screen.getByRole("combobox", { name: "Aria access for internal users" })).toBeDisabled();
    expect(screen.getByRole("combobox", { name: "Aria access for internal users" })).toHaveTextContent("No access");
  });
  beforeEach(() => {
    vi.clearAllMocks();
    mockUseAuthorized.mockReturnValue({ accessToken: "test-token" });
    mockUseUISettings.mockReturnValue(buildSettingsResponse());
    mockUseUpdateUISettings.mockReturnValue({
      mutate: vi.fn(),
      isPending: false,
      error: null,
    });
  });

  it("saves the selected deployment default through existing UI settings", async () => {
    const mutate = vi.fn();
    mockUseUpdateUISettings.mockReturnValue({ mutate, isPending: false, error: null });
    render(<UISettings />);
    expect(screen.getByRole("combobox", { name: "Default Usage time range" })).toHaveTextContent("Month to date");
    await chooseSelectOption(
      userEvent.setup(),
      screen.getByRole("combobox", { name: "Default Usage time range" }),
      "Last 7 days",
    );
    expect(mutate).toHaveBeenCalledWith({ usage_default_time_range: "last_7_days" }, expect.any(Object));
  });

  it("shows configuration-owned defaults without offering an ineffective override", () => {
    mockUseUISettings.mockReturnValue(
      buildSettingsResponse({
        data: {
          values: { usage_default_time_range: "year_to_date" },
          source: { usage_default_time_range: "config" },
        },
      }),
    );
    render(<UISettings />);
    expect(screen.getByRole("combobox", { name: "Default Usage time range" })).toHaveTextContent("Year to date");
    expect(screen.getByRole("combobox", { name: "Default Usage time range" })).toBeDisabled();
    expect(screen.getByText("Managed by the deployment configuration.")).toBeInTheDocument();
  });

  it("should render", () => {
    render(<UISettings />);

    expect(screen.getByText("UI Settings")).toBeInTheDocument();
    expect(screen.getByRole("switch", { name: "Disable model add for internal users" })).toBeInTheDocument();
    expect(screen.getByRole("switch", { name: "Disable team admin delete team user" })).toBeInTheDocument();
    expect(screen.getByRole("switch", { name: "Require authentication for public AI Hub" })).toBeInTheDocument();
  });

  it.each([false, true])("saves the deployment Aria visibility toggle from %s", (disabled) => {
    const mutate = vi.fn();
    mockUseUISettings.mockReturnValue(buildSettingsResponse({ data: { values: { disable_aria: disabled } } }));
    mockUseUpdateUISettings.mockReturnValue({ mutate, isPending: false, error: null });
    render(<UISettings />);
    const toggle = screen.getByRole("switch", { name: "Hide Aria Agent for everyone" });
    if (disabled) expect(toggle).toBeChecked();
    else expect(toggle).not.toBeChecked();
    fireEvent.click(toggle);
    expect(mutate).toHaveBeenCalledWith({ disable_aria: !disabled }, expect.any(Object));
  });

  it("keeps configuration-owned Aria visibility read-only", () => {
    mockUseUISettings.mockReturnValue(
      buildSettingsResponse({ data: { values: { disable_aria: true }, source: { disable_aria: "config" } } }),
    );
    render(<UISettings />);
    expect(screen.getByRole("switch", { name: "Hide Aria Agent for everyone" })).toBeChecked();
    expect(screen.getByRole("switch", { name: "Hide Aria Agent for everyone" })).toHaveAttribute(
      "aria-disabled",
      "true",
    );
    expect(screen.getByText("Managed by the deployment configuration.")).toBeInTheDocument();
  });

  it.each([false, true])("saves the deployment blog posts visibility toggle from %s", (disabled) => {
    const mutate = vi.fn();
    mockUseUISettings.mockReturnValue(buildSettingsResponse({ data: { values: { disable_blog_posts: disabled } } }));
    mockUseUpdateUISettings.mockReturnValue({ mutate, isPending: false, error: null });
    render(<UISettings />);
    const toggle = screen.getByRole("switch", { name: "Hide blog posts for everyone" });
    if (disabled) expect(toggle).toBeChecked();
    else expect(toggle).not.toBeChecked();
    fireEvent.click(toggle);
    expect(mutate).toHaveBeenCalledWith({ disable_blog_posts: !disabled }, expect.any(Object));
  });

  it("keeps configuration-owned blog posts visibility read-only", () => {
    mockUseUISettings.mockReturnValue(
      buildSettingsResponse({
        data: { values: { disable_blog_posts: true }, source: { disable_blog_posts: "config" } },
      }),
    );
    render(<UISettings />);
    const toggle = screen.getByRole("switch", { name: "Hide blog posts for everyone" });
    expect(toggle).toBeChecked();
    expect(toggle).toHaveAttribute("aria-disabled", "true");
    expect(screen.getByText("Managed by the deployment configuration.")).toBeInTheDocument();
  });

  it("should toggle setting and call update", () => {
    const mutateMock = vi.fn((_settings, options) => {
      options?.onSuccess?.();
    });

    mockUseUpdateUISettings.mockReturnValue({
      mutate: mutateMock,
      isPending: false,
      error: null,
    });

    render(<UISettings />);

    const toggle = screen.getByRole("switch", { name: "Disable model add for internal users" });

    act(() => {
      fireEvent.click(toggle);
    });

    expect(mutateMock).toHaveBeenCalledWith(
      { disable_model_add_for_internal_users: true },
      expect.objectContaining({
        onSuccess: expect.any(Function),
        onError: expect.any(Function),
      }),
    );
    expect(toast.success).toHaveBeenCalledWith("UI settings updated successfully");
  });

  it("should toggle disable team admin delete team user setting and call update", () => {
    const mutateMock = vi.fn((_settings, options) => {
      options?.onSuccess?.();
    });

    mockUseUpdateUISettings.mockReturnValue({
      mutate: mutateMock,
      isPending: false,
      error: null,
    });

    render(<UISettings />);

    const toggle = screen.getByRole("switch", { name: "Disable team admin delete team user" });

    act(() => {
      fireEvent.click(toggle);
    });

    expect(mutateMock).toHaveBeenCalledWith(
      { disable_team_admin_delete_team_user: true },
      expect.objectContaining({
        onSuccess: expect.any(Function),
        onError: expect.any(Function),
      }),
    );
    expect(toast.success).toHaveBeenCalledWith("UI settings updated successfully");
  });

  it("disconnects Moyai by patching moyai_url to null", () => {
    const mutateMock = vi.fn((_settings, options) => {
      options?.onSuccess?.();
    });

    mockUseUpdateUISettings.mockReturnValue({
      mutate: mutateMock,
      isPending: false,
      error: null,
    });
    mockUseUISettings.mockReturnValue(
      buildSettingsResponse({
        data: {
          ...buildSettingsResponse().data,
          values: {
            ...buildSettingsResponse().data.values,
            enable_moyai_ui: true,
            moyai_url: "https://moyai.example.com",
          },
        },
      }),
    );

    render(<UISettings />);

    expect(screen.getByText("Connected to https://moyai.example.com")).toBeInTheDocument();
    act(() => {
      fireEvent.click(screen.getByRole("button", { name: "Disconnect" }));
    });

    expect(mutateMock).toHaveBeenCalledWith(
      { moyai_url: null },
      expect.objectContaining({ onSuccess: expect.any(Function) }),
    );
  });

  it("shows a link to the Moyai page when not connected", () => {
    render(<UISettings />);

    expect(screen.getByText("Not connected")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Connect from the Moyai page" })).toHaveAttribute("href", "/ui/moyai");
  });

  it("shows Moyai as disabled without a connect link when an admin turns it off", () => {
    mockUseUISettings.mockReturnValue(
      buildSettingsResponse({
        data: {
          ...buildSettingsResponse().data,
          values: { ...buildSettingsResponse().data.values, enable_moyai_ui: false },
        },
      }),
    );
    render(<UISettings />);

    expect(screen.getByText("Disabled")).toBeInTheDocument();
    expect(screen.queryByText("Not connected")).not.toBeInTheDocument();
    expect(screen.queryByRole("link", { name: "Connect from the Moyai page" })).not.toBeInTheDocument();
  });

  it("locks the Moyai switch when the config file owns enable_moyai_ui", () => {
    mockUseUISettings.mockReturnValue(
      buildSettingsResponse({
        data: {
          ...buildSettingsResponse().data,
          values: { ...buildSettingsResponse().data.values, enable_moyai_ui: false },
          source: { enable_moyai_ui: "config" },
        },
      }),
    );
    render(<UISettings />);

    expect(screen.getByRole("switch", { name: "Enable Moyai" })).toHaveAttribute("aria-disabled", "true");
    expect(screen.getByText(/Managed by general_settings.enable_moyai_ui in the config file/)).toBeInTheDocument();
  });

  it("turns Moyai off by patching enable_moyai_ui", () => {
    const mutateMock = vi.fn((_settings, options) => {
      options?.onSuccess?.();
    });
    mockUseUpdateUISettings.mockReturnValue({ mutate: mutateMock, isPending: false, error: null });
    mockUseUISettings.mockReturnValue(
      buildSettingsResponse({
        data: {
          ...buildSettingsResponse().data,
          values: { ...buildSettingsResponse().data.values, enable_moyai_ui: true },
        },
      }),
    );
    render(<UISettings />);

    act(() => {
      fireEvent.click(screen.getByRole("switch", { name: "Enable Moyai" }));
    });

    expect(mutateMock).toHaveBeenCalledWith(
      { enable_moyai_ui: false },
      expect.objectContaining({ onSuccess: expect.any(Function) }),
    );
    expect(toast.success).toHaveBeenCalledWith("UI settings updated successfully");
  });

  it.each([
    ["Require authentication for public AI Hub", "require_auth_for_public_ai_hub"],
    ["Show Agent Hub and MCP Hub on public AI Hub", "show_agents_and_mcp_on_public_ai_hub"],
  ])("enables %s", (name, key) => {
    mockUseAuthorized.mockReturnValue({ accessToken: "test-token", userRole: "proxy_admin" });
    const mutateMock = vi.fn((_settings, options) => {
      options?.onSuccess?.();
    });

    mockUseUpdateUISettings.mockReturnValue({
      mutate: mutateMock,
      isPending: false,
      error: null,
    });

    render(<UISettings />);

    const toggle = screen.getByRole("switch", { name });
    expect(toggle).not.toBeChecked();

    act(() => {
      fireEvent.click(toggle);
    });

    expect(mutateMock).toHaveBeenCalledWith(
      { [key]: true },
      expect.objectContaining({
        onSuccess: expect.any(Function),
        onError: expect.any(Function),
      }),
    );
    expect(toast.success).toHaveBeenCalledWith("UI settings updated successfully");
  });

  it.each([
    { userRole: "proxy_admin", isViewOnly: true, supported: true },
    { userRole: "internal_user", isViewOnly: false, supported: true },
    { userRole: "proxy_admin", isViewOnly: false, supported: false },
  ])(
    "hides the catalog switch when unavailable to $userRole (viewOnly=$isViewOnly, supported=$supported)",
    ({ supported, ...role }) => {
      mockUseAuthorized.mockReturnValue({ ...role, accessToken: "test-token" });
      if (!supported) mockUseUISettings.mockReturnValue(buildSettingsResponse({ data: { values: {} } }));
      render(<UISettings />);
      expect(screen.queryByRole("switch", { name: /Agent Hub and MCP Hub/ })).not.toBeInTheDocument();
    },
  );

  it("keeps a configuration-owned Agent Hub and MCP Hub switch read-only", () => {
    mockUseAuthorized.mockReturnValue({ accessToken: "test-token", userRole: "proxy_admin" });
    const { data } = buildSettingsResponse();
    mockUseUISettings.mockReturnValue({
      data: {
        ...data,
        values: { show_agents_and_mcp_on_public_ai_hub: true },
        source: { show_agents_and_mcp_on_public_ai_hub: "config" },
      },
    });
    render(<UISettings />);

    const toggle = screen.getByRole("switch", { name: "Show Agent Hub and MCP Hub on public AI Hub" });
    expect(toggle).toBeChecked();
    expect(toggle).toHaveAttribute("aria-disabled", "true");
    expect(screen.getByText("Managed by the deployment configuration.")).toBeInTheDocument();
  });

  it("should turn on UI Theme image uploads through the UI settings update", () => {
    const mutateMock = vi.fn();
    mockUseUpdateUISettings.mockReturnValue({ mutate: mutateMock, isPending: false, error: null });

    render(<UISettings />);

    act(() => {
      fireEvent.click(screen.getByRole("switch", { name: "Allow UI Theme image uploads" }));
    });

    expect(mutateMock).toHaveBeenCalledWith({ enable_ui_theme_image_uploads: true }, expect.any(Object));
  });

  it.each([
    { enabled: true, available: false, warns: true },
    { enabled: true, available: true, warns: false },
    { enabled: false, available: false, warns: false },
  ])(
    "should warn that uploads need S3 logging only when enabled=$enabled and available=$available",
    ({ enabled, available, warns }) => {
      const settings = buildSettingsResponse();
      mockUseUISettings.mockReturnValue({
        ...settings,
        data: {
          ...settings.data,
          values: { ...settings.data.values, enable_ui_theme_image_uploads: enabled },
          ui_theme_image_uploads_available: available,
        },
      });

      render(<UISettings />);

      const warning = screen.queryByText("S3 logging is not configured, so uploads are not available yet.");
      expect(warning !== null).toBe(warns);
    },
  );

  it("should lock the UI Theme image uploads switch when the config file owns the setting", () => {
    const settings = buildSettingsResponse();
    mockUseUISettings.mockReturnValue({
      ...settings,
      data: {
        ...settings.data,
        values: { ...settings.data.values, enable_ui_theme_image_uploads: true },
        source: { enable_ui_theme_image_uploads: "config" },
        ui_theme_image_uploads_available: true,
      },
    });

    render(<UISettings />);

    expect(screen.getByRole("switch", { name: "Allow UI Theme image uploads" })).toHaveAttribute(
      "aria-disabled",
      "true",
    );
    expect(screen.getByText("Managed by the deployment configuration.")).toBeInTheDocument();
  });

  it("should toggle enable Factory setting and call update", () => {
    const mutateMock = vi.fn((_settings, options) => {
      options?.onSuccess?.();
    });

    mockUseUpdateUISettings.mockReturnValue({
      mutate: mutateMock,
      isPending: false,
      error: null,
    });

    render(<UISettings />);

    const toggle = screen.getByRole("switch", { name: "Enable Factory" });
    expect(toggle).not.toBeChecked();

    act(() => {
      fireEvent.click(toggle);
    });

    expect(mutateMock).toHaveBeenCalledWith(
      { enable_factory_ui: true },
      expect.objectContaining({
        onSuccess: expect.any(Function),
        onError: expect.any(Function),
      }),
    );
    expect(toast.success).toHaveBeenCalledWith("UI settings updated successfully");
  });
});
