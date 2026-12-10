import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import userEvent from "@testing-library/user-event";

import { renderWithProviders, screen, testQueryClient, within } from "@/../tests/test-utils";
import { PluginModeProvider, type Plugin } from "@/contexts/PluginModeContext";
import { TerminologyProvider } from "@/contexts/TerminologyContext";
import { setServerRootPath } from "@/lib/serverRootPath";
import { SidebarProvider } from "@/components/ui/sidebar";

import ViewSwitcher from "./ViewSwitcher";

const { state, getUiSettingsMock, getUiConfigMock, pushMock } = vi.hoisted(() => ({
  state: { pathname: "/ui/", plugins: [] as Plugin[] },
  getUiSettingsMock: vi.fn(),
  getUiConfigMock: vi.fn(),
  pushMock: vi.fn(),
}));

vi.mock("next/navigation", () => ({ usePathname: () => state.pathname, useRouter: () => ({ push: pushMock }) }));
vi.mock("@/components/networking", () => ({
  getProxyBaseUrl: () => "",
  getUiSettings: getUiSettingsMock,
  getUiConfig: getUiConfigMock,
}));

function renderSwitcher() {
  return renderWithProviders(
    <TerminologyProvider>
      <PluginModeProvider accessToken="test-session">
        <ViewSwitcher />
      </PluginModeProvider>
    </TerminologyProvider>,
  );
}

describe("ViewSwitcher", () => {
  const originalLocation = window.location;
  const assignSpy = vi.fn();

  beforeEach(() => {
    state.pathname = "/ui/";
    state.plugins = [];
    setServerRootPath("/");
    localStorage.clear();
    getUiSettingsMock.mockResolvedValue({ values: { enable_chat_ui: false } });
    getUiConfigMock.mockResolvedValue({ use_si_terminology: false });
    Object.defineProperty(window, "location", {
      configurable: true,
      value: { href: "http://localhost:3000/ui/", origin: "http://localhost:3000", assign: assignSpy },
    });
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        if (String(input) === "/api/plugins") return Response.json(state.plugins);
        throw new Error(`Unexpected switcher request: ${String(input)}`);
      }),
    );
  });

  afterEach(() => {
    pushMock.mockClear();
    assignSpy.mockClear();
    Object.defineProperty(window, "location", { configurable: true, value: originalLocation });
    testQueryClient.clear();
    localStorage.clear();
    setServerRootPath("/");
    vi.clearAllMocks();
    vi.unstubAllGlobals();
    vi.unstubAllEnvs();
  });

  it("should render the workspace selector and keep disabled Chat unavailable", async () => {
    const user = userEvent.setup();
    renderSwitcher();

    await user.click(screen.getByRole("button", { name: "Switch workspace, current: AI Gateway" }));
    const chat = await screen.findByRole("menuitem", {
      name: "Chat Chat UI for using LLMs, MCPs, Agents Admins can enable in Settings",
    });
    expect(chat).toHaveAttribute("aria-disabled", "true");
    expect(within(chat).queryByRole("img")).not.toBeInTheDocument();
    expect(assignSpy).not.toHaveBeenCalled();
  });

  it("should name the gateway SI Gateway when the proxy asks for SI terminology", async () => {
    getUiConfigMock.mockResolvedValue({ use_si_terminology: true });
    const user = userEvent.setup();
    renderSwitcher();

    await user.click(await screen.findByRole("button", { name: "Switch workspace, current: SI Gateway" }));
    expect(await screen.findByRole("menuitem", { name: "SI Gateway" })).toBeInTheDocument();
    expect(screen.queryByRole("menuitem", { name: "AI Gateway" })).not.toBeInTheDocument();
  });

  it("should show the active plugin and switch plugin modes within the gateway", async () => {
    state.plugins = [
      { name: "metrics", display_name: "Metrics", url: "/metrics" },
      { name: "obs", display_name: "Observability", url: "/observability" },
    ];
    localStorage.setItem("litellm_plugin_mode", "metrics");
    const user = userEvent.setup();
    renderSwitcher();

    await user.click(await screen.findByRole("button", { name: "Switch workspace, current: Metrics" }));
    await user.click(await screen.findByRole("menuitem", { name: "Observability" }));
    expect(screen.getByRole("button", { name: "Switch workspace, current: Observability" })).toBeInTheDocument();
    expect(assignSpy).not.toHaveBeenCalled();
  });

  it("should open Customer Management at the customers page and come back to the gateway", async () => {
    const user = userEvent.setup();
    renderSwitcher();

    await user.click(screen.getByRole("button", { name: "Switch workspace, current: AI Gateway" }));
    await user.click(
      await screen.findByRole("menuitem", { name: "Customer Management Customer organizations and usage" }),
    );
    expect(pushMock).toHaveBeenCalledWith("/ui/customers");
    expect(assignSpy).not.toHaveBeenCalled();
    expect(localStorage.getItem("litellm_plugin_mode")).toBeNull();
  });

  it("should route back to the gateway from Customer Management mode instead of only flipping the mode", async () => {
    localStorage.setItem("litellm_plugin_mode", "customer-portal");
    const user = userEvent.setup();
    renderSwitcher();

    const switcher = await screen.findByRole("button", { name: "Switch workspace, current: Customer Management" });
    expect(switcher).toHaveTextContent(/^Customer Management$/);
    await user.click(switcher);
    await user.click(await screen.findByRole("menuitem", { name: /^AI Gateway/ }));
    expect(pushMock).toHaveBeenCalledWith("/ui/api-keys");
  });

  it("should open the existing Chat page until the new Chat is opted into", async () => {
    getUiSettingsMock.mockResolvedValue({ values: { enable_chat_ui: true } });
    const user = userEvent.setup();
    renderSwitcher();

    await user.click(screen.getByRole("button", { name: "Switch workspace, current: AI Gateway" }));
    await user.click(await screen.findByRole("menuitem", { name: "Chat Chat UI for using LLMs, MCPs, Agents" }));
    expect(assignSpy).toHaveBeenCalledWith("/ui/chat");
  });

  it("should navigate from the gateway to the new Chat without changing plugin mode", async () => {
    getUiSettingsMock.mockResolvedValue({ values: { enable_chat_ui: true, enable_new_chat_ui: true } });
    const user = userEvent.setup();
    renderSwitcher();

    await user.click(screen.getByRole("button", { name: "Switch workspace, current: AI Gateway" }));
    const chat = await screen.findByRole("menuitem", { name: "Chat Chat UI for using LLMs, MCPs, Agents" });
    await user.click(chat);
    expect(assignSpy).toHaveBeenCalledWith("/ui/conversations");
    expect(localStorage.getItem("litellm_plugin_mode")).toBeNull();
  });

  it.each(["/ui/chat", "/ui/chat/", "/ui/chat/models", "/ui/conversations", "/ui/conversations/"])(
    "should identify Chat at %s and navigate back while settings are loading",
    async (pathname) => {
      state.pathname = pathname;
      getUiSettingsMock.mockImplementation(() => new Promise(() => {}));
      const user = userEvent.setup();
      renderSwitcher();

      const trigger = screen.getByRole("button", { name: "Switch workspace, current: Chat" });
      expect(trigger).toHaveTextContent("Chat");
      expect(within(trigger).queryByRole("img")).not.toBeInTheDocument();
      await user.click(trigger);
      await user.click(await screen.findByRole("menuitem", { name: "AI Gateway" }));
      expect(assignSpy).toHaveBeenCalledWith("/ui/");
      expect(localStorage.getItem("litellm_plugin_mode")).toBe("ai-gateway");
    },
  );

  it("should preserve a proxy mount path when switching from a Chat subpage to a plugin", async () => {
    setServerRootPath("/gateway");
    state.pathname = "/gateway/ui/chat/models/";
    state.plugins = [{ name: "metrics", display_name: "Metrics", url: "/metrics" }];
    getUiSettingsMock.mockImplementation(() => new Promise(() => {}));
    const user = userEvent.setup();
    renderSwitcher();

    await user.click(screen.getByRole("button", { name: "Switch workspace, current: Chat" }));
    await user.click(await screen.findByRole("menuitem", { name: "Metrics" }));
    expect(assignSpy).toHaveBeenCalledWith("/gateway/ui/");
    expect(localStorage.getItem("litellm_plugin_mode")).toBe("metrics");
  });

  it.each(["/chat", "/ui/chat", "/ui/chat/models", "/conversations"])(
    "should keep Chat identity and gateway navigation at the development route %s",
    async (pathname) => {
      vi.stubEnv("NODE_ENV", "development");
      state.pathname = pathname;
      const user = userEvent.setup();
      renderSwitcher();

      await user.click(screen.getByRole("button", { name: "Switch workspace, current: Chat" }));
      await user.click(await screen.findByRole("menuitem", { name: "AI Gateway" }));
      expect(assignSpy).toHaveBeenCalledWith("/");
    },
  );

  it.each(["/ui/moyai", "/ui/moyai/sessions/one"])(
    "should identify Moyai at %s and let users switch to Chat",
    async (pathname) => {
      state.pathname = pathname;
      getUiSettingsMock.mockResolvedValue({ values: { enable_chat_ui: true, enable_new_chat_ui: true } });
      const user = userEvent.setup();
      renderSwitcher();

      const trigger = screen.getByRole("button", { name: "Switch workspace, current: Moyai" });
      expect(trigger).toHaveTextContent("Moyai");
      await user.click(trigger);
      await user.click(await screen.findByRole("menuitem", { name: "Chat Chat UI for using LLMs, MCPs, Agents" }));
      expect(assignSpy).toHaveBeenCalledWith("/ui/conversations");
    },
  );

  it("should open Lens from Chat with a full page load", async () => {
    state.pathname = "/ui/chat";
    getUiSettingsMock.mockResolvedValue({ values: { enable_chat_ui: true } });
    const user = userEvent.setup();
    renderSwitcher();

    await user.click(screen.getByRole("button", { name: "Switch workspace, current: Chat" }));
    await user.click(await screen.findByRole("menuitem", { name: "Lens Beta Agent traces and findings" }));
    expect(assignSpy).toHaveBeenCalledWith("/ui/lens");
    expect(pushMock).not.toHaveBeenCalled();
  });

  it("should open Lens from the gateway and no longer offer Moyai", async () => {
    const user = userEvent.setup();
    renderSwitcher();

    await user.click(screen.getByRole("button", { name: "Switch workspace, current: AI Gateway" }));
    expect(screen.queryByRole("menuitem", { name: /Moyai/ })).not.toBeInTheDocument();
    await user.click(await screen.findByRole("menuitem", { name: "Lens Beta Agent traces and findings" }));
    expect(pushMock).toHaveBeenCalledWith("/ui/lens");
    expect(assignSpy).not.toHaveBeenCalled();
  });

  it("should leave a plugin mode for the gateway when opening Lens", async () => {
    state.plugins = [{ name: "metrics", display_name: "Metrics", url: "/metrics" }];
    localStorage.setItem("litellm_plugin_mode", "metrics");
    const user = userEvent.setup();
    renderSwitcher();

    await user.click(await screen.findByRole("button", { name: "Switch workspace, current: Metrics" }));
    await user.click(await screen.findByRole("menuitem", { name: "Lens Beta Agent traces and findings" }));
    expect(localStorage.getItem("litellm_plugin_mode")).toBe("ai-gateway");
    expect(pushMock).toHaveBeenCalledWith("/ui/lens");
  });

  it("should name Lens as the current workspace on the Lens page and return to the gateway", async () => {
    state.pathname = "/ui/lens";
    const user = userEvent.setup();
    renderSwitcher();

    const trigger = screen.getByRole("button", { name: "Switch workspace, current: Lens" });
    expect(trigger).toHaveTextContent("Lens");
    await user.click(trigger);
    await user.click(await screen.findByRole("menuitem", { name: "AI Gateway" }));
    expect(pushMock).toHaveBeenCalledWith("/ui/");
    expect(assignSpy).not.toHaveBeenCalled();
  });

  it("should switch back to the gateway from the icon-only Lens workspace selector", async () => {
    state.pathname = "/ui/lens/";
    const user = userEvent.setup();
    renderWithProviders(
      <TerminologyProvider>
        <PluginModeProvider accessToken="test-session">
          <SidebarProvider defaultOpen={false}>
            <ViewSwitcher collapsed />
          </SidebarProvider>
        </PluginModeProvider>
      </TerminologyProvider>,
    );

    const trigger = screen.getByRole("button", { name: "Switch workspace, current: Lens" });
    expect(trigger).not.toHaveTextContent("Lens");
    await user.click(trigger);
    await user.click(await screen.findByRole("menuitem", { name: "AI Gateway" }));
    expect(pushMock).toHaveBeenCalledWith("/ui/");
  });

  it("should navigate from Moyai back to the gateway", async () => {
    state.pathname = "/ui/moyai";
    const user = userEvent.setup();
    renderSwitcher();

    await user.click(screen.getByRole("button", { name: "Switch workspace, current: Moyai" }));
    await user.click(await screen.findByRole("menuitem", { name: "AI Gateway" }));
    expect(assignSpy).toHaveBeenCalledWith("/ui/");
  });

  it("should hide Workspaces by default and show it when enable_workspaces_ui is on", async () => {
    const user = userEvent.setup();
    renderSwitcher();

    await user.click(screen.getByRole("button", { name: "Switch workspace, current: AI Gateway" }));
    expect(screen.queryByRole("menuitem", { name: /Workspaces/ })).not.toBeInTheDocument();
  });

  it("should open Workspaces from the gateway when enabled", async () => {
    getUiSettingsMock.mockResolvedValue({ values: { enable_chat_ui: false, enable_workspaces_ui: true } });
    const user = userEvent.setup();
    renderSwitcher();

    await user.click(screen.getByRole("button", { name: "Switch workspace, current: AI Gateway" }));
    await user.click(await screen.findByRole("menuitem", { name: "Workspaces Beta Hosted coding agent workspace" }));
    expect(pushMock).toHaveBeenCalledWith("/ui/workspaces");
    expect(assignSpy).not.toHaveBeenCalled();
  });

  it("should open Workspaces from Chat with a full page load when enabled", async () => {
    state.pathname = "/ui/chat";
    getUiSettingsMock.mockResolvedValue({ values: { enable_chat_ui: true, enable_workspaces_ui: true } });
    const user = userEvent.setup();
    renderSwitcher();

    await user.click(screen.getByRole("button", { name: "Switch workspace, current: Chat" }));
    await user.click(await screen.findByRole("menuitem", { name: "Workspaces Beta Hosted coding agent workspace" }));
    expect(assignSpy).toHaveBeenCalledWith("/ui/workspaces");
    expect(pushMock).not.toHaveBeenCalled();
  });

  it("should name Workspaces as the current workspace on the Workspaces page and return to the gateway", async () => {
    state.pathname = "/ui/workspaces";
    const user = userEvent.setup();
    renderSwitcher();

    const trigger = screen.getByRole("button", { name: "Switch workspace, current: Workspaces" });
    expect(trigger).toHaveTextContent("Workspaces");
    await user.click(trigger);
    await user.click(await screen.findByRole("menuitem", { name: "AI Gateway" }));
    expect(pushMock).toHaveBeenCalledWith("/ui/");
    expect(assignSpy).not.toHaveBeenCalled();
  });
});
