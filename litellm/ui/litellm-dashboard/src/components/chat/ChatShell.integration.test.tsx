import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { screen, waitFor, fireEvent, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { renderWithProviders } from "@/../tests/test-utils";
import { stubViewportMatchMedia } from "@/../tests/viewport";
import type { ReactElement } from "react";
import { ThemeProvider } from "@/contexts/ThemeContext";
import ChatShell from "./ChatShell";

const render = (ui: ReactElement) => renderWithProviders(<ThemeProvider>{ui}</ThemeProvider>);

const { mockPush, mockUsePathname, mockUseChatShell, mockLogout, uiSettings } = vi.hoisted(() => ({
  mockPush: vi.fn(),
  mockLogout: vi.fn(),
  mockUsePathname: vi.fn(() => "/ui/chat"),
  uiSettings: { enable_chat_ui: true, enable_new_chat_ui: false },
  mockUseChatShell: vi.fn(() => ({
    accessToken: "test-token",
    userEmail: "developer@example.com",
    userId: "test-user",
    conversations: [],
    activeConversationId: null,
    deleteConversation: vi.fn(),
    renameConversation: vi.fn(),
  })),
}));

vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: mockPush }),
  usePathname: mockUsePathname,
  useSearchParams: () => new URLSearchParams(),
}));
// Deterministic hrefs so navigation/active-state assertions don't depend on server_root_path.
vi.mock("@/utils/uiHref", () => ({
  uiHref: (seg: string) => `/ui/${seg}`.replace(/\/$/, "") || "/ui",
  routeSegmentForPathname: (path: string) => path.replace(/^\/ui\//, "").split("/")[0],
}));
vi.mock("@/contexts/ChatShellContext", () => ({ useChatShell: mockUseChatShell }));
vi.mock("@/app/(dashboard)/hooks/uiSettings/useUISettings", () => ({
  useUISettings: () => ({ data: { values: uiSettings } }),
}));
vi.mock("@/app/(dashboard)/hooks/useLogout", () => ({ useLogout: () => mockLogout }));

describe("ChatShell", () => {
  beforeEach(() => {
    uiSettings.enable_chat_ui = true;
    uiSettings.enable_new_chat_ui = false;
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => Response.json({ values: {} })),
    );
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    mockPush.mockClear();
    mockUsePathname.mockReturnValue("/ui/chat");
  });

  it("should render the chat workspace with a single New Chat action", () => {
    render(
      <ChatShell>
        <div />
      </ChatShell>,
    );
    expect(screen.getByRole("button", { name: "New Chat" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Models" })).not.toHaveAttribute("aria-current");
    expect(screen.getByRole("button", { name: "Workspace" })).not.toHaveAttribute("aria-current");
    expect(screen.getByRole("button", { name: /Account menu/ })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Switch workspace, current: Chat" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Search chats" })).toBeInTheDocument();
  });

  it("should mark Models active on its route and tolerate a trailing slash", () => {
    mockUsePathname.mockReturnValue("/ui/chat/models/");
    render(
      <ChatShell>
        <div />
      </ChatShell>,
    );

    expect(screen.getByRole("button", { name: "Models" })).toHaveAttribute("aria-current", "page");
    expect(screen.getByRole("button", { name: "Workspace" })).not.toHaveAttribute("aria-current");
  });

  it("should mark API Keys active while still showing the conversation list", () => {
    mockUsePathname.mockReturnValue("/ui/chat/api-keys");
    render(
      <ChatShell>
        <div />
      </ChatShell>,
    );
    expect(screen.getByRole("button", { name: "Workspace" })).toHaveAttribute("aria-current", "page");
    expect(screen.getByRole("button", { name: "Search chats" })).toBeInTheDocument();
  });

  it("should navigate through the workspace menu and retain all chat destinations", async () => {
    const user = userEvent.setup();
    render(
      <ChatShell>
        <div />
      </ChatShell>,
    );
    await user.click(screen.getByRole("button", { name: "Integrations" }));
    expect(mockPush).toHaveBeenCalledWith("/ui/chat/integrations");
    await user.click(screen.getByRole("button", { name: "Models" }));
    expect(mockPush).toHaveBeenCalledWith("/ui/chat/models");
    for (const [label, href] of [
      ["Credentials", "/ui/chat/credentials"],
      ["API Keys", "/ui/chat/api-keys"],
      ["Usage", "/ui/chat/usage"],
      ["Logs", "/ui/chat/logs"],
    ]) {
      await user.click(screen.getByRole("button", { name: "Workspace" }));
      await user.click(await screen.findByRole("menuitem", { name: label, exact: true }));
      expect(mockPush).toHaveBeenCalledWith(href);
    }
  });

  it("should mark the active workspace destination and tolerate a trailing slash", async () => {
    mockUsePathname.mockReturnValue("/ui/chat/usage/");
    const user = userEvent.setup();
    render(
      <ChatShell>
        <div />
      </ChatShell>,
    );
    expect(screen.getByRole("button", { name: "Workspace" })).toHaveAttribute("aria-current", "page");
    await user.click(screen.getByRole("button", { name: "Workspace" }));
    expect(await screen.findByRole("menuitem", { name: "Usage", exact: true })).toHaveAttribute("aria-current", "page");
    expect(screen.getByRole("menuitem", { name: "Logs", exact: true })).not.toHaveAttribute("aria-current");
  });

  it("should collapse and reopen the desktop rail", async () => {
    const user = userEvent.setup();
    render(
      <ChatShell>
        <div />
      </ChatShell>,
    );
    await user.click(screen.getByRole("button", { name: "Collapse sidebar" }));
    expect(screen.getByRole("button", { name: "Expand sidebar" })).toHaveAttribute("aria-expanded", "false");
    await user.click(screen.getByRole("button", { name: "Switch workspace, current: Chat" }));
    expect(await screen.findByRole("menuitem", { name: "AI Gateway", exact: true })).toBeInTheDocument();
    await user.keyboard("{Escape}");
    await user.click(screen.getByRole("button", { name: "Expand sidebar" }));
    expect(screen.getByRole("button", { name: "Collapse sidebar" })).toHaveAttribute("aria-expanded", "true");
  });

  it("should open mobile navigation and close it after selecting Models", async () => {
    vi.stubGlobal("innerWidth", 390);
    const user = userEvent.setup();
    render(
      <ChatShell>
        <div>Conversation content</div>
      </ChatShell>,
    );

    expect(screen.queryByRole("navigation", { name: "Chat workspace" })).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Toggle Sidebar" }));
    expect(await screen.findByRole("dialog", { name: "Sidebar" })).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Models" }));

    expect(mockPush).toHaveBeenCalledWith("/ui/chat/models");
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    expect(screen.getByText("Conversation content")).toBeInTheDocument();
  });

  it("should dismiss mobile navigation when the Chat home logo is selected", async () => {
    vi.stubGlobal("innerWidth", 390);
    const user = userEvent.setup();
    render(
      <ChatShell>
        <input aria-label="Message" />
      </ChatShell>,
    );

    await user.click(screen.getByRole("button", { name: "Toggle Sidebar" }));
    const home = await screen.findByRole("link", { name: "Chat home" });
    expect(home).toHaveAttribute("href", "/ui/chat");
    await user.click(home);

    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    await user.click(screen.getByRole("textbox", { name: "Message" }));
    expect(screen.getByRole("textbox", { name: "Message" })).toHaveFocus();
  });

  it("should close mobile navigation with Escape and restore trigger focus", async () => {
    vi.stubGlobal("innerWidth", 390);
    const user = userEvent.setup();
    render(
      <ChatShell>
        <div />
      </ChatShell>,
    );

    const trigger = screen.getByRole("button", { name: "Toggle Sidebar" });
    await user.click(trigger);
    expect(await screen.findByRole("dialog", { name: "Sidebar" })).toBeInTheDocument();
    await user.keyboard("{Escape}");

    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    await waitFor(() => expect(trigger).toHaveFocus());
  });
  it("should keep search scoped to conversations when the sidebar is collapsed", async () => {
    const user = userEvent.setup();
    render(
      <ChatShell>
        <div />
      </ChatShell>,
    );
    await user.click(screen.getByRole("button", { name: "Collapse sidebar" }));
    fireEvent.keyDown(document, { key: "k", code: "KeyK", ctrlKey: true });
    expect(await screen.findByRole("dialog", { name: "Search conversations" })).toBeInTheDocument();
    expect(screen.queryByRole("dialog", { name: "Command palette" })).not.toBeInTheDocument();
    await user.keyboard("{Escape}");
    expect(await screen.findByRole("button", { name: "Collapse sidebar" })).toHaveAttribute("aria-expanded", "true");
  });

  it("should expand the desktop rail when search was opened at phone width", async () => {
    const resizeTo = stubViewportMatchMedia();
    const user = userEvent.setup();
    render(
      <ChatShell>
        <div />
      </ChatShell>,
    );
    await user.click(screen.getByRole("button", { name: "Collapse sidebar" }));
    await resizeTo(390);
    fireEvent.keyDown(document, { key: "k", code: "KeyK", ctrlKey: true });
    expect(await screen.findByRole("dialog", { name: "Search conversations" })).toBeInTheDocument();
    await resizeTo(1280);
    expect(await screen.findByRole("button", { name: "Collapse sidebar", hidden: true })).toHaveAttribute(
      "aria-expanded",
      "true",
    );
  });

  it("should show the full sidebar in the phone drawer after the desktop rail was collapsed", async () => {
    const resizeTo = stubViewportMatchMedia();
    const user = userEvent.setup();
    render(
      <ChatShell>
        <div />
      </ChatShell>,
    );
    await user.click(screen.getByRole("button", { name: "Collapse sidebar" }));
    await resizeTo(390);
    await user.click(await screen.findByRole("button", { name: "Toggle Sidebar" }));
    const drawer = await screen.findByRole("dialog", { name: "Sidebar" });
    expect(within(drawer).getByRole("button", { name: "Collapse sidebar" })).toHaveAttribute("aria-expanded", "true");
    expect(within(drawer).getByRole("button", { name: /^Account menu/ })).toHaveTextContent("developer@example.com");
  });

  it("should open only conversation search at phone width and focus it", async () => {
    vi.stubGlobal("innerWidth", 390);
    const user = userEvent.setup();
    render(
      <ChatShell>
        <div />
      </ChatShell>,
    );
    fireEvent.keyDown(document, { key: "k", code: "KeyK", ctrlKey: true });
    const search = await screen.findByRole("textbox", { name: "Search conversations" });
    await waitFor(() => expect(search).toHaveFocus());
    expect(screen.queryByRole("dialog", { name: "Sidebar" })).not.toBeInTheDocument();
    await user.type(search, "release notes");
    expect(search).toHaveValue("release notes");
  });

  it("should preserve the Chat settings route and sign-out action in the account menu", async () => {
    const user = userEvent.setup();
    render(
      <ChatShell>
        <div />
      </ChatShell>,
    );
    await user.click(screen.getByRole("button", { name: /Account menu/ }));
    await user.click(await screen.findByRole("menuitem", { name: "Settings" }));
    expect(mockPush).toHaveBeenCalledWith("/ui/chat/credentials");
    await user.click(screen.getByRole("button", { name: /Account menu/ }));
    await user.click(await screen.findByRole("menuitem", { name: "Sign out" }));
    expect(mockLogout).toHaveBeenCalledOnce();
  });

  it("should route New Chat and Chat home to persistent conversations when enable_new_chat_ui is enabled", async () => {
    uiSettings.enable_new_chat_ui = true;
    mockUsePathname.mockReturnValue("/ui/chat/integrations");
    const user = userEvent.setup();
    render(
      <ChatShell>
        <div />
      </ChatShell>,
    );
    expect(screen.getByRole("link", { name: "Chat home" })).toHaveAttribute("href", "/ui/conversations");
    await user.click(screen.getByRole("button", { name: "New Chat" }));
    expect(mockPush).toHaveBeenCalledWith("/ui/conversations");
  });
});
