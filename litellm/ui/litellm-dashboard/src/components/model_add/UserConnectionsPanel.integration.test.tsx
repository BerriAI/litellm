import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import { claudeCodeConnectCall, userConnectionDeleteCall, userConnectionsListCall } from "@/components/networking";

import { toast } from "@/lib/toast";

import UserConnectionsPanel from "./UserConnectionsPanel";

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: () => ({ accessToken: "token", userId: "u", userRole: "internal_user" }),
}));

vi.mock("@/components/networking", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/components/networking")>();
  return {
    ...actual,
    claudeCodeConnectCall: vi.fn(),
    userConnectionsListCall: vi.fn(),
    userConnectionDeleteCall: vi.fn(),
  };
});

function renderPanel() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <UserConnectionsPanel />
    </QueryClientProvider>,
  );
}

describe("UserConnectionsPanel", () => {
  it("shows the local connection command without offering GitHub sign-in for Claude", async () => {
    vi.mocked(userConnectionsListCall).mockResolvedValue({
      connections: [
        {
          credential_name: "personal",
          provider: "anthropic",
          connected: false,
          github_login: null,
          connected_at: null,
        },
        { credential_name: "linked", provider: "anthropic", connected: true, github_login: null, connected_at: null },
      ],
    });
    renderPanel();
    expect(await screen.findByText(/lite credentials connect --claude-code/)).toBeInTheDocument();
    expect(screen.getByText("Linked to Claude Code")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Disconnect" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Connect" })).not.toBeInTheDocument();
  });

  it("shows an error state with retry instead of an empty list when the query fails", async () => {
    vi.mocked(userConnectionsListCall).mockRejectedValue(new Error("boom"));
    renderPanel();
    expect(await screen.findByText("Could not load your connections.")).toBeInTheDocument();
    expect(screen.queryByText("No credentials need a personal connection.")).not.toBeInTheDocument();
  });

  it("refetches when retry is clicked", async () => {
    const user = userEvent.setup();
    vi.mocked(userConnectionsListCall)
      .mockRejectedValueOnce(new Error("boom"))
      .mockResolvedValueOnce({ connections: [] });
    renderPanel();
    await user.click(await screen.findByRole("button", { name: "Retry" }));
    expect(await screen.findByText("No credentials need a personal connection.")).toBeInTheDocument();
    expect(vi.mocked(userConnectionsListCall).mock.calls.length).toBeGreaterThanOrEqual(2);
  });
});

it("turns gateway access on without a token to copy and keeps Claude sign-in in the client", async () => {
  const user = userEvent.setup();
  const route = {
    credential_name: "personal",
    provider: "anthropic",
    auth_type: "claude_subscription_per_user",
    connected: false,
    github_login: null,
    connected_at: null,
  };
  vi.mocked(userConnectionsListCall)
    .mockResolvedValueOnce({ connections: [route] })
    .mockResolvedValue({ connections: [{ ...route, connected: true }] });
  vi.mocked(claudeCodeConnectCall).mockResolvedValue({ base_path: "/anthropic/claude-code/personal" });
  renderPanel();
  await user.click(await screen.findByRole("button", { name: "Connect" }));
  expect(await screen.findByText("Gateway access enabled")).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "Disconnect" })).toBeInTheDocument();
  expect(screen.getByText(/claude auth login/)).toBeInTheDocument();
  expect(screen.getByText(/\/anthropic\/claude-code\/personal/)).toBeInTheDocument();
  expect(screen.queryByText(/token/)).toHaveTextContent("Remove API keys, auth tokens, and apiKeyHelper overrides.");
  expect(screen.queryByRole("textbox")).not.toBeInTheDocument();
  await user.click(screen.getByRole("button", { name: "Done" }));
  expect(screen.queryByText(/claude auth login/)).not.toBeInTheDocument();
});

it("keeps the setup steps on screen until their own connection is disconnected", async () => {
  const user = userEvent.setup();
  const copilot = {
    credential_name: "copilot",
    provider: "github_copilot",
    auth_type: null,
    connected: true,
    github_login: "octocat",
    connected_at: null,
  };
  const personal = {
    credential_name: "personal",
    provider: "anthropic",
    auth_type: "claude_subscription_per_user",
    connected: false,
    github_login: null,
    connected_at: null,
  };
  vi.mocked(userConnectionsListCall)
    .mockReset()
    .mockResolvedValueOnce({ connections: [copilot, personal] })
    .mockResolvedValue({ connections: [copilot, { ...personal, connected: true }] });
  vi.mocked(claudeCodeConnectCall).mockResolvedValue({ base_path: "/anthropic/claude-code/personal" });
  vi.mocked(userConnectionDeleteCall).mockResolvedValue(undefined as never);
  renderPanel();
  await user.click(await screen.findByRole("button", { name: "Connect" }));
  expect(await screen.findByText(/claude auth login/)).toBeInTheDocument();
  await user.click(screen.getAllByRole("button", { name: "Disconnect" })[0]);
  await vi.waitFor(() => expect(userConnectionDeleteCall).toHaveBeenCalledWith("token", "copilot"));
  expect(screen.getByText(/claude auth login/)).toBeInTheDocument();
  await user.click(screen.getAllByRole("button", { name: "Disconnect" })[1]);
  await vi.waitFor(() => expect(userConnectionDeleteCall).toHaveBeenCalledWith("token", "personal"));
  await vi.waitFor(() => expect(screen.queryByText(/claude auth login/)).not.toBeInTheDocument());
});

it("shows the gateway's reason when Connect is refused", async () => {
  const user = userEvent.setup();
  const reason = "Sign in with your own LiteLLM user account.";
  vi.mocked(userConnectionsListCall)
    .mockReset()
    .mockResolvedValue({
      connections: [
        {
          credential_name: "personal",
          provider: "anthropic",
          auth_type: "claude_subscription_per_user",
          connected: false,
          github_login: null,
          connected_at: null,
        },
      ],
    });
  vi.mocked(claudeCodeConnectCall).mockReset().mockRejectedValue(new Error(reason));
  const error = vi.spyOn(toast, "error");
  renderPanel();
  await user.click(await screen.findByRole("button", { name: "Connect" }));
  await vi.waitFor(() => expect(error).toHaveBeenCalledWith(`Could not enable Claude Code access. ${reason}`));
});
