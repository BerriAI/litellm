import React from "react";
import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, it, expect, vi, afterEach } from "vitest";
import MCPServerCard from "./MCPServerCard";
import type { MCPServer } from "@/components/mcp_tools/types";
import { setServerRootPath } from "@/lib/serverRootPath";

const baseServer: MCPServer = {
  server_id: "srv-1",
  server_name: "demo_server",
  alias: "demo_server",
  transport: "http",
  url: "https://example.com/mcp",
  auth_type: "oauth2",
} as MCPServer;

function renderCard(overrides: Partial<MCPServer>) {
  render(<MCPServerCard server={{ ...baseServer, ...overrides } as MCPServer} onClick={vi.fn()} />);
}

describe("MCPServerCard health", () => {
  it("explains that reachable does not verify authentication or tools", async () => {
    const user = userEvent.setup();
    renderCard({ status: "reachable", oauth2_flow: "authorization_code" });

    await user.hover(screen.getByText("Reachable"));

    expect(await screen.findByText("Server responded. Authentication and tools were not checked")).toBeInTheDocument();
    expect(screen.queryByText("No health data")).not.toBeInTheDocument();
    expect(screen.queryByText("Healthy")).not.toBeInTheDocument();
  });
});

describe("MCPServerCard OAuth flow indicator", () => {
  it("shows the 'OAuth flow not set' badge for an oauth2 server with no oauth2_flow", () => {
    renderCard({ auth_type: "oauth2", oauth2_flow: null });
    expect(screen.getByText("OAuth flow not set")).toBeInTheDocument();
  });

  it("does not show the badge once oauth2_flow is set (client_credentials)", () => {
    renderCard({ auth_type: "oauth2", oauth2_flow: "client_credentials" });
    expect(screen.queryByText("OAuth flow not set")).not.toBeInTheDocument();
  });

  it("does not show the badge once oauth2_flow is set (authorization_code)", () => {
    renderCard({ auth_type: "oauth2", oauth2_flow: "authorization_code" });
    expect(screen.queryByText("OAuth flow not set")).not.toBeInTheDocument();
  });

  it("does not show the badge for a non-oauth2 server", () => {
    renderCard({ auth_type: "api_key", oauth2_flow: null });
    expect(screen.queryByText("OAuth flow not set")).not.toBeInTheDocument();
  });

  it("does not show the badge for a delegate (PKCE passthrough) server", () => {
    renderCard({ auth_type: "oauth2", oauth2_flow: null, delegate_auth_to_upstream: true });
    expect(screen.queryByText("OAuth flow not set")).not.toBeInTheDocument();
  });
});

describe("MCPServerCard logo", () => {
  afterEach(() => {
    setServerRootPath("/");
  });

  it("passes an external logo_url through untouched", () => {
    renderCard({ mcp_info: { server_name: "demo_server", logo_url: "https://cdn.example.com/logo.png" } });
    expect(screen.getByAltText("demo_server logo")).toHaveAttribute("src", "https://cdn.example.com/logo.png");
  });

  it("prefixes a stored asset path with the server root path under a non-root mount", () => {
    setServerRootPath("/litellm");
    renderCard({ mcp_info: { server_name: "demo_server", logo_url: "/ui/assets/logos/github.svg" } });
    expect(screen.getByAltText("demo_server logo")).toHaveAttribute("src", "/litellm/ui/assets/logos/github.svg");
  });

  it("renders a letter avatar when no logo_url is set", () => {
    renderCard({ mcp_info: { server_name: "demo_server" } });
    expect(screen.queryByAltText("demo_server logo")).not.toBeInTheDocument();
    expect(screen.getByText("d")).toBeInTheDocument();
  });
});

describe("MCPServerCard per-user credentials", () => {
  const renderUserFields = (props: { missingUserFields?: string[]; hasUserFields?: boolean }) => {
    const onOpenFillFields = vi.fn();
    const onClick = vi.fn();
    render(<MCPServerCard server={baseServer} onClick={onClick} onOpenFillFields={onOpenFillFields} {...props} />);
    return { onOpenFillFields, onClick };
  };

  it("offers Set while a field is missing", () => {
    const { onOpenFillFields, onClick } = renderUserFields({ missingUserFields: ["USER_TOKEN"], hasUserFields: true });
    expect(screen.getByText("1 user field missing")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Update" })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Set" }));
    expect(onOpenFillFields).toHaveBeenCalledTimes(1);
    expect(onClick).not.toHaveBeenCalled();
  });

  it("keeps an Update entry point once every field is set", () => {
    const { onOpenFillFields, onClick } = renderUserFields({ missingUserFields: [], hasUserFields: true });
    expect(screen.getByText("Per-user credentials")).toBeInTheDocument();
    expect(screen.getByText("Set")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Set" })).not.toBeInTheDocument();
    expect(screen.queryByText(/user field/)).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Update" }));
    expect(onOpenFillFields).toHaveBeenCalledTimes(1);
    expect(onClick).not.toHaveBeenCalled();
  });

  it("keeps Enter on the Update button away from the card's open handler", async () => {
    const { onClick } = renderUserFields({ missingUserFields: [], hasUserFields: true });
    const update = screen.getByRole("button", { name: "Update" });
    expect(fireEvent.keyDown(update, { key: "Enter" }), "default activation must survive").toBe(true);
    expect(onClick).not.toHaveBeenCalled();
    screen.getByRole("button", { name: "demo_server" }).focus();
    await userEvent.keyboard("{Enter}");
    expect(onClick).toHaveBeenCalledTimes(1);
  });

  it("renders no credential row for a server without per-user fields", () => {
    renderUserFields({ missingUserFields: [], hasUserFields: false });
    expect(screen.queryByText("Per-user credentials")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Update" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Set" })).not.toBeInTheDocument();
  });
});

describe("MCPServerCard network access", () => {
  it("shows effective network access without a hub listing badge", () => {
    renderCard({
      available_on_public_internet: false,
      mcp_info: { server_name: "demo_server", is_public: true, is_public_explicit: true },
    });

    expect(screen.getByText("All Networks")).toBeInTheDocument();
    expect(screen.queryByText(/^Hub:/)).not.toBeInTheDocument();
  });
});

describe("MCPServerCard stdio availability", () => {
  const stdioServer = { transport: "stdio", url: undefined, command: "python", args: ["server.py"], auth_type: "none" };

  it("flags a stdio server with how to enable stdio when the proxy has it off", async () => {
    const user = userEvent.setup();
    render(
      <MCPServerCard server={{ ...baseServer, ...stdioServer } as MCPServer} onClick={vi.fn()} stdioEnabled={false} />,
    );

    await user.hover(screen.getByText("stdio disabled"));

    expect(
      await screen.findByText(
        "stdio MCP servers are disabled on this proxy. Set LITELLM_ENABLE_MCP_STDIO=true on the proxy and restart to enable them",
      ),
    ).toBeInTheDocument();
  });

  it("does not flag a stdio server when the proxy has stdio on", () => {
    render(<MCPServerCard server={{ ...baseServer, ...stdioServer } as MCPServer} onClick={vi.fn()} stdioEnabled />);

    expect(screen.getByText("STDIO")).toBeInTheDocument();
    expect(screen.queryByText("stdio disabled")).not.toBeInTheDocument();
  });

  it("does not flag a non-stdio server when the proxy has stdio off", () => {
    render(<MCPServerCard server={baseServer} onClick={vi.fn()} stdioEnabled={false} />);

    expect(screen.getByText("HTTP")).toBeInTheDocument();
    expect(screen.queryByText("stdio disabled")).not.toBeInTheDocument();
  });
});

describe("MCPServerCard missing vendor client", () => {
  const renderNeeding = (overrides: Partial<MCPServer>, onAddOAuthClient?: (vendor: string) => void) => {
    const onClick = vi.fn();
    const server = { ...baseServer, ...overrides } as MCPServer;
    render(<MCPServerCard server={server} onClick={onClick} onAddOAuthClient={onAddOAuthClient} />);
    return onClick;
  };

  it("opens the vendor's setup without opening the server", async () => {
    const onAdd = vi.fn();
    const onClick = renderNeeding({ needs_oauth_client: "github" }, onAdd);
    await userEvent.click(screen.getByRole("button", { name: "Add client ID" }));
    expect(onAdd).toHaveBeenCalledExactlyOnceWith("github");
    expect(onClick).not.toHaveBeenCalled();
  });

  it("points to config.yaml for a server the dashboard cannot edit", () => {
    renderNeeding({ needs_oauth_client: "github", is_config: true }, vi.fn());
    expect(screen.getByText("Set client_id for this server in config.yaml")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Add client ID" })).not.toBeInTheDocument();
  });

  it("offers no button where this admin cannot save one", () => {
    renderNeeding({ needs_oauth_client: "github" });
    expect(screen.queryByRole("button", { name: "Add client ID" })).not.toBeInTheDocument();
  });

  it("says nothing when the server can sign users in", () => {
    renderNeeding({ needs_oauth_client: null }, vi.fn());
    expect(screen.queryByText("Client ID needed")).not.toBeInTheDocument();
  });
});
