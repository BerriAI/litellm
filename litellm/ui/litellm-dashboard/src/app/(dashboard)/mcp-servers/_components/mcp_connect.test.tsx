import React from "react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, it, expect, vi } from "vitest";
import type { OnUrlUpdateFunction } from "nuqs/adapters/testing";
import * as networking from "@/components/networking";
import MCPConnect from "./mcp_connect";
import { renderWithProviders, screen, testQueryClient, waitFor, within } from "@/../tests/test-utils";

vi.mock("@/components/networking", () => ({
  getProxyBaseUrl: vi.fn().mockReturnValue("https://backend.example.com"),
  getGatewayBaseUrl: vi.fn().mockReturnValue("https://gateway.example.com"),
  getProxyUISettings: vi.fn(),
}));

const activePanel = () => screen.getByRole("tabpanel");

describe("MCPConnect doc base URL", () => {
  beforeEach(() => {
    testQueryClient.clear();
    vi.mocked(networking.getProxyBaseUrl).mockReturnValue("https://backend.example.com");
    vi.mocked(networking.getGatewayBaseUrl).mockReturnValue("https://gateway.example.com");
  });

  it("prefers LITELLM_UI_API_DOC_BASE_URL over PROXY_BASE_URL for Server URL snippets", async () => {
    vi.mocked(networking.getProxyUISettings).mockResolvedValue({
      PROXY_BASE_URL: "https://proxy.example.com",
      PROXY_LOGOUT_URL: "",
      LITELLM_UI_API_DOC_BASE_URL: "https://docs.example.com",
    });

    renderWithProviders(<MCPConnect accessToken="test-token" />);

    await waitFor(() => {
      expect(screen.getAllByText("https://docs.example.com/mcp").length).toBeGreaterThan(0);
    });
    expect(screen.queryByText("https://proxy.example.com/mcp")).not.toBeInTheDocument();
    expect(screen.queryByText("https://backend.example.com/mcp")).not.toBeInTheDocument();
  });

  it("falls back to PROXY_BASE_URL when docs URL is unset", async () => {
    vi.mocked(networking.getProxyUISettings).mockResolvedValue({
      PROXY_BASE_URL: "https://proxy.example.com",
      PROXY_LOGOUT_URL: "",
      LITELLM_UI_API_DOC_BASE_URL: null,
    });

    renderWithProviders(<MCPConnect accessToken="test-token" />);

    await waitFor(() => {
      expect(screen.getAllByText("https://proxy.example.com/mcp").length).toBeGreaterThan(0);
    });
    expect(screen.queryByText("https://backend.example.com/mcp")).not.toBeInTheDocument();
  });
});

describe("MCPConnect routing", () => {
  it("uses the gateway for Responses and the backend for MCP server URLs", async () => {
    const user = userEvent.setup();
    renderWithProviders(<MCPConnect />);

    expect(within(activePanel()).getByText(/"server_url": "https:\/\/backend\.example\.com\/mcp"/)).toBeInTheDocument();

    await user.click(screen.getByRole("tab", { name: "LiteLLM Proxy" }));

    expect(within(activePanel()).getByText("https://backend.example.com/mcp")).toBeInTheDocument();
    expect(
      within(activePanel()).getByText(/curl --location 'https:\/\/gateway\.example\.com\/v1\/responses'/),
    ).toBeInTheDocument();
  });
});

describe("MCPConnect (tab mount contract)", () => {
  it("keeps the x-mcp-servers header toggle on after switching tabs away and back", async () => {
    renderWithProviders(<MCPConnect />);

    await userEvent.click(screen.getByRole("tab", { name: "LiteLLM Proxy" }));
    expect(within(activePanel()).queryByText(/"x-mcp-servers":/)).not.toBeInTheDocument();

    await userEvent.click(screen.getByRole("switch"));
    expect(within(activePanel()).getByText(/"x-mcp-servers": "Zapier_MCP,dev-group"/)).toBeInTheDocument();

    await userEvent.click(screen.getByRole("tab", { name: "Cursor" }));
    await userEvent.click(screen.getByRole("tab", { name: "LiteLLM Proxy" }));

    expect(screen.getByRole("switch")).toBeChecked();
    expect(within(activePanel()).getByText(/"x-mcp-servers": "Zapier_MCP,dev-group"/)).toBeInTheDocument();
  });
});

describe("MCPConnect client tab URL state", () => {
  it.each([
    ["litellm", "LiteLLM Proxy"],
    ["cursor", "Cursor"],
    ["http", "Streamable HTTP"],
  ])("opens the %s client tab named in the URL", (value, name) => {
    renderWithProviders(<MCPConnect />, { searchParams: `?connect_client=${value}` });

    expect(screen.getByRole("tab", { name })).toHaveAttribute("aria-selected", "true");
  });

  it("writes the client tab the user picks and drops the default", async () => {
    const onUrlUpdate = vi.fn<OnUrlUpdateFunction>();
    renderWithProviders(<MCPConnect />, { searchParams: "?tab=connect", onUrlUpdate });

    await userEvent.click(screen.getByRole("tab", { name: "LiteLLM Proxy" }));

    expect(onUrlUpdate.mock.calls.at(-1)?.[0].searchParams.get("connect_client")).toBe("litellm");
    expect(onUrlUpdate.mock.calls.at(-1)?.[0].searchParams.get("tab")).toBe("connect");
    expect(screen.getByRole("tab", { name: "LiteLLM Proxy" })).toHaveAttribute("aria-selected", "true");

    await userEvent.click(screen.getByRole("tab", { name: "OpenAI API" }));

    expect(onUrlUpdate.mock.calls.at(-1)?.[0].searchParams.has("connect_client")).toBe(false);
  });

  it("falls back to the first client and drops an unknown one from the URL", async () => {
    const onUrlUpdate = vi.fn<OnUrlUpdateFunction>();
    renderWithProviders(<MCPConnect />, {
      searchParams: "?connect_client=vim",
      onUrlUpdate,
      resetUrlUpdateQueueOnMount: false,
    });

    expect(screen.getByRole("tab", { name: "OpenAI API" })).toHaveAttribute("aria-selected", "true");
    await waitFor(() => expect(onUrlUpdate).toHaveBeenCalled());
    expect(onUrlUpdate.mock.calls.at(-1)?.[0].searchParams.has("connect_client")).toBe(false);
  });
});
