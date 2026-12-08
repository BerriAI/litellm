import React from "react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, it, expect, vi } from "vitest";
import type { OnUrlUpdateFunction } from "nuqs/adapters/testing";
import { getGatewayBaseUrl, getProxyBaseUrl, getProxyUISettings } from "@/components/networking";
import MCPConnect from "./mcp_connect";
import { act, renderWithProviders, screen, waitFor, within } from "@/../tests/test-utils";

vi.mock("@/components/networking", () => ({
  getProxyBaseUrl: vi.fn().mockReturnValue("https://backend.example.com"),
  getGatewayBaseUrl: vi.fn().mockReturnValue("https://gateway.example.com"),
  getProxyUISettings: vi.fn(),
}));

const uiSettings = (docBaseUrl: string | null) => ({
  PROXY_BASE_URL: "https://backend.example.com",
  PROXY_LOGOUT_URL: "",
  LITELLM_UI_API_DOC_BASE_URL: docBaseUrl,
});

const activePanel = () => screen.getByRole("tabpanel");

const snippetLines = (pattern: RegExp) =>
  within(activePanel())
    .getByText(pattern)
    .textContent?.split("\n")
    .map((line) => line.trim());

beforeEach(() => {
  vi.mocked(getProxyBaseUrl).mockReturnValue("https://backend.example.com");
  vi.mocked(getGatewayBaseUrl).mockReturnValue("https://gateway.example.com");
  vi.mocked(getProxyUISettings).mockResolvedValue(uiSettings(null));
});

describe("MCPConnect with LITELLM_UI_API_DOC_BASE_URL", () => {
  it.each(["https://docs.example.com", " https://docs.example.com/ "])(
    "shows %j instead of the backend and gateway URLs on every tab",
    async (docBaseUrl) => {
      vi.mocked(getProxyUISettings).mockResolvedValue(uiSettings(docBaseUrl));
      const user = userEvent.setup();
      renderWithProviders(<MCPConnect accessToken={`token for ${docBaseUrl}`} />);

      await waitFor(() =>
        expect(snippetLines(/"server_url":/)).toContain('"server_url": "https://docs.example.com/mcp",'),
      );
      expect(within(activePanel()).getByText("https://docs.example.com/mcp")).toBeInTheDocument();

      await user.click(screen.getByRole("tab", { name: "LiteLLM Proxy" }));
      expect(within(activePanel()).getByText("https://docs.example.com/mcp")).toBeInTheDocument();
      expect(snippetLines(/curl --location/)).toContain("curl --location 'https://docs.example.com/v1/responses' \\");

      await user.click(screen.getByRole("tab", { name: "Cursor" }));
      expect(snippetLines(/"url":/)).toContain('"url": "https://docs.example.com/mcp",');

      await user.click(screen.getByRole("tab", { name: "Streamable HTTP" }));
      expect(within(activePanel()).getByText("https://docs.example.com/mcp")).toBeInTheDocument();

      expect(document.body).not.toHaveTextContent("backend.example.com");
      expect(document.body).not.toHaveTextContent("gateway.example.com");
    },
  );

  it("percent-encodes an apostrophe so it cannot close the quoted curl arguments", async () => {
    vi.mocked(getProxyUISettings).mockResolvedValue(uiSettings("https://docs.example.com/it's"));
    const user = userEvent.setup();
    renderWithProviders(<MCPConnect accessToken="token for apostrophe" />);

    await waitFor(() =>
      expect(snippetLines(/"server_url":/)).toContain('"server_url": "https://docs.example.com/it%27s/mcp",'),
    );
    await user.click(screen.getByRole("tab", { name: "LiteLLM Proxy" }));
    expect(snippetLines(/curl --location/)).toContain(
      "curl --location 'https://docs.example.com/it%27s/v1/responses' \\",
    );
    expect(document.body).not.toHaveTextContent("it's");
  });

  it.each(["http://docs.example.com", "ftp://docs.example.com", "docs.example.com"])(
    "keeps the HTTPS backend and gateway URLs when the setting is %j",
    async (docBaseUrl) => {
      vi.mocked(getProxyUISettings).mockResolvedValue(uiSettings(docBaseUrl));
      const user = userEvent.setup();
      renderWithProviders(<MCPConnect accessToken={`token for ${docBaseUrl}`} />);

      await waitFor(() => expect(getProxyUISettings).toHaveBeenCalledWith(`token for ${docBaseUrl}`));
      await act(async () => {});
      expect(snippetLines(/"server_url":/)).toContain('"server_url": "https://backend.example.com/mcp",');
      await user.click(screen.getByRole("tab", { name: "LiteLLM Proxy" }));
      expect(snippetLines(/curl --location/)).toContain(
        "curl --location 'https://gateway.example.com/v1/responses' \\",
      );
      expect(document.body).not.toHaveTextContent("docs.example.com");
    },
  );

  it("uses a plain HTTP setting when the dashboard itself is served over HTTP", async () => {
    vi.mocked(getProxyBaseUrl).mockReturnValue("http://localhost:4000");
    vi.mocked(getGatewayBaseUrl).mockReturnValue("http://localhost:4000");
    vi.mocked(getProxyUISettings).mockResolvedValue(uiSettings("http://internal.example.com"));
    const user = userEvent.setup();
    renderWithProviders(<MCPConnect accessToken="token for http" />);

    await waitFor(() =>
      expect(snippetLines(/"server_url":/)).toContain('"server_url": "http://internal.example.com/mcp",'),
    );
    await user.click(screen.getByRole("tab", { name: "LiteLLM Proxy" }));
    expect(snippetLines(/curl --location/)).toContain(
      "curl --location 'http://internal.example.com/v1/responses' \\",
    );
  });

  it("keeps the OpenAI snippet pointed at the OpenAI API", async () => {
    vi.mocked(getProxyUISettings).mockResolvedValue(uiSettings("https://docs.example.com"));
    renderWithProviders(<MCPConnect accessToken="token for openai" />);

    await waitFor(() =>
      expect(snippetLines(/"server_url":/)).toContain('"server_url": "https://docs.example.com/mcp",'),
    );
    expect(snippetLines(/"server_url":/)).toContain("curl --location 'https://api.openai.com/v1/responses' \\");
  });

  it.each([
    ["OpenAI API", '"server_url": "https://docs.example.com/mcp",'],
    ["LiteLLM Proxy", "curl --location 'https://docs.example.com/v1/responses' \\"],
    ["Cursor", '"url": "https://docs.example.com/mcp",'],
  ])("keeps the %s server filter on when settings arrive late", async (tab, urlLine) => {
    const settings = Promise.withResolvers<ReturnType<typeof uiSettings>>();
    vi.mocked(getProxyUISettings).mockReturnValue(settings.promise);
    const user = userEvent.setup();
    renderWithProviders(<MCPConnect accessToken={`late token for ${tab}`} />);

    await user.click(screen.getByRole("tab", { name: tab }));
    await user.click(within(activePanel()).getByRole("switch"));

    await act(async () => settings.resolve(uiSettings("https://docs.example.com")));
    await waitFor(() => expect(snippetLines(/"headers":/)).toContain(urlLine));
    expect(within(activePanel()).getByRole("switch")).toBeChecked();
    expect(within(activePanel()).getByText(/"x-mcp-servers":/)).toBeInTheDocument();
  });
});

describe("MCPConnect routing", () => {
  it("uses the gateway for Responses and the backend for MCP server URLs", async () => {
    const user = userEvent.setup();
    renderWithProviders(<MCPConnect accessToken={null} />);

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
    renderWithProviders(<MCPConnect accessToken={null} />);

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
    renderWithProviders(<MCPConnect accessToken={null} />, { searchParams: `?connect_client=${value}` });

    expect(screen.getByRole("tab", { name })).toHaveAttribute("aria-selected", "true");
  });

  it("writes the client tab the user picks and drops the default", async () => {
    const onUrlUpdate = vi.fn<OnUrlUpdateFunction>();
    renderWithProviders(<MCPConnect accessToken={null} />, { searchParams: "?tab=connect", onUrlUpdate });

    await userEvent.click(screen.getByRole("tab", { name: "LiteLLM Proxy" }));

    expect(onUrlUpdate.mock.calls.at(-1)?.[0].searchParams.get("connect_client")).toBe("litellm");
    expect(onUrlUpdate.mock.calls.at(-1)?.[0].searchParams.get("tab")).toBe("connect");
    expect(screen.getByRole("tab", { name: "LiteLLM Proxy" })).toHaveAttribute("aria-selected", "true");

    await userEvent.click(screen.getByRole("tab", { name: "OpenAI API" }));

    expect(onUrlUpdate.mock.calls.at(-1)?.[0].searchParams.has("connect_client")).toBe(false);
  });

  it("falls back to the first client and drops an unknown one from the URL", async () => {
    const onUrlUpdate = vi.fn<OnUrlUpdateFunction>();
    renderWithProviders(<MCPConnect accessToken={null} />, {
      searchParams: "?connect_client=vim",
      onUrlUpdate,
      resetUrlUpdateQueueOnMount: false,
    });

    expect(screen.getByRole("tab", { name: "OpenAI API" })).toHaveAttribute("aria-selected", "true");
    await waitFor(() => expect(onUrlUpdate).toHaveBeenCalled());
    expect(onUrlUpdate.mock.calls.at(-1)?.[0].searchParams.has("connect_client")).toBe(false);
  });
});
