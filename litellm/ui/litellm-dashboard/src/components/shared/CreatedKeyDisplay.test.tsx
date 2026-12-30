import { cloneElement, type MouseEventHandler, type ReactElement, type ReactNode } from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, act } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { TerminologyProvider, useTerminology } from "@/contexts/TerminologyContext";
import CreatedKeyDisplay, { buildAgentInstructions } from "./CreatedKeyDisplay";

import { toast } from "@/lib/toast";

const mockCopy = vi.hoisted(() => vi.fn<(text: string) => void>());

const getUiSettings = vi.hoisted(() => vi.fn<() => Promise<unknown>>());

const gateway = vi.hoisted(() => ({
  pinned: false,
  isLoading: false,
  loadsOverNetwork: false,
  uiSettings: {} as Record<string, unknown>,
}));

vi.mock("@/components/networking", () => ({
  getProxyBaseUrl: () => "http://admin.test:4000/",
  getGatewayBaseUrl: () => "http://gw.test:4000/",
  isGatewayPinnedByControlPlane: () => gateway.pinned,
  getUiSettings,
}));

vi.mock("@/app/(dashboard)/hooks/uiSettings/useUISettings", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/app/(dashboard)/hooks/uiSettings/useUISettings")>();
  return {
    useUISettings: () =>
      gateway.loadsOverNetwork
        ? actual.useUISettings()
        : {
            data: gateway.isLoading ? undefined : { values: gateway.uiSettings },
            isLoading: gateway.isLoading,
            failureCount: 0,
          },
  };
});

vi.mock("@/app/(dashboard)/hooks/uiConfig/useUIConfig", () => ({
  useUIConfig: () => ({ data: { use_si_terminology: true } }),
}));

vi.mock("react-copy-to-clipboard", () => ({
  CopyToClipboard: ({
    text,
    onCopy,
    children,
  }: {
    text: string;
    onCopy?: (text: string, result: boolean) => void;
    children: ReactNode;
  }) => {
    const child = children as ReactElement<{ onClick?: MouseEventHandler<HTMLButtonElement> }>;
    return cloneElement(child, {
      onClick: (event) => {
        child.props.onClick?.(event);
        mockCopy(text);
        onCopy?.(text, true);
      },
    });
  },
}));

describe("CreatedKeyDisplay", () => {
  beforeEach(() => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    mockCopy.mockReset();
    gateway.pinned = false;
    gateway.isLoading = false;
    gateway.loadsOverNetwork = false;
    gateway.uiSettings = {};
    getUiSettings.mockReset();
    vi.mocked(toast.success).mockClear();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("should render", () => {
    render(<CreatedKeyDisplay apiKey="sk-test-123" />);
    expect(screen.getByText("sk-test-123")).toBeInTheDocument();
  });

  it("should theme the key box with tokens instead of a hardcoded light background", () => {
    render(<CreatedKeyDisplay apiKey="sk-test-123" />);

    const keyBox = screen.getByText("sk-test-123").parentElement as HTMLElement;

    expect(keyBox).not.toHaveAttribute("style");
    expect(keyBox).toHaveClass("bg-muted");
  });

  it("should display the security warning", () => {
    render(<CreatedKeyDisplay apiKey="sk-test-123" />);
    expect(screen.getByText(/you will not be able to view it again/i)).toBeInTheDocument();
  });

  it("should show the copy button with initial label", () => {
    render(<CreatedKeyDisplay apiKey="sk-test-123" />);
    expect(screen.getByRole("button", { name: /copy virtual key/i })).toBeInTheDocument();
  });

  it("should change button text to Copied after clicking copy", async () => {
    const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime });
    render(<CreatedKeyDisplay apiKey="sk-test-123" />);

    await user.click(screen.getByRole("button", { name: /copy virtual key/i }));

    expect(screen.getByRole("button", { name: /copied/i })).toBeInTheDocument();
  });

  it("should show a success message when the key is copied", async () => {
    const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime });
    render(<CreatedKeyDisplay apiKey="sk-test-123" />);

    await user.click(screen.getByRole("button", { name: /copy virtual key/i }));

    expect(toast.success).toHaveBeenCalledWith("Key copied to clipboard");
  });

  it("should revert button text back after 2 seconds", async () => {
    const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime });
    render(<CreatedKeyDisplay apiKey="sk-test-123" />);

    await user.click(screen.getByRole("button", { name: /copy virtual key/i }));
    expect(screen.getByRole("button", { name: /copied/i })).toBeInTheDocument();

    act(() => {
      vi.advanceTimersByTime(2000);
    });

    expect(screen.getByRole("button", { name: /copy virtual key/i })).toBeInTheDocument();
  });

  it("shows the gateway URL without its trailing slash and copies it", async () => {
    const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime });
    render(<CreatedKeyDisplay apiKey="sk-test-123" />);

    expect(screen.getByText("http://gw.test:4000")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Copy URL" }));

    expect(mockCopy).toHaveBeenCalledWith("http://gw.test:4000");
    expect(toast.success).toHaveBeenCalledWith("Gateway URL copied to clipboard");
  });

  describe("with regional gateway URLs", () => {
    const us = { name: "US", url: "https://us.example.com" };
    const eu = { name: "EU", url: "https://eu.example.com" };
    const regionSelect = () => screen.getByRole("combobox", { name: "Region:" });

    it("offers no region when the list is empty", () => {
      gateway.uiSettings = { gateway_urls: [] };
      render(<CreatedKeyDisplay apiKey="<API_KEY>" />);

      expect(screen.queryByRole("combobox")).not.toBeInTheDocument();
      expect(screen.getByText("http://gw.test:4000")).toBeInTheDocument();
    });

    it("starts on the first region when none matches the current gateway URL", () => {
      gateway.uiSettings = { gateway_urls: [us, eu] };
      render(<CreatedKeyDisplay apiKey="<API_KEY>" />);

      expect(regionSelect()).toHaveTextContent("US");
      expect(screen.getByText("https://us.example.com")).toBeInTheDocument();
      expect(screen.queryByText("http://gw.test:4000")).not.toBeInTheDocument();
    });

    it("starts on the region whose URL is the current gateway URL", () => {
      gateway.uiSettings = { gateway_urls: [us, { name: "AP", url: "http://gw.test:4000" }] };
      render(<CreatedKeyDisplay apiKey="<API_KEY>" />);

      expect(regionSelect()).toHaveTextContent("AP");
      expect(screen.getByText("http://gw.test:4000")).toBeInTheDocument();
    });

    it("uses the picked region for the URL, both copy buttons, and the agent instructions", async () => {
      const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime });
      gateway.uiSettings = { gateway_urls: [us, eu] };
      render(<CreatedKeyDisplay apiKey="<API_KEY>" />);

      await user.click(regionSelect());
      await user.click(await screen.findByRole("option", { name: "EU" }));

      expect(regionSelect()).toHaveTextContent("EU");
      expect(screen.getByText("https://eu.example.com")).toBeInTheDocument();
      await user.click(screen.getByRole("button", { name: "Copy URL" }));
      expect(mockCopy).toHaveBeenLastCalledWith("https://eu.example.com");
      await user.click(screen.getByRole("button", { name: "Copy instructions" }));
      expect(mockCopy).toHaveBeenLastCalledWith(buildAgentInstructions("https://eu.example.com", "<API_KEY>"));
      await user.click(screen.getByRole("button", { name: "Show" }));
      expect(screen.getByText(/ANTHROPIC_BASE_URL=https:\/\/eu\.example\.com and/)).toBeInTheDocument();
      expect(screen.queryByText(/us\.example\.com/)).not.toBeInTheDocument();
    });

    it("offers only the key until the list has loaded", () => {
      gateway.isLoading = true;
      render(<CreatedKeyDisplay apiKey="<API_KEY>" />);

      expect(screen.getByRole("button", { name: "Copy Virtual Key" })).toBeEnabled();
      expect(screen.queryByText("http://gw.test:4000")).not.toBeInTheDocument();
      expect(screen.getByRole("button", { name: "Copy URL" })).toBeDisabled();
      expect(screen.getByRole("button", { name: "Copy instructions" })).toBeDisabled();
      expect(screen.getByRole("button", { name: "Show" })).toBeDisabled();
    });

    it("falls back to the default URL when the first load fails and offers the regions once a retry succeeds", async () => {
      gateway.loadsOverNetwork = true;
      getUiSettings
        .mockRejectedValueOnce(new Error("settings unavailable"))
        .mockResolvedValue({ values: { gateway_urls: [us, eu] } });
      const retryDelay = 60_000;
      const queryClient = new QueryClient({ defaultOptions: { queries: { retry: 3, retryDelay } } });
      render(
        <QueryClientProvider client={queryClient}>
          <CreatedKeyDisplay apiKey="<API_KEY>" />
        </QueryClientProvider>,
      );
      expect(screen.getByRole("button", { name: "Copy URL" })).toBeDisabled();

      expect(await screen.findByText("http://gw.test:4000")).toBeInTheDocument();
      expect(screen.getByRole("button", { name: "Copy URL" })).toBeEnabled();
      expect(screen.getByRole("button", { name: "Copy instructions" })).toBeEnabled();
      expect(screen.getByRole("button", { name: "Show" })).toBeEnabled();
      expect(getUiSettings).toHaveBeenCalledTimes(1);

      await act(() => vi.advanceTimersByTimeAsync(retryDelay));

      expect(regionSelect()).toHaveTextContent("US");
      expect(screen.getByText("https://us.example.com")).toBeInTheDocument();
    });

    it("does not wait for the list when a control plane picks the gateway", () => {
      gateway.pinned = true;
      gateway.isLoading = true;
      render(<CreatedKeyDisplay apiKey="<API_KEY>" />);

      expect(screen.getByText("http://gw.test:4000")).toBeInTheDocument();
      expect(screen.getByRole("button", { name: "Copy URL" })).toBeEnabled();
    });

    it("keeps the worker URL and ignores the list when a control plane picks the gateway", () => {
      gateway.pinned = true;
      gateway.uiSettings = { gateway_urls: [us, eu] };
      render(<CreatedKeyDisplay apiKey="<API_KEY>" />);

      expect(screen.queryByRole("combobox")).not.toBeInTheDocument();
      expect(screen.getByText("http://gw.test:4000")).toBeInTheDocument();
    });
  });

  it("shows one shared instruction card with both agent logos and expands on demand", async () => {
    const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime });
    render(<CreatedKeyDisplay apiKey="sk-test-123" />);

    expect(screen.getByRole("img", { name: "Claude Code" })).toBeInTheDocument();
    expect(screen.getByRole("img", { name: "Codex" })).toBeInTheDocument();
    expect(screen.getByText("Agent instructions")).toBeInTheDocument();
    expect(screen.queryByText("Set up your agent")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Claude Code" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Codex" })).not.toBeInTheDocument();

    const showButton = screen.getByRole("button", { name: "Show" });
    expect(showButton).toHaveAttribute("aria-expanded", "false");
    expect(screen.queryByText(/POST http:\/\/gw\.test:4000\/v1\/responses/)).not.toBeInTheDocument();

    await user.click(showButton);

    expect(screen.getByRole("button", { name: "Hide" })).toHaveAttribute("aria-expanded", "true");
    expect(screen.getByText(/POST http:\/\/gw\.test:4000\/v1\/responses/)).toBeInTheDocument();
    expect(screen.getByText(/ANTHROPIC_BASE_URL=http:\/\/gw\.test:4000/)).toBeInTheDocument();
    expect(screen.getByText(/OPENAI_BASE_URL=http:\/\/gw\.test:4000\/v1/)).toBeInTheDocument();
  });

  it("copies complete shared instructions while the card is collapsed", async () => {
    const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime });
    render(<CreatedKeyDisplay apiKey="sk-test-123" />);

    expect(screen.getByRole("button", { name: "Show" })).toHaveAttribute("aria-expanded", "false");
    expect(screen.queryByText(/POST http:\/\/gw\.test:4000\/v1\/responses/)).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Copy instructions" }));

    const copiedInstructions = mockCopy.mock.calls.at(-1)?.[0] ?? "";
    expect(copiedInstructions).toContain("Gateway URL: http://gw.test:4000");
    expect(copiedInstructions).toContain("Virtual Key: sk-test-123");
    expect(copiedInstructions).toContain("POST http://gw.test:4000/v1/chat/completions");
    expect(copiedInstructions).toContain("POST http://gw.test:4000/v1/responses");
    expect(copiedInstructions).toContain("POST http://gw.test:4000/v1/messages");
    expect(copiedInstructions).toContain("GET http://gw.test:4000/v1/models");
    expect(copiedInstructions).toContain(
      "To run Claude Code through this gateway, set ANTHROPIC_BASE_URL=http://gw.test:4000 and ANTHROPIC_AUTH_TOKEN=sk-test-123.",
    );
    expect(copiedInstructions).toContain(
      "To run Codex through this gateway, set OPENAI_BASE_URL=http://gw.test:4000/v1 and OPENAI_API_KEY=sk-test-123.",
    );
    expect(screen.getByRole("button", { name: "Copied!" })).toBeInTheDocument();
    expect(toast.success).toHaveBeenCalledWith("Instructions copied");
  });

  it("copies agent instructions in AI wording even when the UI uses SI terminology", async () => {
    const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime });
    const GatewayLabel = () => <span>{useTerminology()("AI Gateway")}</span>;
    render(
      <TerminologyProvider>
        <GatewayLabel />
        <CreatedKeyDisplay apiKey="sk-test-123" />
      </TerminologyProvider>,
    );

    expect(screen.getByText("SI Gateway")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Copy instructions" }));

    expect(mockCopy).toHaveBeenLastCalledWith(buildAgentInstructions("http://gw.test:4000", "sk-test-123"));
    expect(mockCopy.mock.calls.at(-1)?.[0]).toContain("Use this LiteLLM AI gateway for model inference.");
  });
});

describe("buildAgentInstructions", () => {
  it("builds shared instructions with both agent settings and a normalized URL", () => {
    expect(buildAgentInstructions("http://gw.test:4000/", "sk-test-123")).toBe(
      [
        "Use this LiteLLM AI gateway for model inference.",
        "",
        "Gateway URL: http://gw.test:4000",
        "Virtual Key: sk-test-123",
        "",
        "LiteLLM is a gateway that exposes OpenAI and Anthropic compatible APIs. Send the Virtual Key as a Bearer token (Authorization: Bearer sk-test-123) to:",
        "- POST http://gw.test:4000/v1/chat/completions (OpenAI Chat Completions)",
        "- POST http://gw.test:4000/v1/responses (OpenAI Responses)",
        "- POST http://gw.test:4000/v1/messages (Anthropic Messages)",
        "- GET http://gw.test:4000/v1/models (models this key can use)",
        "",
        "To run Claude Code through this gateway, set ANTHROPIC_BASE_URL=http://gw.test:4000 and ANTHROPIC_AUTH_TOKEN=sk-test-123.",
        "To run Codex through this gateway, set OPENAI_BASE_URL=http://gw.test:4000/v1 and OPENAI_API_KEY=sk-test-123.",
        "",
        "Docs for everything else LiteLLM supports: https://docs.litellm.ai/docs/",
      ].join("\n"),
    );
  });
});
