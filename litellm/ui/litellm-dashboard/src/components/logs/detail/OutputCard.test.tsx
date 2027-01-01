import React from "react";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, it, expect, vi, beforeEach } from "vitest";
import { OutputCard } from "./OutputCard";
import { ParsedMessage } from "./prettyMessagesTypes";
import { copyToClipboard } from "@/utils/dataUtils";
import { toast } from "@/lib/toast";

vi.mock("@/utils/dataUtils", () => ({ copyToClipboard: vi.fn() }));

describe("OutputCard", () => {
  const mockMessage: ParsedMessage = {
    role: "assistant",
    content: "This is a test response",
  };

  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(copyToClipboard).mockResolvedValue(true);
  });

  it("should render the OutputCard component", () => {
    render(<OutputCard messages={[mockMessage]} />);
    expect(screen.getByText("Output")).toBeInTheDocument();
  });

  it("should display 'No response data available' when there are no messages", () => {
    render(<OutputCard messages={[]} />);
    expect(screen.getByText("No response data available")).toBeInTheDocument();
  });

  it("should display message content when message is present", () => {
    render(<OutputCard messages={[mockMessage]} />);
    expect(screen.getByText("This is a test response")).toBeInTheDocument();
  });

  it("should display ASSISTANT label when message is present", () => {
    render(<OutputCard messages={[mockMessage]} />);
    expect(screen.getByText("ASSISTANT")).toBeInTheDocument();
  });

  it("should display token count when provided", () => {
    render(<OutputCard messages={[mockMessage]} completionTokens={250} />);
    expect(screen.getByText(/Tokens: 250/)).toBeInTheDocument();
  });

  it("should display cost when provided", () => {
    render(<OutputCard messages={[mockMessage]} outputCost={0.0025} />);
    expect(screen.getByText(/Cost: \$0\.002500/)).toBeInTheDocument();
  });

  it.each([true, false])("delegates copying and feedback to the helper (%s)", async (success) => {
    const user = userEvent.setup();
    Object.defineProperty(navigator, "clipboard", { value: undefined, configurable: true });
    vi.mocked(copyToClipboard).mockResolvedValue(success);
    render(<OutputCard messages={[mockMessage]} />);

    await user.click(screen.getByRole("button", { name: /copy/i }));

    expect(copyToClipboard).toHaveBeenCalledWith("This is a test response", "Output copied");
    expect(toast.success).not.toHaveBeenCalled();
  });

  it("copies multiple WebSocket turns in order with a blank line between replies", async () => {
    const user = userEvent.setup();
    render(<OutputCard messages={[mockMessage, { role: "assistant", content: "Second" }]} />);

    await user.click(screen.getByRole("button", { name: /copy/i }));

    expect(copyToClipboard).toHaveBeenCalledWith("This is a test response\n\nSecond", "Output copied");
  });

  it("should not copy when there are no messages and copy button is clicked", async () => {
    const user = userEvent.setup();

    render(<OutputCard messages={[]} />);

    const copyButton = screen.getByRole("button", { name: /copy/i });

    expect(copyButton).toBeInTheDocument();
    await user.click(copyButton);

    await waitFor(() => {
      expect(copyToClipboard).not.toHaveBeenCalled();
    });
  });

  it("should toggle collapse state when header is clicked", async () => {
    const user = userEvent.setup();
    render(<OutputCard messages={[mockMessage]} />);

    const header = screen.getByText("Output").closest("div");
    expect(header).toBeInTheDocument();

    const content = screen.getByText("This is a test response");
    expect(content).toBeInTheDocument();
    expect(content).toBeVisible();

    if (header) {
      await user.click(header);
      await waitFor(() => {
        expect(content).not.toBeVisible();
      });
    }
  });

  it("should handle empty content in message", () => {
    const messageWithEmptyContent: ParsedMessage = {
      role: "assistant",
      content: "",
    };
    render(<OutputCard messages={[messageWithEmptyContent]} />);
    expect(screen.getByText("Output")).toBeInTheDocument();
  });

  it("should handle tool calls in message", () => {
    const messageWithToolCalls: ParsedMessage = {
      role: "assistant",
      content: "I'll call a function",
      toolCalls: [
        {
          id: "call-1",
          name: "get_weather",
          arguments: { location: "San Francisco" },
        },
      ],
    };
    render(<OutputCard messages={[messageWithToolCalls]} />);
    expect(screen.getByText("I'll call a function")).toBeInTheDocument();
  });

  it("should display both token count and cost when both are provided", () => {
    render(<OutputCard messages={[mockMessage]} completionTokens={300} outputCost={0.003} />);
    expect(screen.getByText(/Tokens: 300/)).toBeInTheDocument();
    expect(screen.getByText(/Cost: \$0\.003000/)).toBeInTheDocument();
  });

  it("should handle collapse toggle when there are no messages", async () => {
    const user = userEvent.setup();
    render(<OutputCard messages={[]} />);

    const header = screen.getByText("Output").closest("div");
    expect(header).toBeInTheDocument();

    const noDataText = screen.getByText("No response data available");
    expect(noDataText).toBeInTheDocument();
    expect(noDataText).toBeVisible();

    if (header) {
      await user.click(header);
      await waitFor(() => {
        expect(noDataText).not.toBeVisible();
      });
    }
  });
});
