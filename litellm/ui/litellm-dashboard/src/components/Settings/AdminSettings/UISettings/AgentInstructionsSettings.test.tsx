import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import {
  DEFAULT_AGENT_INSTRUCTIONS_TEMPLATE,
  PREVIEW_VIRTUAL_KEY_PLACEHOLDER,
} from "@/components/shared/agentInstructionsTemplate";
import AgentInstructionsSettings from "./AgentInstructionsSettings";

const mockUseUISettings = vi.fn();
const mockMutate = vi.fn();

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: () => ({ accessToken: "test-token" }),
}));

vi.mock("@/app/(dashboard)/hooks/uiSettings/useUISettings", () => ({
  useUISettings: () => mockUseUISettings(),
}));

vi.mock("@/app/(dashboard)/hooks/uiSettings/useUpdateUISettings", () => ({
  useUpdateUISettings: () => ({ mutate: mockMutate, isPending: false }),
}));

vi.mock("@/components/networking", () => ({
  getGatewayBaseUrl: () => "https://gateway.example.com/",
}));

describe("AgentInstructionsSettings", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockUseUISettings.mockReturnValue({
      data: { values: { agent_instructions_template: null }, source: {} },
      isLoading: false,
    });
  });

  it("prefills the starter template with Using default status and disabled save/reset", () => {
    render(<AgentInstructionsSettings />);

    expect(screen.getByText("Using default")).toBeInTheDocument();
    expect(screen.getByLabelText("Template")).toHaveValue(DEFAULT_AGENT_INSTRUCTIONS_TEMPLATE);
    expect(screen.getByRole("button", { name: "Reset to default" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Save changes" })).toBeDisabled();
  });

  it("saves a custom template and shows a live preview without default provider icons", async () => {
    const user = userEvent.setup();
    render(<AgentInstructionsSettings />);

    const textarea = screen.getByLabelText("Template");
    const customTemplate = "Use Mistral Vibe\nURL: {{gateway_url}}\nKey: {{virtual_key}}";
    fireEvent.change(textarea, { target: { value: customTemplate } });

    await user.click(screen.getByRole("button", { name: "Preview" }));
    expect(screen.getByText(/Default provider icons hidden when customized/)).toBeInTheDocument();
    expect(screen.getByText(/URL: https:\/\/gateway\.example\.com/)).toBeInTheDocument();
    expect(screen.getByText(new RegExp(`Key: ${PREVIEW_VIRTUAL_KEY_PLACEHOLDER}`))).toBeInTheDocument();
    expect(screen.queryByRole("img", { name: "Claude Code" })).not.toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Save changes" }));
    expect(mockMutate).toHaveBeenCalledWith(
      { agent_instructions_template: customTemplate },
      expect.objectContaining({ onSuccess: expect.any(Function), onError: expect.any(Function) }),
    );
  });

  it("inserts template variables when clicking the variable buttons", async () => {
    const user = userEvent.setup();
    render(<AgentInstructionsSettings />);

    const textarea = screen.getByLabelText("Template") as HTMLTextAreaElement;
    fireEvent.change(textarea, { target: { value: "Gateway: " } });
    textarea.setSelectionRange(9, 9);

    await user.click(screen.getByRole("button", { name: "{{gateway_url}}" }));
    expect(textarea).toHaveValue("Gateway: {{gateway_url}}");
  });

  it("clears a saved custom template back to default via Reset to default", async () => {
    const user = userEvent.setup();
    mockUseUISettings.mockReturnValue({
      data: {
        values: { agent_instructions_template: "Custom instructions for {{gateway_url}}" },
        source: { agent_instructions_template: "db" },
      },
      isLoading: false,
    });

    render(<AgentInstructionsSettings />);

    expect(screen.getByText("Custom template active")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Reset to default" }));

    expect(mockMutate).toHaveBeenCalledWith(
      { agent_instructions_template: null },
      expect.objectContaining({ onSuccess: expect.any(Function), onError: expect.any(Function) }),
    );
  });

  it("disables editing when managed by config.yaml", () => {
    mockUseUISettings.mockReturnValue({
      data: {
        values: { agent_instructions_template: "Config template" },
        source: { agent_instructions_template: "config" },
      },
      isLoading: false,
    });

    render(<AgentInstructionsSettings />);

    expect(screen.getByLabelText("Template")).toBeDisabled();
    expect(screen.getByRole("button", { name: "{{gateway_url}}" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Reset to default" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Save changes" })).toBeDisabled();
    expect(screen.getByText(/Managed by your config file/i)).toBeInTheDocument();
  });
});
