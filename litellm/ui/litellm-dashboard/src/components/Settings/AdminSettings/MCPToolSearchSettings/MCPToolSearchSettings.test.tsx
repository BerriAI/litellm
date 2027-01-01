import React from "react";
import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, act, fireEvent, waitFor } from "@testing-library/react";
import MCPToolSearchSettings from "./MCPToolSearchSettings";
import {
  useMCPToolSearchSettings,
  useUpdateMCPToolSearchSettings,
  type MCPToolSearchSettings as MCPToolSearchSettingsPayload,
} from "@/app/(dashboard)/hooks/mcpToolSearchSettings/useMCPToolSearchSettings";
import { ApiError } from "@/lib/http/client";

vi.mock("@/app/(dashboard)/hooks/mcpToolSearchSettings/useMCPToolSearchSettings", () => ({
  useMCPToolSearchSettings: vi.fn(),
  useUpdateMCPToolSearchSettings: vi.fn(),
}));

vi.mock("@/components/llm_calls/fetch_models", () => ({
  fetchAvailableModels: vi.fn().mockResolvedValue([{ model_group: "text-embedding-3-small", mode: "embedding" }]),
}));

const mockMutateAsync = vi.fn();

const EDITED_PAYLOAD = {
  embedding_model: "text-embedding-3-small",
  rerank_model: "rerank-2.5",
  top_k: 8,
  similarity_threshold: 0.25,
  core_tools: ["treasury-get_rates", "weather-forecast"],
};

const STORED = {
  field_schema: {},
  values: {
    embedding_model: "text-embedding-3-small",
    rerank_model: "rerank-2.5",
    top_k: 3,
    similarity_threshold: 0.25,
    core_tools: ["treasury-get_rates"],
  },
};

type SettingsQuery = ReturnType<typeof useMCPToolSearchSettings>;
type SettingsMutation = ReturnType<typeof useUpdateMCPToolSearchSettings>;

const settled = (data: typeof STORED | undefined, overrides: Partial<SettingsQuery> = {}) =>
  ({ data, isLoading: false, isError: false, error: null, ...overrides }) as SettingsQuery;

async function renderSettings(accessToken: string | null = "token") {
  const result = render(<MCPToolSearchSettings accessToken={accessToken} />);
  await act(async () => {});
  return result;
}

describe("MCPToolSearchSettings", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockMutateAsync.mockResolvedValue(EDITED_PAYLOAD);
    vi.mocked(useMCPToolSearchSettings).mockReturnValue(settled(STORED));
    vi.mocked(useUpdateMCPToolSearchSettings).mockReturnValue({
      mutateAsync: mockMutateAsync,
      isPending: false,
    } as unknown as SettingsMutation);
  });

  it("shows the stored settings and keeps Save enabled when idle", async () => {
    await renderSettings();

    expect(screen.getByLabelText(/top k results/i)).toHaveValue(3);
    expect(screen.getByLabelText(/always returned first/i)).toHaveValue("treasury-get_rates");
    expect(screen.getByRole("slider", { hidden: true })).toHaveAttribute("aria-valuenow", "0.25");
    expect(screen.getByRole("button", { name: /save settings/i })).toBeEnabled();
  });

  it("sends the edited settings as the proxy's PATCH payload and shows inline Saved", async () => {
    await renderSettings();

    fireEvent.change(screen.getByLabelText(/top k results/i), { target: { value: "8" } });
    fireEvent.change(screen.getByLabelText(/always returned first/i), {
      target: { value: "treasury-get_rates\nweather-forecast" },
    });
    fireEvent.click(screen.getByRole("button", { name: /save settings/i }));

    await waitFor(() => expect(mockMutateAsync).toHaveBeenCalledTimes(1));
    expect(mockMutateAsync).toHaveBeenCalledWith(EDITED_PAYLOAD);
    expect(await screen.findByText("Saved")).toBeInTheDocument();
  });

  it("locks submit while saving and prevents duplicate requests", async () => {
    let resolveSave!: (value: MCPToolSearchSettingsPayload) => void;
    mockMutateAsync.mockImplementation(
      () =>
        new Promise<MCPToolSearchSettingsPayload>((resolve) => {
          resolveSave = resolve;
        }),
    );

    await renderSettings();

    const saveButton = screen.getByRole("button", { name: /save settings/i });
    fireEvent.click(saveButton);
    fireEvent.click(saveButton);

    const savingButton = await screen.findByRole("button", { name: /saving/i });
    expect(savingButton).toBeDisabled();
    expect(savingButton).toHaveAttribute("aria-busy", "true");
    expect(mockMutateAsync).toHaveBeenCalledTimes(1);

    resolveSave(EDITED_PAYLOAD);
    expect(await screen.findByText("Saved")).toBeInTheDocument();
  });

  it("maps core_tools server field errors onto the textarea and preserves input", async () => {
    mockMutateAsync.mockRejectedValue(
      new ApiError("Validation failed", 422, {
        detail: [{ loc: ["body", "core_tools"], msg: "Invalid tool name" }],
      }),
    );

    await renderSettings();

    const textarea = screen.getByLabelText(/always returned first/i);
    fireEvent.change(textarea, { target: { value: "bad tool" } });
    fireEvent.click(screen.getByRole("button", { name: /save settings/i }));

    expect(await screen.findByText("Invalid tool name")).toBeInTheDocument();
    expect(textarea).toHaveValue("bad tool");
    expect(textarea).toHaveAttribute("aria-invalid", "true");
    expect(textarea).toHaveFocus();
  });

  it("surfaces unmatched server errors in FormErrorAlert", async () => {
    mockMutateAsync.mockRejectedValue(new ApiError("Backend error", 500, { detail: "Backend error" }));

    await renderSettings();
    fireEvent.click(screen.getByRole("button", { name: /save settings/i }));

    await waitFor(() => {
      const destructive = screen
        .getAllByRole("alert")
        .find((el) => el.getAttribute("data-variant") === "destructive");
      expect(destructive).toHaveTextContent("Backend error");
    });
  });

  it("asks the user to log in without a token and surfaces load errors", async () => {
    await renderSettings(null);
    expect(screen.getByText(/please log in/i)).toBeInTheDocument();

    vi.mocked(useMCPToolSearchSettings).mockReturnValue(
      settled(undefined, { isError: true, error: new Error("Database not connected") }),
    );
    await renderSettings();
    expect(screen.getByText("Database not connected")).toBeInTheDocument();
  });
});
