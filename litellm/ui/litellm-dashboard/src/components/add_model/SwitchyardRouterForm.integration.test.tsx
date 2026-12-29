import { beforeEach, describe, expect, it, vi } from "vitest";
import userEvent from "@testing-library/user-event";
import { fireEvent, renderWithProviders, screen, waitFor } from "../../../tests/test-utils";
import { ApiError } from "@/lib/http/client";
import SwitchyardRouterForm from "./SwitchyardRouterForm";

const apiPatch = vi.fn();

vi.mock("@/components/networking", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/components/networking")>();
  return {
    ...actual,
    apiClient: {
      ...actual.apiClient,
      patch: (...args: unknown[]) => apiPatch(...args),
    },
  };
});

vi.mock("@/components/llm_calls/fetch_models", () => ({
  fetchAvailableModels: vi
    .fn()
    .mockResolvedValue([{ model_group: "strong" }, { model_group: "fast" }, { model_group: "judge-model" }]),
}));

const VALID_INITIAL = {
  name: "stage-router",
  modelId: "switchyard-1",
  config: {
    algorithm: "stage_router",
    models: { capable: "strong", efficient: "fast" },
    options: { picker: "efficient_first" },
  },
};

describe("SwitchyardRouterForm", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    apiPatch.mockResolvedValue({});
  });

  it("marks required fields and validates onTouched after blur without showing errors on load", async () => {
    renderWithProviders(<SwitchyardRouterForm accessToken="token" initial={VALID_INITIAL} onSuccess={vi.fn()} />);

    const nameInput = screen.getByLabelText("Router name");
    expect(nameInput).toHaveAttribute("aria-required", "true");
    expect(screen.getByLabelText("Capable model")).toHaveAttribute("aria-required", "true");
    expect(screen.getByLabelText("Efficient model")).toHaveAttribute("aria-required", "true");
    expect(screen.queryByText("Enter a router name")).not.toBeInTheDocument();

    fireEvent.change(nameInput, { target: { value: "" } });
    expect(screen.queryByText("Enter a router name")).not.toBeInTheDocument();

    fireEvent.blur(nameInput);
    expect(await screen.findByText("Enter a router name")).toBeInTheDocument();
    expect(nameInput).toHaveAttribute("aria-invalid", "true");

    fireEvent.change(nameInput, { target: { value: "updated-router" } });
    await waitFor(() => expect(screen.queryByText("Enter a router name")).not.toBeInTheDocument());
  });

  it("keeps submit enabled on invalid form and focuses the first invalid field on submit", async () => {
    const user = userEvent.setup();
    renderWithProviders(<SwitchyardRouterForm accessToken="token" initial={VALID_INITIAL} onSuccess={vi.fn()} />);

    const nameInput = screen.getByLabelText("Router name");
    fireEvent.change(nameInput, { target: { value: "   " } });

    const submitButton = screen.getByRole("button", { name: "Save changes" });
    expect(submitButton).toBeEnabled();

    await user.click(submitButton);

    expect(await screen.findByText("Enter a router name")).toBeInTheDocument();
    expect(nameInput).toHaveFocus();
    expect(apiPatch).not.toHaveBeenCalled();
  });

  it("keeps submit enabled with invalid tool semantics JSON and shows inline error below the field", async () => {
    const user = userEvent.setup();
    renderWithProviders(<SwitchyardRouterForm accessToken="token" initial={VALID_INITIAL} onSuccess={vi.fn()} />);

    await user.click(screen.getByText("Advanced settings"));
    const toolSemantics = screen.getByLabelText("Tool semantics");
    fireEvent.change(toolSemantics, { target: { value: "{invalid json" } });

    const submitButton = screen.getByRole("button", { name: "Save changes" });
    expect(submitButton).toBeEnabled();

    await user.click(submitButton);

    expect(
      await screen.findByText("Enter a JSON object mapping observe, mutate, plan, or new to arrays of tool names."),
    ).toBeInTheDocument();
    expect(toolSemantics).toHaveAttribute("aria-invalid", "true");
    expect(apiPatch).not.toHaveBeenCalled();
  });

  it("locks submit with a pending state and blocks duplicate PATCH calls", async () => {
    let resolvePatch!: () => void;
    apiPatch.mockImplementation(
      () =>
        new Promise<void>((resolve) => {
          resolvePatch = resolve;
        }),
    );
    const onSuccess = vi.fn();

    renderWithProviders(<SwitchyardRouterForm accessToken="token" initial={VALID_INITIAL} onSuccess={onSuccess} />);
    const nameInput = screen.getByLabelText("Router name");

    fireEvent.submit(nameInput);
    fireEvent.submit(nameInput);

    await waitFor(() => expect(apiPatch).toHaveBeenCalledTimes(1));
    expect(screen.getByRole("button", { name: "Saving…" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Saving…" })).toHaveAttribute("aria-busy", "true");

    resolvePatch();
    await waitFor(() => expect(onSuccess).toHaveBeenCalledTimes(1));
    expect(apiPatch).toHaveBeenCalledTimes(1);
  });

  it("maps field-level server errors onto the matching field without clearing inputs", async () => {
    apiPatch.mockRejectedValueOnce(
      new ApiError("Router name already exists", 400, {
        error: { message: "Router name already exists", param: "model_name" },
      }),
    );

    const user = userEvent.setup();
    renderWithProviders(<SwitchyardRouterForm accessToken="token" initial={VALID_INITIAL} onSuccess={vi.fn()} />);

    const nameInput = screen.getByLabelText("Router name");
    fireEvent.change(nameInput, { target: { value: "duplicate-router" } });
    await user.click(screen.getByRole("button", { name: "Save changes" }));

    expect(await screen.findByText("Router name already exists")).toBeInTheDocument();
    expect(nameInput).toHaveAttribute("aria-invalid", "true");
    expect(nameInput).toHaveValue("duplicate-router");
  });

  it("shows unmapped 500 server errors in an in-form alert while keeping inputs populated", async () => {
    apiPatch.mockRejectedValueOnce(
      new ApiError("Database write failed", 500, {
        detail: { error: "Database write failed" },
      }),
    );

    const user = userEvent.setup();
    renderWithProviders(<SwitchyardRouterForm accessToken="token" initial={VALID_INITIAL} onSuccess={vi.fn()} />);

    const nameInput = screen.getByLabelText("Router name");
    fireEvent.change(nameInput, { target: { value: "kept-name" } });
    await user.click(screen.getByRole("button", { name: "Save changes" }));

    expect(await screen.findByText("Database write failed")).toBeInTheDocument();
    expect(nameInput).toHaveValue("kept-name");
  });

  it("auto-opens Advanced settings and focuses the field when a server 422 maps to an Advanced field", async () => {
    apiPatch.mockRejectedValueOnce(
      new ApiError("validation failed", 422, {
        detail: [
          {
            loc: ["body", "litellm_params", "switchyard_router_config", "options", "recent_window"],
            msg: "Recent window must be at most 100",
          },
        ],
      }),
    );

    const user = userEvent.setup();
    renderWithProviders(<SwitchyardRouterForm accessToken="token" initial={VALID_INITIAL} onSuccess={vi.fn()} />);

    await user.click(screen.getByRole("button", { name: "Save changes" }));

    expect(await screen.findByText("Recent window must be at most 100")).toBeVisible();
    const recentWindowInput = screen.getByLabelText("Recent window");
    expect(recentWindowInput).toHaveAttribute("aria-invalid", "true");
    await waitFor(() => expect(recentWindowInput).toHaveFocus());
  });

  it("auto-opens Advanced settings and focuses the first invalid classifier number on client validation", async () => {
    const user = userEvent.setup();
    const initialWithClassifier = {
      ...VALID_INITIAL,
      config: {
        ...VALID_INITIAL.config,
        models: {
          ...VALID_INITIAL.config.models,
          judge: "gpt-4o-mini",
        },
        classifier: {
          kind: "llm" as const,
          base_threshold: 0.5,
          max_output_tokens: 4096,
        },
      },
    };

    renderWithProviders(
      <SwitchyardRouterForm accessToken="token" initial={initialWithClassifier} onSuccess={vi.fn()} />,
    );

    const advancedToggle = screen.getByText("Advanced settings");
    await user.click(advancedToggle);

    const capabilityThreshold = screen.getByLabelText("Capability threshold");
    const maxOutputTokens = screen.getByLabelText("Maximum output tokens");
    fireEvent.change(capabilityThreshold, { target: { value: "1.5" } });
    fireEvent.change(maxOutputTokens, { target: { value: "0" } });

    await user.click(advancedToggle);
    await user.click(screen.getByRole("button", { name: "Save changes" }));

    expect(await screen.findByText("Enter a number between 0 and 1.")).toBeVisible();
    expect(screen.getByText("Enter a whole number greater than 0.")).toBeVisible();
    expect(capabilityThreshold).toHaveAttribute("aria-invalid", "true");
    expect(maxOutputTokens).toHaveAttribute("aria-invalid", "true");
    await waitFor(() => expect(capabilityThreshold).toHaveFocus());
    expect(apiPatch).not.toHaveBeenCalled();
  });
});
