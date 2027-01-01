import { fireEvent, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import { renderWithProviders } from "@/../tests/test-utils";
import UpdateModelCredentialsModal from "./UpdateModelCredentialsModal";
import * as networking from "./networking";
import { ApiError } from "@/lib/http/client";
import { toast } from "@/lib/toast";

vi.mock("./networking", async () => {
  const actual = await vi.importActual<typeof import("./networking")>("./networking");
  return {
    ...actual,
    apiClient: {
      ...actual.apiClient,
      patch: vi.fn().mockResolvedValue({}),
    },
  };
});

const mockApiPatch = vi.mocked(networking.apiClient.patch);
const mockToast = vi.mocked(toast);

beforeAll(() => {
  Object.defineProperty(window, "matchMedia", {
    writable: true,
    value: (query: string) => ({
      matches: false,
      media: query,
      onchange: null,
      addListener: () => {},
      removeListener: () => {},
      addEventListener: () => {},
      removeEventListener: () => {},
      dispatchEvent: () => false,
    }),
  });
});

const renderModal = (overrides: Partial<Parameters<typeof UpdateModelCredentialsModal>[0]> = {}) =>
  renderWithProviders(
    <UpdateModelCredentialsModal
      open
      onCancel={vi.fn()}
      accessToken="test-token"
      modelId="model-123"
      onUpdated={vi.fn()}
      {...overrides}
    />,
  );

describe("UpdateModelCredentialsModal", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockApiPatch.mockResolvedValue({});
  });

  it("sends a minimal PATCH with only the new api_key", async () => {
    const user = userEvent.setup();
    const onUpdated = vi.fn();
    const onCancel = vi.fn();
    renderModal({ onUpdated, onCancel });

    fireEvent.change(screen.getByLabelText(/new api key/i), { target: { value: "cred-rotated-9988" } });
    await user.click(screen.getByRole("button", { name: /update api key/i }));

    await waitFor(() => expect(mockApiPatch).toHaveBeenCalledTimes(1));
    expect(mockApiPatch).toHaveBeenCalledWith("/model/model-123/update", {
      accessToken: "test-token",
      body: { litellm_params: { api_key: "cred-rotated-9988" }, model_info: { id: "model-123" } },
    });
    expect(mockToast.success).toHaveBeenCalledWith("API key updated");
    expect(onUpdated).toHaveBeenCalledTimes(1);
    expect(onCancel).toHaveBeenCalledTimes(1);
  });

  it("marks the API key field required and validates on blur then clears on change", async () => {
    const user = userEvent.setup();
    renderModal();

    const field = screen.getByLabelText(/new api key/i);
    expect(field).toHaveAttribute("aria-required", "true");
    expect(screen.queryByText("Enter a new API key")).not.toBeInTheDocument();

    await user.click(field);
    await user.tab();
    expect(await screen.findByText("Enter a new API key")).toBeInTheDocument();
    expect(field).toHaveAttribute("aria-invalid", "true");

    fireEvent.change(field, { target: { value: "cred-valid-1" } });
    await waitFor(() => {
      expect(screen.queryByText("Enter a new API key")).not.toBeInTheDocument();
    });
  });

  it("shows the server error inline and keeps the modal open with input intact when rejected", async () => {
    mockApiPatch.mockRejectedValueOnce(
      new ApiError("A strategy router cannot route to itself", 400, {
        detail: { error: "A strategy router cannot route to itself" },
      }),
    );
    const user = userEvent.setup();
    const onCancel = vi.fn();
    renderModal({ onCancel });

    const field = screen.getByLabelText(/new api key/i);
    fireEvent.change(field, { target: { value: "cred-rotated-1" } });
    await user.click(screen.getByRole("button", { name: /update api key/i }));

    expect(await screen.findByText("A strategy router cannot route to itself")).toBeInTheDocument();
    expect(onCancel).not.toHaveBeenCalled();
    expect(field).toHaveValue("cred-rotated-1");
  });

  it("maps 422 litellm_params.api_key errors directly onto the API key field", async () => {
    mockApiPatch.mockRejectedValueOnce(
      new ApiError("Validation error", 422, {
        detail: [{ loc: ["body", "litellm_params", "api_key"], msg: "API key format is invalid" }],
      }),
    );
    const user = userEvent.setup();
    renderModal();

    const field = screen.getByLabelText(/new api key/i);
    fireEvent.change(field, { target: { value: "bad-key" } });
    await user.click(screen.getByRole("button", { name: /update api key/i }));

    expect(await screen.findByText("API key format is invalid")).toBeInTheDocument();
    expect(field).toHaveAttribute("aria-invalid", "true");
    expect(field).toHaveFocus();
  });

  it("blocks submit, renders inline error, and moves focus to the field when blank or whitespace-only", async () => {
    const user = userEvent.setup();
    renderModal();

    const field = screen.getByLabelText(/new api key/i);
    await user.click(screen.getByRole("button", { name: /update api key/i }));

    expect(await screen.findByText("Enter a new API key")).toBeInTheDocument();
    expect(field).toHaveFocus();
    expect(mockApiPatch).not.toHaveBeenCalled();

    fireEvent.change(field, { target: { value: "   " } });
    await user.click(screen.getByRole("button", { name: /update api key/i }));

    expect(await screen.findByText("Enter a new API key")).toBeInTheDocument();
    expect(mockApiPatch).not.toHaveBeenCalled();
  });

  it("locks submit, disables cancel, and hides close button while request is in flight", async () => {
    const user = userEvent.setup();
    let resolvePatch!: (value: Record<string, never>) => void;
    mockApiPatch.mockImplementation(
      () =>
        new Promise((resolve) => {
          resolvePatch = resolve;
        }),
    );
    const onCancel = vi.fn();
    renderModal({ onCancel });

    fireEvent.change(screen.getByLabelText(/new api key/i), { target: { value: "cred-inflight-1" } });
    const submitButton = screen.getByRole("button", { name: /update api key/i });
    await user.click(submitButton);

    await waitFor(() => {
      expect(submitButton).toBeDisabled();
    });
    expect(submitButton).toHaveAttribute("aria-busy", "true");
    expect(screen.getByRole("button", { name: "Cancel" })).toBeDisabled();
    expect(screen.queryByRole("button", { name: /close/i })).not.toBeInTheDocument();

    await user.click(submitButton);
    expect(mockApiPatch).toHaveBeenCalledTimes(1);

    resolvePatch({});
    await waitFor(() => {
      expect(onCancel).toHaveBeenCalledTimes(1);
    });
  });

  it("trims surrounding whitespace off the key it sends", async () => {
    const user = userEvent.setup();
    renderModal();

    fireEvent.change(screen.getByLabelText(/new api key/i), { target: { value: "  cred-pad-77  " } });
    await user.click(screen.getByRole("button", { name: /update api key/i }));

    await waitFor(() => expect(mockApiPatch).toHaveBeenCalledTimes(1));
    expect(mockApiPatch).toHaveBeenCalledWith("/model/model-123/update", {
      accessToken: "test-token",
      body: { litellm_params: { api_key: "cred-pad-77" }, model_info: { id: "model-123" } },
    });
  });

  it("submits on Enter from inside the key field", async () => {
    const user = userEvent.setup();
    renderModal();

    await user.type(screen.getByLabelText(/new api key/i), "cred-enter-1{Enter}");

    await waitFor(() => expect(mockApiPatch).toHaveBeenCalledTimes(1));
    expect(mockApiPatch).toHaveBeenCalledWith("/model/model-123/update", {
      accessToken: "test-token",
      body: { litellm_params: { api_key: "cred-enter-1" }, model_info: { id: "model-123" } },
    });
  });

  it("reveals and re-hides the key without touching the value", async () => {
    const user = userEvent.setup();
    renderModal();

    const field = screen.getByLabelText(/new api key/i);
    fireEvent.change(field, { target: { value: "cred-peek-42" } });
    expect(field).toHaveAttribute("type", "password");

    await user.click(screen.getByRole("button", { name: /show password/i }));
    expect(field).toHaveAttribute("type", "text");
    expect(field).toHaveValue("cred-peek-42");

    await user.click(screen.getByRole("button", { name: /hide password/i }));
    expect(field).toHaveAttribute("type", "password");
    expect(field).toHaveValue("cred-peek-42");
  });
});
