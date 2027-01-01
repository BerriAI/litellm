import { describe, it, expect, vi, beforeEach } from "vitest";
import userEvent from "@testing-library/user-event";
import { fireEvent, renderWithProviders, screen, testQueryClient, waitFor } from "../../../../../tests/test-utils";
import ModelRetrySettingsPanel from "./ModelRetrySettingsPanel";
import { apiClient } from "@/components/networking";

vi.mock("@/components/networking", () => ({
  apiClient: {
    get: vi.fn(),
    post: vi.fn(),
  },
}));

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: () => ({
    accessToken: "test-token",
    userId: "user-1",
    userRole: "Admin",
  }),
}));

vi.mock("@/app/(dashboard)/models-and-endpoints/useModelDashboardData", () => ({
  useModelDashboardData: () => ({
    availableModelGroups: ["gpt-4", "claude-3"],
  }),
}));

const mockCallbacksResponse = {
  router_settings: {
    num_retries: 2,
    retry_policy: {
      RateLimitErrorRetries: 3,
    },
    model_group_retry_policy: {
      "gpt-4": {
        TimeoutErrorRetries: 5,
      },
    },
  },
};

describe("ModelRetrySettingsPanel", () => {
  beforeEach(() => {
    testQueryClient.clear();
    vi.clearAllMocks();
    vi.mocked(apiClient.get).mockResolvedValue(mockCallbacksResponse);
    vi.mocked(apiClient.post).mockResolvedValue({});
  });

  it("loads retry settings via useCallbacks and saves updates with inline Saved confirmation", async () => {
    const user = userEvent.setup();
    renderWithProviders(<ModelRetrySettingsPanel />);

    const rateLimitInput = await screen.findByLabelText("RateLimitError (429) retry count");
    await waitFor(() => {
      expect(rateLimitInput).toHaveValue(3);
    });

    fireEvent.change(rateLimitInput, { target: { value: "6" } });
    await user.click(screen.getByRole("button", { name: /save/i }));

    await waitFor(() => {
      expect(apiClient.post).toHaveBeenCalledWith("/config/update", {
        accessToken: "test-token",
        body: {
          router_settings: {
            retry_policy: { RateLimitErrorRetries: 6 },
            model_group_retry_policy: { "gpt-4": { TimeoutErrorRetries: 5 } },
          },
        },
      });
    });

    expect(await screen.findByRole("status")).toHaveTextContent(/saved/i);
    await waitFor(() => {
      expect(apiClient.get).toHaveBeenCalledTimes(2);
    });
  });

  it("locks submit while saving so rapid double-clicks only send one request", async () => {
    const user = userEvent.setup();
    let resolvePost!: (value: unknown) => void;
    vi.mocked(apiClient.post).mockImplementation(
      () =>
        new Promise((resolve) => {
          resolvePost = resolve;
        }),
    );

    renderWithProviders(<ModelRetrySettingsPanel />);
    const rateLimitInput = await screen.findByLabelText("RateLimitError (429) retry count");
    await waitFor(() => {
      expect(rateLimitInput).toHaveValue(3);
    });

    const saveButton = screen.getByRole("button", { name: /save/i });
    await user.click(saveButton);
    await user.click(saveButton);

    expect(apiClient.post).toHaveBeenCalledTimes(1);
    expect(saveButton).toBeDisabled();
    expect(saveButton).toHaveAttribute("aria-busy", "true");

    resolvePost({});
    expect(await screen.findByRole("status")).toHaveTextContent(/saved/i);
  });

  it("shows a FormErrorAlert and preserves edited values when saving fails", async () => {
    const user = userEvent.setup();
    vi.mocked(apiClient.post).mockRejectedValue(new Error("Retry policy rejected"));

    renderWithProviders(<ModelRetrySettingsPanel />);
    const rateLimitInput = await screen.findByLabelText("RateLimitError (429) retry count");
    await waitFor(() => {
      expect(rateLimitInput).toHaveValue(3);
    });

    fireEvent.change(rateLimitInput, { target: { value: "8" } });
    await user.click(screen.getByRole("button", { name: /save/i }));

    expect(await screen.findByRole("alert")).toHaveTextContent(/retry policy rejected/i);
    expect(screen.queryByRole("status")).not.toBeInTheDocument();
    expect(rateLimitInput).toHaveValue(8);
  });
});
