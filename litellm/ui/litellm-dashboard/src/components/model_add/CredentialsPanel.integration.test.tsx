import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { CredentialItem, credentialDeleteCall, modelDeleteCall, modelInfoCall } from "@/components/networking";
import { toast } from "@/lib/toast";

import CredentialsPanel from "./CredentialsPanel";

const mockUseAuthorized = vi.fn();
const mockUseCredentials = vi.fn();

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: () => mockUseAuthorized(),
}));

vi.mock("@/app/(dashboard)/hooks/credentials/useCredentials", () => ({
  useCredentials: () => mockUseCredentials(),
}));

vi.mock("@/components/networking", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/components/networking")>();
  return {
    ...actual,
    credentialDeleteCall: vi.fn(),
    modelDeleteCall: vi.fn(),
    modelInfoCall: vi.fn(),
  };
});

const credentials: CredentialItem[] = [
  {
    credential_name: "openai-key",
    credential_values: {},
    credential_info: { custom_llm_provider: "openai" },
  },
];

const renderPanel = () =>
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false, gcTime: 0 } } })}>
      <CredentialsPanel />
    </QueryClientProvider>,
  );

beforeEach(() => {
  vi.clearAllMocks();
});

describe("CredentialsPanel deleting", () => {
  const subscription: CredentialItem = {
    credential_name: "work",
    credential_values: { anthropic_auth_type: "claude_subscription" },
    credential_info: { custom_llm_provider: "anthropic" },
  };
  const confirmDelete = async (name: string) => {
    const user = userEvent.setup();
    await user.click(screen.getByTestId(`credential-actions-${name}`));
    await user.click(await screen.findByTestId("credential-action-delete"));
    fireEvent.change(await screen.findByPlaceholderText(name), { target: { value: name } });
    await user.click(screen.getByRole("button", { name: "Delete" }));
  };

  beforeEach(() => {
    mockUseAuthorized.mockReturnValue({ accessToken: "test-token", userId: "admin", userRole: "Admin" });
    mockUseCredentials.mockReturnValue({
      data: { credentials: [...credentials, subscription] },
      isLoading: false,
      refetch: vi.fn(),
    });
    vi.mocked(modelInfoCall).mockResolvedValue({
      data: [{ model_info: { id: "m-1" }, litellm_params: { litellm_credential_name: "work" } }],
      total_pages: 1,
    });
  });

  it("deletes a Claude subscription's models along with it", async () => {
    renderPanel();

    await confirmDelete("work");

    await waitFor(() => expect(credentialDeleteCall).toHaveBeenCalledWith("test-token", "work"));
    expect(modelDeleteCall).toHaveBeenCalledExactlyOnceWith("test-token", "m-1");
  });

  it("deletes nothing and lists the models when config.yaml models use the subscription", async () => {
    vi.mocked(modelInfoCall).mockResolvedValue({
      data: [
        { model_info: { id: "m-1", db_model: true }, litellm_params: { litellm_credential_name: "work" } },
        {
          model_name: "config-haiku",
          model_info: { id: "m-2", db_model: false },
          litellm_params: { litellm_credential_name: "work" },
        },
      ],
      total_pages: 1,
    });
    renderPanel();

    await confirmDelete("work");

    await waitFor(() => expect(toast.error).toHaveBeenCalledWith(expect.stringContaining("config-haiku")));
    expect(modelDeleteCall).not.toHaveBeenCalled();
    expect(credentialDeleteCall).not.toHaveBeenCalled();
  });

  it("leaves models alone for any other credential", async () => {
    renderPanel();

    await confirmDelete("openai-key");

    await waitFor(() => expect(credentialDeleteCall).toHaveBeenCalledWith("test-token", "openai-key"));
    expect(modelDeleteCall).not.toHaveBeenCalled();
  });
});
