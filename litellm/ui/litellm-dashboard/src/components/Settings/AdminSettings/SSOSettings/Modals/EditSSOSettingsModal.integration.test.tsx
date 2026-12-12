import { fireEvent, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { renderWithProviders } from "../../../../../../tests/test-utils";
import EditSSOSettingsModal from "./EditSSOSettingsModal";
import { useSSOSettings } from "@/app/(dashboard)/hooks/sso/useSSOSettings";
import { useEditSSOSettings } from "@/app/(dashboard)/hooks/sso/useEditSSOSettings";

vi.mock("@/app/(dashboard)/hooks/sso/useSSOSettings", () => ({ useSSOSettings: vi.fn() }));
vi.mock("@/app/(dashboard)/hooks/sso/useEditSSOSettings", () => ({ useEditSSOSettings: vi.fn() }));

const mutateAsync = vi.fn().mockResolvedValue({});

const storedGoogleConfig = {
  google_client_id: "stored-client-id",
  google_client_secret: "stored-client-secret",
  user_email: "admin@example.com",
  proxy_base_url: "https://gateway.example.com",
};

const authentikOrigin = "https://identity.example.com";
const storedAuthentikConfig = {
  ...storedGoogleConfig,
  google_client_id: null,
  google_client_secret: null,
  generic_client_id: "litellm",
  generic_client_secret: "stored-client-secret",
  generic_authorization_endpoint: authentikOrigin + "/application/o/authorize/",
  generic_token_endpoint: authentikOrigin + "/application/o/token/",
  generic_userinfo_endpoint: authentikOrigin + "/application/o/userinfo/",
};

const seed = (values: Record<string, unknown> = storedGoogleConfig) => {
  vi.mocked(useSSOSettings).mockReturnValue({
    data: { values },
    isLoading: false,
    error: null,
  } as unknown as ReturnType<typeof useSSOSettings>);
  vi.mocked(useEditSSOSettings).mockReturnValue({
    mutateAsync,
    isPending: false,
  } as unknown as ReturnType<typeof useEditSSOSettings>);
};

const saveButton = () => screen.getByRole("button", { name: "Save" });

describe("EditSSOSettingsModal (real form tree)", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    seed();
  });

  it("blocks the save when a required credential is cleared", async () => {
    const user = userEvent.setup({ pointerEventsCheck: 0 });
    renderWithProviders(<EditSSOSettingsModal isVisible={true} onCancel={vi.fn()} onSuccess={vi.fn()} />);

    await user.clear(await screen.findByLabelText("Google Client ID"));
    await user.click(saveButton());

    expect(await screen.findByText("Please enter the google client id")).toBeInTheDocument();
    expect(mutateAsync).not.toHaveBeenCalled();
  });

  it("sends only the changed field and leaves the masked secret out", async () => {
    const user = userEvent.setup({ pointerEventsCheck: 0 });
    renderWithProviders(<EditSSOSettingsModal isVisible={true} onCancel={vi.fn()} onSuccess={vi.fn()} />);

    await user.clear(await screen.findByLabelText("Google Client ID"));
    fireEvent.change(screen.getByLabelText("Google Client ID"), { target: { value: "rotated-client-id" } });
    await user.click(saveButton());

    await waitFor(() => expect(mutateAsync).toHaveBeenCalledTimes(1));
    expect(mutateAsync.mock.calls[0][0]).toEqual({ google_client_id: "rotated-client-id" });
  });

  it("sends an empty patch when nothing changed", async () => {
    const user = userEvent.setup({ pointerEventsCheck: 0 });
    renderWithProviders(<EditSSOSettingsModal isVisible={true} onCancel={vi.fn()} onSuccess={vi.fn()} />);

    await screen.findByLabelText("Google Client ID");
    await user.click(saveButton());

    await waitFor(() => expect(mutateAsync).toHaveBeenCalledTimes(1));
    expect(mutateAsync.mock.calls[0][0]).toEqual({});
  });

  it("sends a new secret when the admin types one", async () => {
    const user = userEvent.setup({ pointerEventsCheck: 0 });
    renderWithProviders(<EditSSOSettingsModal isVisible={true} onCancel={vi.fn()} onSuccess={vi.fn()} />);

    fireEvent.change(await screen.findByLabelText("Google Client Secret"), { target: { value: "new-secret" } });
    await user.click(saveButton());

    await waitFor(() => expect(mutateAsync).toHaveBeenCalledTimes(1));
    expect(mutateAsync.mock.calls[0][0]).toEqual({ google_client_secret: "new-secret" });
  });

  it("reopens Authentik and saves a scope edit without resending the secret", async () => {
    seed(storedAuthentikConfig);
    const user = userEvent.setup({ pointerEventsCheck: 0 });
    renderWithProviders(<EditSSOSettingsModal isVisible={true} onCancel={vi.fn()} onSuccess={vi.fn()} />);

    expect(await screen.findByLabelText("Identity Provider URL")).toHaveValue(authentikOrigin);
    expect(screen.getByLabelText("Client Secret")).toHaveValue("");
    expect(screen.getByText("https://identity.example.com/application/o/token/")).toBeInTheDocument();
    expect(screen.getByText(/https:\/\/gateway.example.com\/sso\/callback/)).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("Scopes"), { target: { value: "openid email" } });
    await user.click(saveButton());

    await waitFor(() => expect(mutateAsync).toHaveBeenCalledWith({ generic_scope: "openid email" }, expect.anything()));
  });

  it("requires credentials for a different Authentik origin", async () => {
    seed(storedAuthentikConfig);
    const user = userEvent.setup({ pointerEventsCheck: 0 });
    renderWithProviders(<EditSSOSettingsModal isVisible={true} onCancel={vi.fn()} onSuccess={vi.fn()} />);

    fireEvent.change(await screen.findByLabelText("Identity Provider URL"), {
      target: { value: "https://new.example.com" },
    });
    await user.click(saveButton());

    expect(await screen.findByText("Enter the client secret for this connection")).toBeInTheDocument();
    expect(mutateAsync).not.toHaveBeenCalled();
  });

  it("sends role_mappings null when the admin unchecks role mappings", async () => {
    seed({
      generic_client_id: "stored-client-id",
      generic_client_secret: "kc-s****6e0d",
      generic_authorization_endpoint: "https://idp.example.com/authorize",
      generic_token_endpoint: "https://idp.example.com/token",
      generic_userinfo_endpoint: "https://idp.example.com/userinfo",
      user_email: "admin@example.com",
      proxy_base_url: "https://gateway.example.com",
      role_mappings: {
        provider: "generic",
        group_claim: "groups",
        default_role: "internal_user",
        roles: { proxy_admin: ["admins"], proxy_admin_viewer: [], internal_user: [], internal_user_viewer: [] },
      },
    });
    const user = userEvent.setup({ pointerEventsCheck: 0 });
    renderWithProviders(<EditSSOSettingsModal isVisible={true} onCancel={vi.fn()} onSuccess={vi.fn()} />);

    await user.click((await screen.findAllByLabelText("Use Role Mappings"))[0]);
    await user.click(saveButton());

    await waitFor(() => expect(mutateAsync).toHaveBeenCalledTimes(1));
    expect(mutateAsync.mock.calls[0][0]).toEqual({ role_mappings: null });
  });
});
