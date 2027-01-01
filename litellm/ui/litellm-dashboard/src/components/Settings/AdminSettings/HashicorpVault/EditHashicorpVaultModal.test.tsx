import { fireEvent, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { ApiError } from "@/lib/http/client";
import { toast } from "@/lib/toast";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { renderWithProviders } from "../../../../../tests/test-utils";
import EditHashicorpVaultModal from "./EditHashicorpVaultModal";
import type { HashicorpVaultConfig } from "@/app/(dashboard)/hooks/configOverrides/hashicorpVaultApi";
import { useHashicorpVaultConfig } from "@/app/(dashboard)/hooks/configOverrides/useHashicorpVaultConfig";
import { useUpdateHashicorpVaultConfig } from "@/app/(dashboard)/hooks/configOverrides/useUpdateHashicorpVaultConfig";

vi.mock("@/app/(dashboard)/hooks/configOverrides/useHashicorpVaultConfig", () => ({
  useHashicorpVaultConfig: vi.fn(),
}));

vi.mock("@/app/(dashboard)/hooks/configOverrides/useUpdateHashicorpVaultConfig", () => ({
  useUpdateHashicorpVaultConfig: vi.fn(),
}));

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: () => ({ accessToken: "sk-access-token" }),
}));

vi.mock("@/lib/toast", () => ({
  toast: { success: vi.fn() },
}));

const ALL_FIELDS = [
  "vault_addr",
  "vault_namespace",
  "vault_login_namespace",
  "vault_secret_namespace",
  "vault_mount_name",
  "vault_path_prefix",
  "vault_token",
  "approle_role_id",
  "approle_secret_id",
  "approle_mount_path",
  "client_cert",
  "client_key",
  "vault_cert_role",
] as const;

const propertiesFor = (fields: readonly string[]) =>
  Object.fromEntries(fields.map((name) => [name, { description: `${name} description` }]));

const mutateAsync = vi.fn();

const setup = (options?: { values?: HashicorpVaultConfig; fields?: readonly string[] }) => {
  vi.mocked(useHashicorpVaultConfig).mockReturnValue({
    data: {
      field_schema: { properties: propertiesFor(options?.fields ?? ALL_FIELDS) },
      values: options?.values ?? {},
    },
  } as unknown as ReturnType<typeof useHashicorpVaultConfig>);

  vi.mocked(useUpdateHashicorpVaultConfig).mockReturnValue({
    mutateAsync,
  } as unknown as ReturnType<typeof useUpdateHashicorpVaultConfig>);
};

const renderModal = (onSuccess = vi.fn(), onCancel = vi.fn()) =>
  renderWithProviders(<EditHashicorpVaultModal isVisible={true} onCancel={onCancel} onSuccess={onSuccess} />);

const save = async (user: ReturnType<typeof userEvent.setup>) =>
  user.click(screen.getByRole("button", { name: "Save" }));

describe("EditHashicorpVaultModal", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mutateAsync.mockResolvedValue({ status: "success", message: "saved" });
  });

  it("clears untouched non-sensitive fields and omits untouched sensitive fields", async () => {
    setup({
      values: {
        vault_addr: "https://vault.example.com",
        vault_namespace: "team-ns",
        vault_token: "super-secret-token",
        approle_secret_id: "super-secret-id",
      },
    });
    const user = userEvent.setup();
    renderModal();

    await save(user);

    await waitFor(() => {
      expect(mutateAsync).toHaveBeenCalledTimes(1);
    });
    const expectedPayload = {
      vault_addr: "https://vault.example.com",
      vault_namespace: "team-ns",
      vault_login_namespace: "",
      vault_secret_namespace: "",
      vault_mount_name: "",
      vault_path_prefix: "",
      approle_role_id: "",
      approle_mount_path: "",
      client_cert: "",
      vault_cert_role: "",
    };
    expect(mutateAsync.mock.calls[0][0]).toEqual(expectedPayload);
  });

  it("sends a sensitive field only once it is typed into", async () => {
    setup({ values: { vault_addr: "https://vault.example.com", vault_token: "super-secret-token" } });
    const user = userEvent.setup();
    renderModal();

    fireEvent.change(screen.getByLabelText("Token"), { target: { value: "rotated-token" } });
    await save(user);

    await waitFor(() => {
      expect(mutateAsync).toHaveBeenCalledTimes(1);
    });
    expect(mutateAsync.mock.calls[0][0]).toMatchObject({ vault_token: "rotated-token" });
  });

  it("sends the login and secret namespaces the admin types in", async () => {
    setup({ values: { vault_addr: "https://vault.example.com", vault_namespace: "root" } });
    const user = userEvent.setup();
    renderModal();

    fireEvent.change(screen.getByLabelText("Login Namespace"), { target: { value: "root" } });
    fireEvent.change(screen.getByLabelText("Secret Namespace"), { target: { value: "teams/team-a" } });
    await save(user);

    await waitFor(() => {
      expect(mutateAsync).toHaveBeenCalledTimes(1);
    });
    expect(mutateAsync.mock.calls[0][0]).toMatchObject({
      vault_namespace: "root",
      vault_login_namespace: "root",
      vault_secret_namespace: "teams/team-a",
    });
  });

  it("never seeds a stored secret into its input", () => {
    setup({ values: { vault_token: "super-secret-token", approle_secret_id: "super-secret-id" } });
    renderModal();

    expect(screen.getByLabelText("Token")).toHaveValue("");
    expect(screen.getByLabelText("Secret ID")).toHaveValue("");
  });

  it("renders only the fields the schema declares, and sends only those", async () => {
    setup({ fields: ["vault_addr", "vault_token"], values: { vault_addr: "https://vault.example.com" } });
    const user = userEvent.setup();
    renderModal();

    expect(screen.queryByLabelText("Namespace")).not.toBeInTheDocument();
    expect(screen.queryByLabelText("Role ID")).not.toBeInTheDocument();

    await save(user);

    await waitFor(() => {
      expect(mutateAsync).toHaveBeenCalledTimes(1);
    });
    expect(mutateAsync.mock.calls[0][0]).toEqual({ vault_addr: "https://vault.example.com" });
  });

  it("blocks the submit when the vault address does not start with http", async () => {
    setup({ values: {} });
    const user = userEvent.setup();
    renderModal();

    fireEvent.change(screen.getByLabelText("Vault Address"), { target: { value: "vault.example.com" } });
    await save(user);

    expect(await screen.findByText("Must start with http:// or https://")).toBeInTheDocument();
    expect(mutateAsync).not.toHaveBeenCalled();
  });

  it("tells the admin a stored secret is kept when the field is left blank", () => {
    setup({ values: { vault_token: "super-secret-token" } });
    renderModal();

    expect(screen.getByLabelText("Token")).toHaveAttribute(
      "placeholder",
      "Leave blank to keep existing (super-secret-token)",
    );
  });

  it("falls back to the schema description when no secret is stored yet", () => {
    setup({ values: {} });
    renderModal();

    expect(screen.getByLabelText("Token")).toHaveAttribute("placeholder", "vault_token description");
  });

  it("closes without saving when cancelled", async () => {
    setup({ values: {} });
    const onCancel = vi.fn();
    const user = userEvent.setup();
    renderModal(vi.fn(), onCancel);

    await user.click(screen.getByRole("button", { name: "Cancel" }));

    expect(onCancel).toHaveBeenCalledTimes(1);
    expect(mutateAsync).not.toHaveBeenCalled();
  });

  it("requires the server address and focuses it when a blank form is saved", async () => {
    setup({ values: {} });
    const user = userEvent.setup();
    renderModal();

    await save(user);

    expect(await screen.findByText("Enter the Vault address")).toBeInTheDocument();
    expect(screen.getByLabelText("Vault Address")).toHaveFocus();
    expect(screen.getByLabelText("Vault Address")).toBeRequired();
    expect(mutateAsync).not.toHaveBeenCalled();
  });

  it("shows the address error on blur and clears it once the value is fixed", async () => {
    setup({ values: {} });
    renderModal();
    const address = screen.getByLabelText("Vault Address");

    fireEvent.change(address, { target: { value: "server.example.com" } });
    expect(screen.queryByText("Must start with http:// or https://")).not.toBeInTheDocument();
    fireEvent.blur(address);
    expect(await screen.findByText("Must start with http:// or https://")).toBeInTheDocument();

    fireEvent.change(address, { target: { value: "https://server.example.com" } });
    await waitFor(() => expect(address).not.toHaveAttribute("aria-invalid"));
  });

  it("sends one request and blocks Save, Cancel, and Escape until it settles", async () => {
    setup({ values: { vault_addr: "https://server.example.com" } });
    const { promise, resolve } = Promise.withResolvers<void>();
    mutateAsync.mockReturnValue(promise);
    const onCancel = vi.fn();
    const onSuccess = vi.fn();
    const user = userEvent.setup();
    renderModal(onSuccess, onCancel);

    await user.type(screen.getByLabelText("Vault Address"), "{Enter}");
    const saving = await screen.findByRole("button", { name: "Saving..." });
    expect(saving).toBeDisabled();
    expect(screen.getByRole("button", { name: "Cancel" })).toBeDisabled();
    expect(screen.queryByRole("button", { name: "Close" })).not.toBeInTheDocument();

    await user.type(screen.getByLabelText("Vault Address"), "{Enter}");
    await user.keyboard("{Escape}");
    expect(mutateAsync).toHaveBeenCalledTimes(1);
    expect(onCancel).not.toHaveBeenCalled();

    resolve();
    await waitFor(() => expect(onSuccess).toHaveBeenCalledTimes(1));
    expect(toast.success).toHaveBeenCalledTimes(1);
  });

  it("keeps the edits and shows a rejected save inside the form", async () => {
    setup({ values: {} });
    mutateAsync.mockRejectedValueOnce(new ApiError("No auth method", 400, { detail: "No auth method" }));
    const onSuccess = vi.fn();
    const user = userEvent.setup();
    renderModal(onSuccess);

    fireEvent.change(screen.getByLabelText("Vault Address"), { target: { value: "https://new.example.com" } });
    await save(user);

    expect(await screen.findByRole("alert")).toHaveTextContent("No auth method");
    expect(screen.getByLabelText("Vault Address")).toHaveValue("https://new.example.com");
    expect(onSuccess).not.toHaveBeenCalled();
  });

  it("puts a validation error from the server on its field", async () => {
    setup({ values: { vault_addr: "https://server.example.com" } });
    const detail = [{ loc: ["body", "client_cert"], msg: "Certificate not readable" }];
    mutateAsync.mockRejectedValueOnce(new ApiError("invalid", 422, { detail }));
    const user = userEvent.setup();
    renderModal();

    await save(user);

    expect(await screen.findByText("Certificate not readable")).toBeInTheDocument();
    expect(screen.getByLabelText("Client Certificate")).toHaveAttribute("aria-invalid", "true");
  });

  it("does not keep a saved secret in the form", async () => {
    setup({ values: { vault_addr: "https://server.example.com" } });
    const onSuccess = vi.fn();
    const user = userEvent.setup();
    renderModal(onSuccess);

    fireEvent.change(screen.getByLabelText("Client Key"), { target: { value: "/new/key.pem" } });
    await save(user);

    await waitFor(() => expect(onSuccess).toHaveBeenCalledTimes(1));
    expect(screen.getByLabelText("Client Key")).toHaveValue("");
  });
});
