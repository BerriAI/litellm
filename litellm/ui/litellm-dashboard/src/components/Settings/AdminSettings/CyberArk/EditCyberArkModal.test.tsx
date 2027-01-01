import { fireEvent, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { ApiError } from "@/lib/http/client";
import { toast } from "@/lib/toast";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { renderWithProviders } from "../../../../../tests/test-utils";
import EditCyberArkModal from "./EditCyberArkModal";
import type { CyberArkConfig } from "@/app/(dashboard)/hooks/configOverrides/cyberArkApi";
import { useCyberArkConfig } from "@/app/(dashboard)/hooks/configOverrides/useCyberArkConfig";
import { useUpdateCyberArkConfig } from "@/app/(dashboard)/hooks/configOverrides/useUpdateCyberArkConfig";

vi.mock("@/app/(dashboard)/hooks/configOverrides/useCyberArkConfig", () => ({
  useCyberArkConfig: vi.fn(),
}));

vi.mock("@/app/(dashboard)/hooks/configOverrides/useUpdateCyberArkConfig", () => ({
  useUpdateCyberArkConfig: vi.fn(),
}));

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: () => ({ accessToken: "sk-access-token" }),
}));

vi.mock("@/lib/toast", () => ({
  toast: { success: vi.fn() },
}));

const ALL_FIELDS = [
  "cyberark_api_base",
  "cyberark_account",
  "cyberark_username",
  "cyberark_api_key",
  "client_cert",
  "client_key",
  "ssl_verify",
  "refresh_interval",
] as const;

const propertiesFor = (fields: readonly string[]) =>
  Object.fromEntries(fields.map((name) => [name, { description: `${name} description` }]));

const mutateAsync = vi.fn();

const setup = (options?: { values?: CyberArkConfig; fields?: readonly string[] }) => {
  vi.mocked(useCyberArkConfig).mockReturnValue({
    data: {
      field_schema: { properties: propertiesFor(options?.fields ?? ALL_FIELDS) },
      values: options?.values ?? {},
    },
  } as unknown as ReturnType<typeof useCyberArkConfig>);

  vi.mocked(useUpdateCyberArkConfig).mockReturnValue({
    mutateAsync,
  } as unknown as ReturnType<typeof useUpdateCyberArkConfig>);
};

const renderModal = (onSuccess = vi.fn(), onCancel = vi.fn()) =>
  renderWithProviders(<EditCyberArkModal isVisible={true} onCancel={onCancel} onSuccess={onSuccess} />);

const save = async (user: ReturnType<typeof userEvent.setup>) =>
  user.click(screen.getByRole("button", { name: "Save" }));

describe("EditCyberArkModal", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mutateAsync.mockResolvedValue({ status: "success", message: "saved" });
  });

  it("clears untouched non-sensitive fields and omits untouched sensitive fields", async () => {
    setup({
      values: {
        cyberark_api_base: "https://conjur.example.com",
        cyberark_account: "myorg",
        cyberark_api_key: "super-secret-key",
        client_key: "super-secret-pem",
      },
    });
    const user = userEvent.setup();
    renderModal();

    await save(user);

    await waitFor(() => {
      expect(mutateAsync).toHaveBeenCalledTimes(1);
    });
    const expectedPayload = {
      cyberark_api_base: "https://conjur.example.com",
      cyberark_account: "myorg",
      cyberark_username: "",
      client_cert: "",
      ssl_verify: "",
      refresh_interval: "",
    };
    expect(mutateAsync.mock.calls[0][0]).toEqual(expectedPayload);
  });

  it("sends a sensitive field only once it is typed into", async () => {
    setup({ values: { cyberark_api_base: "https://conjur.example.com", cyberark_api_key: "super-secret-key" } });
    const user = userEvent.setup();
    renderModal();

    fireEvent.change(screen.getByLabelText("API Key"), { target: { value: "rotated-key" } });
    await save(user);

    await waitFor(() => {
      expect(mutateAsync).toHaveBeenCalledTimes(1);
    });
    expect(mutateAsync.mock.calls[0][0]).toMatchObject({ cyberark_api_key: "rotated-key" });
  });

  it("never seeds a stored secret into its input", () => {
    setup({ values: { cyberark_api_key: "super-secret-key", client_key: "super-secret-pem" } });
    renderModal();

    expect(screen.getByLabelText("API Key")).toHaveValue("");
    expect(screen.getByLabelText("Client Key")).toHaveValue("");
  });

  it("renders only the fields the schema declares, and sends only those", async () => {
    setup({
      fields: ["cyberark_api_base", "cyberark_api_key"],
      values: { cyberark_api_base: "https://conjur.example.com" },
    });
    const user = userEvent.setup();
    renderModal();

    expect(screen.queryByLabelText("Account")).not.toBeInTheDocument();
    expect(screen.queryByLabelText("Client Key")).not.toBeInTheDocument();

    await save(user);

    await waitFor(() => {
      expect(mutateAsync).toHaveBeenCalledTimes(1);
    });
    expect(mutateAsync.mock.calls[0][0]).toEqual({ cyberark_api_base: "https://conjur.example.com" });
  });

  it("blocks the submit when the server url does not start with http", async () => {
    setup({ values: {} });
    const user = userEvent.setup();
    renderModal();

    fireEvent.change(screen.getByLabelText("Conjur Server URL"), { target: { value: "conjur.example.com" } });
    await save(user);

    expect(await screen.findByText("Must start with http:// or https://")).toBeInTheDocument();
    expect(mutateAsync).not.toHaveBeenCalled();
  });

  it("tells the admin a stored secret is kept when the field is left blank", () => {
    setup({ values: { cyberark_api_key: "super-secret-key" } });
    renderModal();

    expect(screen.getByLabelText("API Key")).toHaveAttribute(
      "placeholder",
      "Leave blank to keep existing (super-secret-key)",
    );
  });

  it("falls back to the schema description when no secret is stored yet", () => {
    setup({ values: {} });
    renderModal();

    expect(screen.getByLabelText("API Key")).toHaveAttribute("placeholder", "cyberark_api_key description");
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

    expect(await screen.findByText("Enter the Conjur server URL")).toBeInTheDocument();
    expect(screen.getByLabelText("Conjur Server URL")).toHaveFocus();
    expect(screen.getByLabelText("Conjur Server URL")).toBeRequired();
    expect(mutateAsync).not.toHaveBeenCalled();
  });

  it("shows the address error on blur and clears it once the value is fixed", async () => {
    setup({ values: {} });
    renderModal();
    const address = screen.getByLabelText("Conjur Server URL");

    fireEvent.change(address, { target: { value: "server.example.com" } });
    expect(screen.queryByText("Must start with http:// or https://")).not.toBeInTheDocument();
    fireEvent.blur(address);
    expect(await screen.findByText("Must start with http:// or https://")).toBeInTheDocument();

    fireEvent.change(address, { target: { value: "https://server.example.com" } });
    await waitFor(() => expect(address).not.toHaveAttribute("aria-invalid"));
  });

  it("sends one request and blocks Save, Cancel, and Escape until it settles", async () => {
    setup({ values: { cyberark_api_base: "https://server.example.com" } });
    const { promise, resolve } = Promise.withResolvers<void>();
    mutateAsync.mockReturnValue(promise);
    const onCancel = vi.fn();
    const onSuccess = vi.fn();
    const user = userEvent.setup();
    renderModal(onSuccess, onCancel);

    await user.type(screen.getByLabelText("Conjur Server URL"), "{Enter}");
    const saving = await screen.findByRole("button", { name: "Saving..." });
    expect(saving).toBeDisabled();
    expect(screen.getByRole("button", { name: "Cancel" })).toBeDisabled();
    expect(screen.queryByRole("button", { name: "Close" })).not.toBeInTheDocument();

    await user.type(screen.getByLabelText("Conjur Server URL"), "{Enter}");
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

    fireEvent.change(screen.getByLabelText("Conjur Server URL"), { target: { value: "https://new.example.com" } });
    await save(user);

    expect(await screen.findByRole("alert")).toHaveTextContent("No auth method");
    expect(screen.getByLabelText("Conjur Server URL")).toHaveValue("https://new.example.com");
    expect(onSuccess).not.toHaveBeenCalled();
  });

  it("puts a validation error from the server on its field", async () => {
    setup({ values: { cyberark_api_base: "https://server.example.com" } });
    const detail = [{ loc: ["body", "client_cert"], msg: "Certificate not readable" }];
    mutateAsync.mockRejectedValueOnce(new ApiError("invalid", 422, { detail }));
    const user = userEvent.setup();
    renderModal();

    await save(user);

    expect(await screen.findByText("Certificate not readable")).toBeInTheDocument();
    expect(screen.getByLabelText("Client Certificate")).toHaveAttribute("aria-invalid", "true");
  });

  it("does not keep a saved secret in the form", async () => {
    setup({ values: { cyberark_api_base: "https://server.example.com" } });
    const onSuccess = vi.fn();
    const user = userEvent.setup();
    renderModal(onSuccess);

    fireEvent.change(screen.getByLabelText("Client Key"), { target: { value: "/new/key.pem" } });
    await save(user);

    await waitFor(() => expect(onSuccess).toHaveBeenCalledTimes(1));
    expect(screen.getByLabelText("Client Key")).toHaveValue("");
  });
});
