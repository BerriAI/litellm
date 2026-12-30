import { describe, it, expect, vi, beforeEach } from "vitest";
import userEvent, { PointerEventsCheckLevel } from "@testing-library/user-event";
import { chooseSelectOption, fireEvent, renderWithProviders, screen, waitFor } from "../../tests/test-utils";
import { ApiError } from "@/lib/http/client";
import AddPassThroughEndpoint from "./AddPassThroughEndpoint";

const apiPost = vi.fn();

vi.mock("./networking", async (importOriginal) => {
  const actual = await importOriginal<typeof import("./networking")>();
  return {
    ...actual,
    apiClient: {
      ...actual.apiClient,
      post: (...args: unknown[]) => apiPost(...args),
    },
    getGuardrailsList: vi.fn().mockResolvedValue({ guardrails: [] }),
  };
});

vi.mock("@/lib/toast", () => ({
  toast: { success: vi.fn(), fromError: vi.fn(), error: vi.fn() },
}));

const setup = () => userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });

type User = ReturnType<typeof setup>;

const renderForm = () =>
  renderWithProviders(
    <AddPassThroughEndpoint accessToken="test-token" passThroughItems={[]} setPassThroughItems={vi.fn()} />,
  );

const openModal = async (user: User) => {
  await user.click(screen.getByRole("button", { name: "+ Add Pass-Through Endpoint" }));
  await screen.findByText("Route Configuration");
};

interface RequiredFieldValues {
  path?: string;
  target?: string;
  headerName?: string;
  headerValue?: string;
}

const fillRequiredFields = async (user: User, values: RequiredFieldValues = {}) => {
  const {
    path = "bria",
    target = "https://example.com",
    headerName = "Authorization",
    headerValue = "Bearer abc",
  } = values;

  fireEvent.change(screen.getByPlaceholderText("bria"), { target: { value: path } });
  fireEvent.change(screen.getByPlaceholderText("https://engine.prod.bria-api.com"), {
    target: { value: target },
  });
  await user.click(screen.getByRole("button", { name: /add header/i }));
  fireEvent.change(screen.getByPlaceholderText("Header Name"), { target: { value: headerName } });
  fireEvent.change(screen.getByPlaceholderText("Header Value"), { target: { value: headerValue } });
};

const addQueryParam = async (user: User, name: string, value: string) => {
  await user.click(screen.getByRole("button", { name: /add query parameter/i }));
  fireEvent.change(screen.getByPlaceholderText("Parameter Name (e.g., version)"), { target: { value: name } });
  fireEvent.change(screen.getByPlaceholderText("Parameter Value (e.g., v1)"), { target: { value } });
};

const submit = async (user: User) => user.click(screen.getByRole("button", { name: "Add Pass-Through Endpoint" }));

const lastPayload = () =>
  (apiPost.mock.calls.at(-1)?.[1] as { body?: Record<string, unknown> } | undefined)?.body as Record<string, unknown>;

const reopenedFields: RequiredFieldValues = {
  path: "adobe",
  target: "https://adobe.example.com",
  headerName: "x-api-key",
  headerValue: "second-secret",
};

const reopenedPayload = {
  path: "/adobe",
  target: "https://adobe.example.com",
  headers: { "x-api-key": "second-secret" },
  include_subpath: true,
  methods: undefined,
  default_query_params: undefined,
  auth: true,
  timeout: undefined,
  cost_per_request: undefined,
  display_name: undefined,
  show_in_model_hub: false,
};

describe("AddPassThroughEndpoint submit payload", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    apiPost.mockResolvedValue({ endpoints: [{ id: "generated-id", path: "/bria" }] });
  });

  it("sends the configured headers and numeric fields once", async () => {
    const user = setup();
    renderForm();
    await openModal(user);
    await fillRequiredFields(user);
    fireEvent.change(screen.getByPlaceholderText("600"), { target: { value: "900" } });
    fireEvent.change(screen.getByPlaceholderText("2.0000"), { target: { value: "1.5" } });

    await submit(user);

    await waitFor(() => expect(apiPost).toHaveBeenCalled());

    expect(apiPost).toHaveBeenCalledTimes(1);
    expect(apiPost.mock.calls[0][0]).toBe("/config/pass_through_endpoint");
    expect((apiPost.mock.calls[0][1] as { accessToken?: string }).accessToken).toBe("test-token");
    expect(lastPayload()).toStrictEqual({
      path: "/bria",
      target: "https://example.com",
      headers: { Authorization: "Bearer abc" },
      include_subpath: true,
      methods: undefined,
      default_query_params: undefined,
      auth: true,
      timeout: "900",
      cost_per_request: "1.5",
      display_name: undefined,
      show_in_model_hub: false,
    });
  });

  it("sends the display name and the Model Hub opt-in when they are set", async () => {
    const user = setup();
    renderForm();
    await openModal(user);
    await fillRequiredFields(user);
    fireEvent.change(screen.getByPlaceholderText("Clinical NER"), { target: { value: "Clinical NER" } });
    await user.click(screen.getByRole("switch", { name: "Show on Model Hub" }));

    await submit(user);

    await waitFor(() => expect(apiPost).toHaveBeenCalled());
    expect(lastPayload().display_name).toBe("Clinical NER");
    expect(lastPayload().show_in_model_hub).toBe(true);
  });

  it("submits numeric fields as strings, not numbers", async () => {
    const user = setup();
    renderForm();
    await openModal(user);
    await fillRequiredFields(user);
    fireEvent.change(screen.getByPlaceholderText("600"), { target: { value: "900" } });
    fireEvent.change(screen.getByPlaceholderText("2.0000"), { target: { value: "1.5" } });

    await submit(user);

    await waitFor(() => expect(apiPost).toHaveBeenCalled());
    expect(lastPayload().timeout).toBe("900");
    expect(lastPayload().cost_per_request).toBe("1.5");
  });

  it("prefixes the path with a slash when the user omits it", async () => {
    const user = setup();
    renderForm();
    await openModal(user);
    await fillRequiredFields(user);

    await submit(user);

    await waitFor(() => expect(apiPost).toHaveBeenCalled());
    expect(lastPayload().path).toBe("/bria");
  });

  it("includes selected HTTP methods as an array", async () => {
    const user = setup();
    renderForm();
    await openModal(user);
    await fillRequiredFields(user);

    await chooseSelectOption(user, screen.getByLabelText(/HTTP Methods/), "POST");

    await submit(user);

    await waitFor(() => expect(apiPost).toHaveBeenCalled());
    expect(lastPayload().methods).toStrictEqual(["POST"]);
  });

  it("creates an authenticated endpoint without adding headers", async () => {
    const user = setup();
    renderForm();
    await openModal(user);
    fireEvent.change(screen.getByPlaceholderText("bria"), { target: { value: "example" } });
    fireEvent.change(screen.getByPlaceholderText("https://engine.prod.bria-api.com"), {
      target: { value: "https://example.com" },
    });

    expect(screen.getByRole("switch", { name: "Require LiteLLM authentication" })).toBeChecked();
    await submit(user);

    await waitFor(() => expect(apiPost).toHaveBeenCalledOnce());
    expect(lastPayload()).toMatchObject({ path: "/example", headers: {}, auth: true });
  });

  it("saves authentication off with all headers removed and resets it on reopening", async () => {
    const user = setup();
    renderForm();
    await openModal(user);
    await fillRequiredFields(user);
    await user.click(screen.getByRole("button", { name: "Remove header 1" }));
    await user.click(screen.getByRole("switch", { name: "Require LiteLLM authentication" }));

    await submit(user);

    await waitFor(() => expect(apiPost).toHaveBeenCalledOnce());
    expect(lastPayload()).toMatchObject({ headers: {}, auth: false });
    await openModal(user);
    expect(screen.getByRole("switch", { name: "Require LiteLLM authentication" })).toBeChecked();
    expect(screen.queryByPlaceholderText("Header Name")).not.toBeInTheDocument();
  });

  it("drops include_subpath to false when the toggle is switched off", async () => {
    const user = setup();
    renderForm();
    await openModal(user);
    await fillRequiredFields(user);

    await user.click(screen.getAllByRole("switch")[0]);

    await submit(user);

    await waitFor(() => expect(apiPost).toHaveBeenCalled());
    expect(lastPayload().include_subpath).toBe(false);
  });

  it("does not submit when required fields are missing and focuses the first invalid field", async () => {
    const user = setup();
    renderForm();
    await openModal(user);

    const pathInput = screen.getByPlaceholderText("bria");
    const targetInput = screen.getByPlaceholderText("https://engine.prod.bria-api.com");
    expect(pathInput).toHaveAttribute("aria-required", "true");
    expect(targetInput).toHaveAttribute("aria-required", "true");

    await submit(user);

    expect(await screen.findByText("Path is required")).toBeInTheDocument();
    expect(screen.getByText("Target URL is required")).toBeInTheDocument();
    expect(pathInput).toHaveAttribute("aria-invalid", "true");
    expect(pathInput).toHaveFocus();
    expect(apiPost).not.toHaveBeenCalled();
  });

  it("validates onTouched after blur and clears the error as soon as the user fixes it", async () => {
    const user = setup();
    renderForm();
    await openModal(user);

    const targetInput = screen.getByPlaceholderText("https://engine.prod.bria-api.com");
    fireEvent.change(targetInput, { target: { value: "not-a-url" } });
    expect(screen.queryByText(/valid URL/i)).not.toBeInTheDocument();

    fireEvent.blur(targetInput);
    expect(await screen.findByText(/valid URL/i)).toBeInTheDocument();

    fireEvent.change(targetInput, { target: { value: "https://example.com" } });
    await waitFor(() => expect(screen.queryByText(/valid URL/i)).not.toBeInTheDocument());
  });

  it("does not submit when the target is not a valid URL", async () => {
    const user = setup();
    renderForm();
    await openModal(user);
    await fillRequiredFields(user);

    await user.clear(screen.getByPlaceholderText("https://engine.prod.bria-api.com"));
    fireEvent.change(screen.getByPlaceholderText("https://engine.prod.bria-api.com"), {
      target: { value: "not a url" },
    });

    await submit(user);

    expect(await screen.findByText(/Enter a valid URL/i)).toBeInTheDocument();
    expect(apiPost).not.toHaveBeenCalled();
  });

  it("submits when Enter is pressed in the path field", async () => {
    const user = setup();
    renderForm();
    await openModal(user);
    await fillRequiredFields(user);

    await user.type(screen.getByPlaceholderText("bria"), "{Enter}");

    await waitFor(() => expect(apiPost).toHaveBeenCalled());
    expect(apiPost).toHaveBeenCalledTimes(1);
    expect(lastPayload().path).toBe("/bria");
  });

  it("locks submit while a request is in flight and prevents duplicate submissions", async () => {
    let resolveRequest!: (value: unknown) => void;
    apiPost.mockImplementation(
      () =>
        new Promise((resolve) => {
          resolveRequest = resolve;
        }),
    );

    const user = setup();
    renderForm();
    await openModal(user);
    await fillRequiredFields(user);

    const pathInput = screen.getByPlaceholderText("bria");
    fireEvent.submit(pathInput);
    fireEvent.submit(pathInput);

    await waitFor(() => expect(apiPost).toHaveBeenCalledTimes(1));
    expect(screen.getByRole("button", { name: "Creating..." })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Creating..." })).toHaveAttribute("aria-busy", "true");

    resolveRequest({ endpoints: [{ id: "generated-id", path: "/bria" }] });
    await waitFor(() => expect(screen.queryByText("Route Configuration")).not.toBeInTheDocument());
    expect(apiPost).toHaveBeenCalledTimes(1);
  });

  it("maps 422 field errors from the server onto the matching input without clearing values", async () => {
    apiPost.mockRejectedValueOnce(
      new ApiError("validation failed", 422, {
        detail: [{ loc: ["body", "target"], msg: "Target host is not allowed" }],
      }),
    );

    const user = setup();
    renderForm();
    await openModal(user);
    await fillRequiredFields(user);

    await submit(user);

    expect(await screen.findByText("Target host is not allowed")).toBeInTheDocument();
    const targetInput = screen.getByPlaceholderText("https://engine.prod.bria-api.com");
    expect(targetInput).toHaveAttribute("aria-invalid", "true");
    expect(targetInput).toHaveValue("https://example.com");
    expect(screen.getByPlaceholderText("bria")).toHaveValue("/bria");
  });

  it("shows unmapped 500 server errors in an in-form alert while keeping user inputs intact", async () => {
    apiPost.mockRejectedValueOnce(
      new ApiError("Database connection timed out", 500, {
        detail: { error: "Database connection timed out" },
      }),
    );

    const user = setup();
    renderForm();
    await openModal(user);
    await fillRequiredFields(user);

    await submit(user);

    expect(await screen.findByText("Database connection timed out")).toBeInTheDocument();
    expect(screen.getByPlaceholderText("bria")).toHaveValue("/bria");
    expect(screen.getByPlaceholderText("https://engine.prod.bria-api.com")).toHaveValue("https://example.com");
  });

  it("does not submit when Cancel is clicked", async () => {
    const user = setup();
    renderForm();
    await openModal(user);
    await fillRequiredFields(user);

    await user.click(screen.getByRole("button", { name: "Cancel" }));

    expect(apiPost).not.toHaveBeenCalled();
  });

  it("leaves no header or query parameter rows behind when the modal is cancelled and reopened", async () => {
    const user = setup();
    renderForm();
    await openModal(user);
    await fillRequiredFields(user);
    await addQueryParam(user, "version", "v1");

    await user.click(screen.getByRole("button", { name: "Cancel" }));
    await openModal(user);

    expect(screen.queryByPlaceholderText("Header Name")).not.toBeInTheDocument();
    expect(screen.queryByPlaceholderText("Parameter Name (e.g., version)")).not.toBeInTheDocument();
  });

  it("submits the reopened endpoint instead of rejecting it as missing headers", async () => {
    const user = setup();
    renderForm();
    await openModal(user);
    await fillRequiredFields(user);

    await user.click(screen.getByRole("button", { name: "Cancel" }));
    await openModal(user);
    await fillRequiredFields(user, reopenedFields);

    await submit(user);

    await waitFor(() => expect(apiPost).toHaveBeenCalled());
    expect(screen.queryByText("Please configure the headers")).not.toBeInTheDocument();
    expect(lastPayload()).toStrictEqual(reopenedPayload);
  });

  it("ignores stale server errors from an in-flight submit after the modal is cancelled and reopened", async () => {
    let rejectPost!: (error: unknown) => void;
    apiPost.mockImplementationOnce(
      () =>
        new Promise((_, reject) => {
          rejectPost = reject;
        }),
    );

    const user = setup();
    renderForm();
    await openModal(user);
    await fillRequiredFields(user);

    await submit(user);
    await waitFor(() => expect(apiPost).toHaveBeenCalledTimes(1));

    await user.click(screen.getByRole("button", { name: "Cancel" }));
    await openModal(user);
    fireEvent.change(screen.getByPlaceholderText("bria"), { target: { value: "fresh" } });

    rejectPost(
      new ApiError("Validation error", 422, {
        detail: [{ loc: ["body", "target"], msg: "Stale target error" }],
      }),
    );

    await waitFor(() => expect(screen.getByRole("button", { name: "Add Pass-Through Endpoint" })).toBeEnabled());
    expect(screen.queryByText("Stale target error")).not.toBeInTheDocument();
    expect(screen.getByPlaceholderText("bria")).toHaveValue("/fresh");
  });
});
