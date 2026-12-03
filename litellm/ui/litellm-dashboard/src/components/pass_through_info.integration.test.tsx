import { describe, it, expect, vi, beforeEach } from "vitest";
import type { ComponentProps } from "react";
import userEvent, { PointerEventsCheckLevel } from "@testing-library/user-event";
import { chooseSelectOption, fireEvent, renderWithProviders, screen, waitFor } from "../../tests/test-utils";
import PassThroughInfoView from "./pass_through_info";

const updatePassThroughEndpoint = vi.fn();

vi.mock("./networking", async (importOriginal) => ({
  ...(await importOriginal<typeof import("./networking")>()),
  updatePassThroughEndpoint: (...args: unknown[]) => updatePassThroughEndpoint(...args),
  deletePassThroughEndpointsCall: vi.fn().mockResolvedValue({}),
  getGuardrailsList: vi.fn().mockResolvedValue({ guardrails: [] }),
}));

vi.mock("@/lib/toast", () => ({
  toast: { success: vi.fn(), fromError: vi.fn(), error: vi.fn() },
}));

const setup = () => userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
type User = ReturnType<typeof setup>;

const endpoint = {
  id: "ep-1",
  path: "/bria",
  target: "https://engine.prod.bria-api.com",
  headers: { Authorization: "Bearer abc" },
  include_subpath: true,
  cost_per_request: 2,
  timeout: 600,
  auth: false,
  methods: ["GET"],
};

type EndpointData = ComponentProps<typeof PassThroughInfoView>["endpointData"];

const renderView = (data: EndpointData = endpoint) =>
  renderWithProviders(<PassThroughInfoView endpointData={data} onClose={vi.fn()} accessToken="test-token" isAdmin />);

const openEditForm = async (user: User) => {
  await user.click(screen.getByRole("tab", { name: "Settings" }));
  await user.click(await screen.findByRole("button", { name: "Edit Settings" }));
  await screen.findByLabelText("Target URL");
};

const save = async (user: User) => user.click(screen.getByRole("button", { name: "Save Changes" }));

const lastPayload = () => updatePassThroughEndpoint.mock.calls.at(-1)?.[2] as Record<string, unknown>;

describe("pass_through_info update payload", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    updatePassThroughEndpoint.mockResolvedValue({});
  });

  it("sends exactly the stored settings, once, for an untouched save", async () => {
    const user = setup();
    renderView();
    await openEditForm(user);

    await save(user);

    await waitFor(() => expect(updatePassThroughEndpoint).toHaveBeenCalled());

    expect(updatePassThroughEndpoint).toHaveBeenCalledTimes(1);
    expect(updatePassThroughEndpoint.mock.calls[0][0]).toBe("test-token");
    expect(updatePassThroughEndpoint.mock.calls[0][1]).toBe("ep-1");
    expect(lastPayload()).toStrictEqual({
      path: "/bria",
      target: "https://engine.prod.bria-api.com",
      headers: { Authorization: "Bearer abc" },
      include_subpath: true,
      cost_per_request: 2,
      timeout: 600,
      auth: false,
      methods: ["GET"],
      guardrails: undefined,
      display_name: "",
      show_in_model_hub: false,
    });
  });

  it("sends the edited display name and Model Hub opt-in", async () => {
    const user = setup();
    renderWithProviders(
      <PassThroughInfoView
        endpointData={{ ...endpoint, display_name: "Clinical NER", show_in_model_hub: true }}
        onClose={vi.fn()}
        accessToken="test-token"
        isAdmin
      />,
    );
    await openEditForm(user);
    expect(screen.getByLabelText("Display Name")).toHaveValue("Clinical NER");
    expect(screen.getByRole("switch", { name: "Show on Model Hub" })).toBeChecked();
    fireEvent.change(screen.getByLabelText("Display Name"), { target: { value: " Clinical NER v2 " } });
    await user.click(screen.getByRole("switch", { name: "Show on Model Hub" }));

    await save(user);

    await waitFor(() => expect(updatePassThroughEndpoint).toHaveBeenCalled());
    expect(lastPayload().display_name).toBe("Clinical NER v2");
    expect(lastPayload().show_in_model_hub).toBe(false);
  });

  it("submits numeric fields as numbers, not strings", async () => {
    const user = setup();
    renderView();
    await openEditForm(user);

    await save(user);

    await waitFor(() => expect(updatePassThroughEndpoint).toHaveBeenCalled());
    expect(lastPayload().cost_per_request).toBe(2);
    expect(lastPayload().timeout).toBe(600);
  });

  it("saves an endpoint whose stored timeout is null without a validation error", async () => {
    const user = setup();
    renderView({ ...endpoint, timeout: null });
    await openEditForm(user);

    await save(user);

    await waitFor(() => expect(updatePassThroughEndpoint).toHaveBeenCalled());
    expect(screen.queryByText("Invalid input")).not.toBeInTheDocument();
    expect(lastPayload().timeout).toBeUndefined();
  });

  it("sends timeout null when the stored timeout is cleared", async () => {
    const user = setup();
    renderView();
    await openEditForm(user);

    await user.clear(screen.getByLabelText("Request Timeout (seconds)"));
    await save(user);

    await waitFor(() => expect(updatePassThroughEndpoint).toHaveBeenCalled());
    expect(lastPayload().timeout).toBeNull();
  });

  it("sends cost_per_request 0 when the stored cost is cleared", async () => {
    const user = setup();
    renderView();
    await openEditForm(user);

    await user.clear(screen.getByLabelText("Cost per Request"));
    await save(user);

    await waitFor(() => expect(updatePassThroughEndpoint).toHaveBeenCalled());
    expect(lastPayload().cost_per_request).toBe(0);
  });

  it("keeps the path from the loaded endpoint rather than the form", async () => {
    const user = setup();
    renderView();
    await openEditForm(user);

    await user.clear(screen.getByLabelText("Target URL"));
    await user.type(screen.getByLabelText("Target URL"), "https://new.example.com");
    await save(user);

    await waitFor(() => expect(updatePassThroughEndpoint).toHaveBeenCalled());
    expect(lastPayload().path).toBe("/bria");
    expect(lastPayload().target).toBe("https://new.example.com");
  });

  it("parses the headers textarea from JSON into an object", async () => {
    const user = setup();
    renderView();
    await openEditForm(user);

    await user.clear(screen.getByLabelText("Headers (JSON)"));
    await user.type(screen.getByLabelText("Headers (JSON)"), '{{"x-api-key": "k"}');
    await save(user);

    await waitFor(() => expect(updatePassThroughEndpoint).toHaveBeenCalled());
    expect(lastPayload().headers).toStrictEqual({ "x-api-key": "k" });
  });

  it.each([true, false])("loads auth %s and persists the opposite choice", async (auth) => {
    const user = setup();
    renderView({ ...endpoint, headers: {}, auth });
    await openEditForm(user);

    const toggle = screen.getByRole("switch", { name: "Require LiteLLM authentication" });
    if (auth) {
      expect(toggle).toBeChecked();
    } else {
      expect(toggle).not.toBeChecked();
    }
    await user.click(toggle);
    await save(user);

    await waitFor(() => expect(updatePassThroughEndpoint).toHaveBeenCalledOnce());
    expect(lastPayload()).toMatchObject({ headers: {}, auth: !auth });
    await openEditForm(user);
    const savedToggle = screen.getByRole("switch", { name: "Require LiteLLM authentication" });
    if (auth) {
      expect(savedToggle).not.toBeChecked();
    } else {
      expect(savedToggle).toBeChecked();
    }
  });

  it("leaves methods out when the endpoint has none", async () => {
    const user = setup();
    renderView({ ...endpoint, methods: [] });
    await openEditForm(user);

    await save(user);

    await waitFor(() => expect(updatePassThroughEndpoint).toHaveBeenCalled());
    expect(lastPayload().methods).toBeUndefined();
  });

  it("sends methods null when every stored method is deselected", async () => {
    const user = setup();
    renderView({ ...endpoint, methods: ["GET", "POST"] });
    await openEditForm(user);

    await chooseSelectOption(user, screen.getByLabelText("HTTP Methods (Optional)"), "GET");
    await user.click(screen.getByRole("option", { name: "POST" }));
    await user.keyboard("{Escape}");
    await save(user);

    await waitFor(() => expect(updatePassThroughEndpoint).toHaveBeenCalled());
    expect(lastPayload().methods).toBeNull();
  });

  it("sends guardrails null when every stored guardrail is removed", async () => {
    const user = setup();
    renderView({ ...endpoint, guardrails: { "pii-mask": null } });
    await openEditForm(user);

    await user.click(await screen.findByRole("button", { name: "Clear all" }));
    await save(user);

    await waitFor(() => expect(updatePassThroughEndpoint).toHaveBeenCalled());
    expect(lastPayload().guardrails).toBeNull();
  });

  it("keeps the stored guardrails and methods after a cancelled edit", async () => {
    const user = setup();
    renderView({ ...endpoint, methods: ["GET", "POST"], guardrails: { "pii-mask": null } });
    await openEditForm(user);

    await user.click(await screen.findByRole("button", { name: "Clear all" }));
    await chooseSelectOption(user, screen.getByLabelText("HTTP Methods (Optional)"), "GET");
    await user.click(screen.getByRole("option", { name: "POST" }));
    await user.keyboard("{Escape}");
    await user.click(screen.getByRole("button", { name: "Cancel" }));

    await openEditForm(user);
    await user.clear(screen.getByLabelText("Target URL"));
    await user.type(screen.getByLabelText("Target URL"), "https://new.example.com");
    await save(user);

    await waitFor(() => expect(updatePassThroughEndpoint).toHaveBeenCalled());
    expect(lastPayload().guardrails).toStrictEqual({ "pii-mask": null });
    expect(lastPayload().methods).toStrictEqual(["GET", "POST"]);
  });

  it("rounds cost_per_request to two decimals", async () => {
    const user = setup();
    renderView();
    await openEditForm(user);

    await user.clear(screen.getByLabelText("Cost per Request"));
    await user.type(screen.getByLabelText("Cost per Request"), "1.239");
    await save(user);

    await waitFor(() => expect(updatePassThroughEndpoint).toHaveBeenCalled());
    expect(lastPayload().cost_per_request).toBe(1.24);
  });

  it("does not send when the target is cleared", async () => {
    const user = setup();
    renderView();
    await openEditForm(user);

    await user.clear(screen.getByLabelText("Target URL"));
    await save(user);

    expect(await screen.findByText("Please input a target URL")).toBeInTheDocument();
    expect(updatePassThroughEndpoint).not.toHaveBeenCalled();
  });

  it("submits when Enter is pressed in the target field", async () => {
    const user = setup();
    renderView();
    await openEditForm(user);

    await user.type(screen.getByLabelText("Target URL"), "{Enter}");

    await waitFor(() => expect(updatePassThroughEndpoint).toHaveBeenCalled());
    expect(updatePassThroughEndpoint).toHaveBeenCalledTimes(1);
  });
});
