import { describe, it, expect, vi, beforeEach } from "vitest";
import { fireEvent, renderWithProviders, screen, testQueryClient, waitFor } from "../../../tests/test-utils";
import userEvent from "@testing-library/user-event";
import RouterSettings from "./index";

const findStrategySelect = () => screen.findByRole("combobox");

vi.mock("@/components/networking", () => ({
  apiClient: {
    get: vi.fn(),
    post: vi.fn(),
  },
}));

import { apiClient } from "@/components/networking";

const mockCallbacksResponse = {
  router_settings: {
    routing_strategy: "simple-shuffle",
    num_retries: 3,
    timeout: 30,
  },
};

const mockRouterSettingsResponse = {
  fields: [
    {
      field_name: "routing_strategy",
      ui_field_name: "Routing Strategy",
      field_description: "How requests are distributed",
      options: ["simple-shuffle", "latency-based-routing"],
      link: null,
    },
    {
      field_name: "enable_tag_filtering",
      ui_field_name: "Tag Filtering",
      field_description: "Route by tag",
      field_value: false,
      link: null,
    },
  ],
  routing_strategy_descriptions: {
    "simple-shuffle": "Randomly pick a deployment",
    "latency-based-routing": "Pick the lowest-latency deployment",
  },
};

const defaultProps = {
  accessToken: "test-token",
  userRole: "Admin",
  userID: "user-1",
};

function setupDefaultApiMocks(overrides?: {
  callbacks?: unknown;
  routerSettings?: unknown;
  routerSettingsError?: Error;
}) {
  vi.mocked(apiClient.get).mockImplementation(async (path: string) => {
    if (path === "/get/config/callbacks") {
      return overrides?.callbacks ?? mockCallbacksResponse;
    }
    if (path === "/router/settings") {
      if (overrides?.routerSettingsError) {
        throw overrides.routerSettingsError;
      }
      return overrides?.routerSettings ?? mockRouterSettingsResponse;
    }
    throw new Error(`Unexpected GET ${path}`);
  });
  vi.mocked(apiClient.post).mockResolvedValue({});
}

describe("RouterSettings", () => {
  beforeEach(() => {
    testQueryClient.clear();
    vi.clearAllMocks();
    setupDefaultApiMocks();
  });

  it("should render nothing when accessToken is null", () => {
    const { container } = renderWithProviders(<RouterSettings {...defaultProps} accessToken={null} />);
    expect(container).toBeEmptyDOMElement();
  });

  it("should render the Save Changes and Reset buttons when authenticated", () => {
    renderWithProviders(<RouterSettings {...defaultProps} />);
    expect(screen.getByRole("button", { name: /save changes/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /reset/i })).toBeInTheDocument();
  });

  it("should fetch callbacks and router settings on mount", async () => {
    renderWithProviders(<RouterSettings {...defaultProps} />);

    await waitFor(() => {
      expect(apiClient.get).toHaveBeenCalledWith("/get/config/callbacks", { accessToken: "test-token" });
    });
    expect(apiClient.get).toHaveBeenCalledWith("/router/settings", { accessToken: "test-token" });
  });

  it("should not fetch data when any required prop is missing", () => {
    renderWithProviders(<RouterSettings {...defaultProps} userRole={null} />);
    expect(apiClient.get).not.toHaveBeenCalled();
  });

  it("should render routing strategies loaded from the API", async () => {
    const user = userEvent.setup();
    renderWithProviders(<RouterSettings {...defaultProps} />);

    await user.click(await findStrategySelect());

    expect(await screen.findByRole("option", { name: /simple-shuffle/ })).toBeInTheDocument();
    expect(screen.getByRole("option", { name: /latency-based-routing/ })).toBeInTheDocument();
  });

  it("should post updated settings on Save Changes and show inline Saved confirmation", async () => {
    const user = userEvent.setup();
    renderWithProviders(<RouterSettings {...defaultProps} />);

    await findStrategySelect();

    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => {
      expect(apiClient.post).toHaveBeenCalledWith("/config/update", {
        accessToken: "test-token",
        body: expect.objectContaining({
          router_settings: expect.objectContaining({
            routing_strategy: "simple-shuffle",
          }),
        }),
      });
    });

    expect(await screen.findByRole("status")).toHaveTextContent(/saved/i);
  });

  it("should lock submit while saving so rapid double-clicks only send one request", async () => {
    const user = userEvent.setup();
    let resolvePost!: (value: unknown) => void;
    vi.mocked(apiClient.post).mockImplementation(
      () =>
        new Promise((resolve) => {
          resolvePost = resolve;
        }),
    );

    renderWithProviders(<RouterSettings {...defaultProps} />);
    await findStrategySelect();

    const saveButton = screen.getByRole("button", { name: /save changes/i });
    await user.click(saveButton);
    await user.click(saveButton);

    expect(apiClient.post).toHaveBeenCalledTimes(1);
    expect(saveButton).toBeDisabled();
    expect(saveButton).toHaveAttribute("aria-busy", "true");

    resolvePost({});
    expect(await screen.findByRole("status")).toHaveTextContent(/saved/i);
  });

  it("should send the edited input value, not the loaded one, on Save Changes", async () => {
    const user = userEvent.setup();
    renderWithProviders(<RouterSettings {...defaultProps} />);

    await findStrategySelect();

    const numRetries = await screen.findByRole("textbox", { name: /num_retries/i });
    fireEvent.change(numRetries, { target: { value: "42" } });

    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() =>
      expect(apiClient.post).toHaveBeenCalledWith("/config/update", {
        accessToken: "test-token",
        body: expect.objectContaining({
          router_settings: expect.objectContaining({ num_retries: 42 }),
        }),
      }),
    );
  });

  it("should show inline client validation error on invalid number, focus first invalid field, and block submit", async () => {
    const user = userEvent.setup();
    renderWithProviders(<RouterSettings {...defaultProps} />);

    await findStrategySelect();

    const numRetries = await screen.findByRole("textbox", { name: /num_retries/i });
    fireEvent.change(numRetries, { target: { value: "not-a-number" } });
    fireEvent.blur(numRetries);

    expect(await screen.findByRole("alert")).toBeInTheDocument();
    expect(numRetries).toHaveAttribute("aria-invalid", "true");

    await user.click(screen.getByRole("button", { name: /save changes/i }));

    expect(apiClient.post).not.toHaveBeenCalled();
    expect(numRetries).toHaveFocus();
  });

  it("keeps Save Changes disabled when the router settings source cannot be loaded", async () => {
    const user = userEvent.setup();
    setupDefaultApiMocks({ routerSettingsError: new Error("500 Internal Server Error") });
    renderWithProviders(<RouterSettings {...defaultProps} />);

    const save = await screen.findByRole("button", { name: /save changes/i });
    expect(save).toBeDisabled();
    expect(save).toHaveAttribute("title", expect.stringContaining("config.yaml"));
    await user.click(save);
    expect(apiClient.post).not.toHaveBeenCalled();
  });

  it("should leave config.yaml owned keys out of the save payload and still send edited ones", async () => {
    const user = userEvent.setup();
    setupDefaultApiMocks({
      routerSettings: {
        ...mockRouterSettingsResponse,
        source: { num_retries: "config", timeout: "db" },
      },
    });
    renderWithProviders(<RouterSettings {...defaultProps} />);

    await findStrategySelect();

    expect(await screen.findByRole("textbox", { name: /num_retries/i })).toBeDisabled();
    const timeout = screen.getByRole("textbox", { name: /timeout/i });
    fireEvent.change(timeout, { target: { value: "42" } });

    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(apiClient.post).toHaveBeenCalledTimes(1));
    const [, options] = vi.mocked(apiClient.post).mock.calls[0];
    const body = (options as { body: { router_settings: Record<string, unknown> } }).body;
    expect(body.router_settings).toEqual(expect.objectContaining({ timeout: 42 }));
    expect(body.router_settings).not.toHaveProperty("num_retries");
  });

  it("should not render or save routing_groups (owned by the Routing Groups tab)", async () => {
    const user = userEvent.setup();
    setupDefaultApiMocks({
      callbacks: {
        router_settings: {
          routing_strategy: "simple-shuffle",
          num_retries: 3,
          routing_groups: [{ group_name: "g1", models: ["gpt-4"], routing_strategy: "simple-shuffle" }],
        },
      },
    });
    renderWithProviders(<RouterSettings {...defaultProps} />);

    await findStrategySelect();
    expect(document.querySelector('input[name="routing_groups"]')).toBeNull();

    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() =>
      expect(apiClient.post).toHaveBeenCalledWith("/config/update", {
        accessToken: "test-token",
        body: {
          router_settings: expect.not.objectContaining({ routing_groups: expect.anything() }),
        },
      }),
    );
  });

  it("should show a FormErrorAlert and preserve input values when saving fails", async () => {
    const user = userEvent.setup();
    vi.mocked(apiClient.post).mockRejectedValue(new Error("Invalid router configuration"));
    renderWithProviders(<RouterSettings {...defaultProps} />);

    await findStrategySelect();
    const timeout = await screen.findByRole("textbox", { name: /timeout/i });
    fireEvent.change(timeout, { target: { value: "99" } });

    await user.click(screen.getByRole("button", { name: /save changes/i }));

    expect(await screen.findByRole("alert")).toHaveTextContent(/invalid router configuration/i);
    expect(screen.queryByRole("status")).not.toBeInTheDocument();
    expect(timeout).toHaveValue("99");
  });
});
