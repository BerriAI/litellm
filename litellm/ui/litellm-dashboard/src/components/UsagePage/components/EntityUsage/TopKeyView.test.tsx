import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { fireEvent, screen, waitFor } from "@testing-library/react";
import { renderWithProviders as render } from "../../../../../tests/test-utils";
import { parseAsString, useQueryStates } from "nuqs";
import type { UrlUpdateEvent } from "nuqs/adapters/testing";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { KeyResponse } from "../../../key_team_helpers/key_list";
import * as transformKeyInfo from "../../../key_team_helpers/transform_key_info";
import * as networking from "../../../networking";
import TopKeyView from "./TopKeyView";

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  __esModule: true,
  default: vi.fn(),
}));

vi.mock("../../../networking", () => ({
  keyInfoV1Call: vi.fn(),
}));

vi.mock("../../../key_team_helpers/transform_key_info", () => ({
  transformKeyInfo: vi.fn(),
}));

vi.mock("../../../templates/key_info_view", () => ({
  default: function KeyInfoViewMock({ keyId, onClose }: { keyId: string; onClose: () => void }) {
    const [, setActivity] = useQueryStates({
      detail_tab: parseAsString,
      activity_from: parseAsString,
      activity_to: parseAsString,
    });
    return (
      <div data-testid="key-info-view">
        <div>Key Info View for {keyId}</div>
        <button
          onClick={() =>
            void setActivity({ detail_tab: "activity", activity_from: "2026-11-01", activity_to: "2026-11-02" })
          }
        >
          Select activity
        </button>
        <button onClick={onClose}>Close</button>
      </div>
    );
  },
}));

const chartBars = (container: HTMLElement) => Array.from(container.querySelectorAll("path.recharts-rectangle"));

describe("TopKeyView", () => {
  const mockUseAuthorized = vi.mocked(useAuthorized);
  const mockKeyInfoV1Call = vi.mocked(networking.keyInfoV1Call);
  const mockTransformKeyInfo = vi.mocked(transformKeyInfo.transformKeyInfo);

  const mockAuth = {
    token: "mock-token",
    accessToken: "test-token",
    userId: "user-1",
    userEmail: "user@example.com",
    userRole: "admin",
    premiumUser: true,
    disabledPersonalKeyCreation: false,
    showSSOBanner: false,
  };

  const mockSetTopKeysLimit = vi.fn();

  const baseProps = {
    topKeys: [],
    teams: null,
    showTags: false,
    topKeysLimit: 5,
    setTopKeysLimit: mockSetTopKeysLimit,
  };

  beforeEach(() => {
    mockUseAuthorized.mockReturnValue(mockAuth);
    mockSetTopKeysLimit.mockClear();
    mockKeyInfoV1Call.mockClear();
    mockTransformKeyInfo.mockClear();
  });

  it("should render", () => {
    render(<TopKeyView {...baseProps} />);
    expect(screen.getByRole("radio", { name: "Table View" })).toBeInTheDocument();
  });

  it("should display table view toggle", () => {
    render(<TopKeyView {...baseProps} />);
    expect(screen.getByRole("radio", { name: "Table View" })).toBeInTheDocument();
  });

  it("should display chart view toggle", () => {
    render(<TopKeyView {...baseProps} />);
    expect(screen.getByRole("radio", { name: "Chart View" })).toBeInTheDocument();
  });

  it("should display base table column headers", () => {
    render(<TopKeyView {...baseProps} />);
    expect(screen.getByText("Key ID")).toBeInTheDocument();
    expect(screen.getByText("Key Alias")).toBeInTheDocument();
    expect(screen.getByText("Spend (USD)")).toBeInTheDocument();
  });

  it("should display Tags column when showTags is true", () => {
    render(<TopKeyView {...baseProps} showTags={true} />);
    expect(screen.getByText("Tags")).toBeInTheDocument();
  });

  it("should not display Tags column when showTags is false", () => {
    render(<TopKeyView {...baseProps} showTags={false} />);
    expect(screen.queryByText("Tags")).not.toBeInTheDocument();
  });

  it("should display key information in table view", () => {
    render(
      <TopKeyView
        {...baseProps}
        topKeys={[
          {
            api_key: "key-123",
            key_alias: "Test Key",
            user: null,
            spend: 100,
            tags: [
              { tag: "tag-1", usage: 50 },
              { tag: "tag-2", usage: 30 },
            ],
          },
        ]}
        showTags={true}
      />,
    );
    expect(screen.getByText("Test Key")).toBeInTheDocument();
    expect(screen.getByText(/tag-1/)).toBeInTheDocument();
    expect(screen.getByText(/tag-2/)).toBeInTheDocument();
    expect(screen.getByText("$100.00")).toBeInTheDocument();
  });

  it("should render User column only when a row has user attribution", () => {
    const { rerender } = render(
      <TopKeyView
        {...baseProps}
        topKeys={[
          {
            api_key: "key-123",
            key_alias: "Key without user",
            user: null,
            spend: 100,
          },
        ]}
      />,
    );

    expect(screen.queryByText("User")).not.toBeInTheDocument();

    rerender(
      <TopKeyView
        {...baseProps}
        topKeys={[
          {
            api_key: "key-123",
            key_alias: "",
            user: "alice@example.com",
            spend: 100,
          },
        ]}
      />,
    );

    expect(screen.getByText("User")).toBeInTheDocument();
    expect(screen.getByText("alice@example.com")).toBeInTheDocument();
  });

  it("should render a user ID in the User column", () => {
    render(
      <TopKeyView
        {...baseProps}
        topKeys={[
          {
            api_key: "key-123",
            key_alias: "Key with user ID",
            user: "user-123",
            spend: 100,
          },
        ]}
      />,
    );

    expect(screen.getByText("User")).toBeInTheDocument();
    expect(screen.getByText("user-123")).toBeInTheDocument();
  });

  it("should switch to chart view when chart view button is clicked", async () => {
    const user = userEvent.setup();
    render(<TopKeyView {...baseProps} />);

    const chartViewButton = screen.getByRole("radio", { name: "Chart View" });
    await user.click(chartViewButton);

    expect(chartViewButton).toBeChecked();
  });

  it("renders brand-blue bars with truncated aliases in chart view and opens the key info modal on bar click", async () => {
    const mockKeyInfo = { key: "info" };
    const mockTransformedData = { transformed: "data" } as unknown as KeyResponse;
    mockKeyInfoV1Call.mockResolvedValue(mockKeyInfo);
    mockTransformKeyInfo.mockReturnValue(mockTransformedData);

    const user = userEvent.setup();
    const { container } = render(
      <TopKeyView
        {...baseProps}
        topKeys={[
          {
            api_key: "key-123",
            key_alias: "A Very Long Key Alias",
            user: null,
            spend: 100,
          },
        ]}
      />,
    );

    await user.click(screen.getByRole("radio", { name: "Chart View" }));

    const bars = chartBars(container);
    expect(bars).toHaveLength(1);
    expect(bars[0]).toHaveAttribute("fill", "#2b3fd6");
    expect(screen.getAllByText("A Very Lon...").length).toBeGreaterThan(0);

    fireEvent.click(bars[0]);

    await waitFor(() => {
      expect(mockKeyInfoV1Call).toHaveBeenCalledWith("test-token", "key-123");
    });

    await waitFor(() => {
      expect(screen.getByTestId("key-info-view")).toBeInTheDocument();
    });
    expect(screen.getByText("Key Info View for key-123")).toBeInTheDocument();
  });

  it("should switch to table view when table view button is clicked", async () => {
    const user = userEvent.setup();
    render(<TopKeyView {...baseProps} />);

    const chartViewButton = screen.getByRole("radio", { name: "Chart View" });
    const tableViewButton = screen.getByRole("radio", { name: "Table View" });

    await user.click(chartViewButton);
    await user.click(tableViewButton);

    expect(tableViewButton).toBeChecked();
  });

  it("should call setTopKeysLimit when limit is changed via the segmented control", async () => {
    const user = userEvent.setup();
    render(<TopKeyView {...baseProps} />);

    await user.click(screen.getByRole("radio", { name: "10" }));

    expect(mockSetTopKeysLimit).toHaveBeenCalledWith(10);
  });

  it("should display truncated key ID in table", () => {
    render(
      <TopKeyView
        {...baseProps}
        topKeys={[
          {
            api_key: "sk-9876543210fedcba",
            key_alias: "Test Key",
            user: null,
            spend: 100,
          },
        ]}
      />,
    );
    const keyId = screen.getByText("sk-9876543210fedcba");
    expect(keyId).toBeInTheDocument();
    expect(keyId).toHaveClass("truncate");
  });

  it("should display dash for missing key alias", () => {
    render(
      <TopKeyView
        {...baseProps}
        topKeys={[
          {
            api_key: "key-123",
            key_alias: "",
            user: null,
            spend: 100,
          },
        ]}
      />,
    );
    expect(screen.getAllByText("-")).toHaveLength(1);
  });

  it("should format spend values with two decimal places", () => {
    render(
      <TopKeyView
        {...baseProps}
        topKeys={[
          {
            api_key: "key-123",
            key_alias: "Test Key",
            user: null,
            spend: 123.456,
          },
        ]}
      />,
    );
    expect(screen.getByText("$123.46")).toBeInTheDocument();
  });

  it("should display sub-cent spend as < $0.01", () => {
    render(
      <TopKeyView
        {...baseProps}
        topKeys={[
          {
            api_key: "key-123",
            key_alias: "Test Key",
            user: null,
            spend: 0.004,
          },
        ]}
      />,
    );
    expect(screen.getByText("< $0.01")).toBeInTheDocument();
  });

  it("should display zero spend as a dash", () => {
    render(
      <TopKeyView
        {...baseProps}
        topKeys={[
          {
            api_key: "key-123",
            key_alias: "Test Key",
            user: null,
            spend: 0,
          },
        ]}
      />,
    );
    expect(screen.getAllByText("-")).toHaveLength(1);
    expect(screen.queryByText("$0.00")).not.toBeInTheDocument();
  });

  it("should display dash for empty tags", () => {
    render(
      <TopKeyView
        {...baseProps}
        topKeys={[
          {
            api_key: "key-123",
            key_alias: "Test Key",
            user: null,
            spend: 100,
            tags: [],
          },
        ]}
        showTags={true}
      />,
    );
    expect(screen.getAllByText("-").length).toBeGreaterThan(0);
  });

  it("should display dash for missing tags", () => {
    render(
      <TopKeyView
        {...baseProps}
        topKeys={[
          {
            api_key: "key-123",
            key_alias: "Test Key",
            user: null,
            spend: 100,
          },
        ]}
        showTags={true}
      />,
    );
    expect(screen.getAllByText("-").length).toBeGreaterThan(0);
  });

  it("should display first two tags by default and show expand button", () => {
    render(
      <TopKeyView
        {...baseProps}
        topKeys={[
          {
            api_key: "key-123",
            key_alias: "Test Key",
            user: null,
            spend: 100,
            tags: [
              { tag: "tag-1", usage: 50 },
              { tag: "tag-2", usage: 30 },
              { tag: "tag-3", usage: 20 },
            ],
          },
        ]}
        showTags={true}
      />,
    );
    expect(screen.getByText(/tag-1/)).toBeInTheDocument();
    expect(screen.getByText(/tag-2/)).toBeInTheDocument();
    expect(screen.queryByText(/tag-3/)).not.toBeInTheDocument();
  });

  it("should expand tags when expand button is clicked", async () => {
    const user = userEvent.setup();
    render(
      <TopKeyView
        {...baseProps}
        topKeys={[
          {
            api_key: "key-123",
            key_alias: "Test Key",
            user: null,
            spend: 100,
            tags: [
              { tag: "tag-1", usage: 50 },
              { tag: "tag-2", usage: 30 },
              { tag: "tag-3", usage: 20 },
            ],
          },
        ]}
        showTags={true}
      />,
    );

    const expandButton = screen.getByTitle("Show all tags");
    await user.click(expandButton);

    expect(screen.getByText(/tag-3/)).toBeInTheDocument();
  });

  it("should collapse tags when collapse button is clicked", async () => {
    const user = userEvent.setup();
    render(
      <TopKeyView
        {...baseProps}
        topKeys={[
          {
            api_key: "key-123",
            key_alias: "Test Key",
            user: null,
            spend: 100,
            tags: [
              { tag: "tag-1", usage: 50 },
              { tag: "tag-2", usage: 30 },
              { tag: "tag-3", usage: 20 },
            ],
          },
        ]}
        showTags={true}
      />,
    );

    const expandButton = screen.getByTitle("Show all tags");
    await user.click(expandButton);

    expect(screen.getByText(/tag-3/)).toBeInTheDocument();

    const collapseButton = screen.getByTitle("Show fewer tags");
    await user.click(collapseButton);

    expect(screen.queryByText(/tag-3/)).not.toBeInTheDocument();
  });

  it("clears another key's tab and dates on open and clears the selected activity on close", async () => {
    const onUrlUpdate = vi.fn<(event: UrlUpdateEvent) => void>();
    mockKeyInfoV1Call.mockResolvedValue({ key: "key-123" });
    mockTransformKeyInfo.mockReturnValue({ token: "key-123" } as KeyResponse);
    render(<TopKeyView {...baseProps} topKeys={[{ api_key: "key-123", key_alias: "Test Key", spend: 100 }]} />, {
      searchParams: "?tab=usage&detail_tab=activity&activity_from=2026-10-01&activity_to=2026-10-02",
      onUrlUpdate,
    });

    fireEvent.click(screen.getByRole("button", { name: "key-123" }));
    expect(await screen.findByText("Key Info View for key-123")).toBeInTheDocument();
    await waitFor(() => expect(onUrlUpdate.mock.lastCall?.[0].searchParams.toString()).toBe("tab=usage"));

    fireEvent.click(screen.getByRole("button", { name: "Select activity" }));
    await waitFor(() => expect(onUrlUpdate.mock.lastCall?.[0].searchParams.get("activity_from")).toBe("2026-11-01"));
    fireEvent.click(screen.getByLabelText("Close"));
    await waitFor(() => expect(onUrlUpdate.mock.lastCall?.[0].searchParams.toString()).toBe("tab=usage"));
    expect(screen.queryByTestId("key-info-view")).not.toBeInTheDocument();
  });

  it("should open modal when key ID is clicked", async () => {
    const mockKeyInfo = { key: "info" };
    const mockTransformedData = { transformed: "data" } as unknown as KeyResponse;
    mockKeyInfoV1Call.mockResolvedValue(mockKeyInfo);
    mockTransformKeyInfo.mockReturnValue(mockTransformedData);

    const user = userEvent.setup();
    render(
      <TopKeyView
        {...baseProps}
        topKeys={[
          {
            api_key: "key-123",
            key_alias: "Test Key",
            user: null,
            spend: 100,
          },
        ]}
      />,
    );

    const keyIdButton = screen.getByText("key-123").closest("button");
    if (keyIdButton) {
      await user.click(keyIdButton);
    }

    await waitFor(() => {
      expect(mockKeyInfoV1Call).toHaveBeenCalledWith("test-token", "key-123");
    });

    await waitFor(() => {
      expect(screen.getByTestId("key-info-view")).toBeInTheDocument();
    });
  });

  it("opens the key detail from its alias in the compact spend summary", async () => {
    mockKeyInfoV1Call.mockResolvedValue({ key: "key-123" });
    mockTransformKeyInfo.mockReturnValue({ token: "key-123" } as KeyResponse);
    render(
      <TopKeyView {...baseProps} compact topKeys={[{ api_key: "key-123", key_alias: "Production key", spend: 100 }]} />,
    );
    expect(screen.getByText("$100.00")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Production key" }));
    expect(await screen.findByText("Key Info View for key-123")).toBeInTheDocument();
    expect(mockKeyInfoV1Call).toHaveBeenCalledWith("test-token", "key-123");
  });

  it.each([
    ["raw:unattributed", "unattributed"],
    ["raw:raw:unattributed", "raw:unattributed"],
    ["raw:raw:raw:key", "raw:raw:key"],
  ])("opens the stored key behind reporting ID %s", async (bucket, key) => {
    mockKeyInfoV1Call.mockResolvedValue({ key });
    mockTransformKeyInfo.mockReturnValue({ token: key } as KeyResponse);
    render(
      <TopKeyView
        {...baseProps}
        topKeys={[{ api_key: bucket, key_alias: "Legacy key", key_exists: true, spend: 2 }]}
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: bucket }));

    expect(await screen.findByText(`Key Info View for ${key}`)).toBeInTheDocument();
    expect(mockKeyInfoV1Call).toHaveBeenCalledWith("test-token", key);
  });

  it.each(["Table View", "Chart View"])("opens deleted key details from %s", async (view) => {
    mockKeyInfoV1Call.mockResolvedValue({ key: "deleted-key", info: { status: "deleted" } });
    mockTransformKeyInfo.mockReturnValue({ transformed: "data" } as unknown as KeyResponse);
    const { container } = render(
      <TopKeyView
        {...baseProps}
        topKeys={[
          { api_key: "deleted-key", key_alias: "Deleted", key_exists: false, key_info_available: true, spend: 50 },
        ]}
      />,
    );

    if (view === "Chart View") {
      fireEvent.click(screen.getByRole("radio", { name: view }));
      const bars = chartBars(container);
      expect(bars).toHaveLength(1);
      fireEvent.click(bars[0]);
    } else {
      fireEvent.click(screen.getByRole("button", { name: "deleted-key" }));
    }

    expect(await screen.findByText("Key Info View for deleted-key")).toBeInTheDocument();
    expect(mockKeyInfoV1Call).toHaveBeenCalledExactlyOnceWith("test-token", "deleted-key");
  });

  it("should only look up resolvable keys, from both the table and the chart", async () => {
    mockKeyInfoV1Call.mockResolvedValue({ key: "info" });
    mockTransformKeyInfo.mockReturnValue({ transformed: "data" } as unknown as KeyResponse);

    const user = userEvent.setup();
    const { container } = render(
      <TopKeyView
        {...baseProps}
        topKeys={[
          { api_key: "session-key", key_alias: null, user: "alice@example.com", key_exists: false, spend: 100 },
          { api_key: "unattributed", key_alias: "Unattributed", user: null, key_exists: false, spend: 25 },
          { api_key: "stored-key", key_alias: "Stored", user: null, key_exists: true, spend: 50 },
        ]}
      />,
    );

    expect(screen.getByRole("button", { name: "stored-key" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "session-key" })).not.toBeInTheDocument();
    expect(screen.getByText("Unattributed")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "unattributed" })).not.toBeInTheDocument();
    await user.click(screen.getByText("unattributed"));
    await user.click(screen.getByText("session-key"));

    await user.click(screen.getByRole("radio", { name: "Chart View" }));
    const bars = chartBars(container);
    expect(bars).toHaveLength(3);
    bars.forEach((bar) => fireEvent.click(bar));

    expect(await screen.findByText("Key Info View for stored-key")).toBeInTheDocument();
    expect(mockKeyInfoV1Call).toHaveBeenCalledTimes(1);
    expect(mockKeyInfoV1Call).toHaveBeenCalledWith("test-token", "stored-key");
  });

  it("should close modal when close button is clicked", async () => {
    const mockKeyInfo = { key: "info" };
    const mockTransformedData = { transformed: "data" } as unknown as KeyResponse;
    mockKeyInfoV1Call.mockResolvedValue(mockKeyInfo);
    mockTransformKeyInfo.mockReturnValue(mockTransformedData);

    const user = userEvent.setup();
    render(
      <TopKeyView
        {...baseProps}
        topKeys={[
          {
            api_key: "key-123",
            key_alias: "Test Key",
            user: null,
            spend: 100,
          },
        ]}
      />,
    );

    const keyIdButton = screen.getByText("key-123").closest("button");
    if (keyIdButton) {
      await user.click(keyIdButton);
    }

    await waitFor(() => {
      expect(screen.getByTestId("key-info-view")).toBeInTheDocument();
    });

    const closeButton = screen.getByLabelText("Close");
    await user.click(closeButton);

    await waitFor(() => {
      expect(screen.queryByTestId("key-info-view")).not.toBeInTheDocument();
    });
  });

  it("should close modal when escape key is pressed", async () => {
    const mockKeyInfo = { key: "info" };
    const mockTransformedData = { transformed: "data" } as unknown as KeyResponse;
    mockKeyInfoV1Call.mockResolvedValue(mockKeyInfo);
    mockTransformKeyInfo.mockReturnValue(mockTransformedData);

    const user = userEvent.setup();
    render(
      <TopKeyView
        {...baseProps}
        topKeys={[
          {
            api_key: "key-123",
            key_alias: "Test Key",
            user: null,
            spend: 100,
          },
        ]}
      />,
    );

    const keyIdButton = screen.getByText("key-123").closest("button");
    if (keyIdButton) {
      await user.click(keyIdButton);
    }

    await waitFor(() => {
      expect(screen.getByTestId("key-info-view")).toBeInTheDocument();
    });

    await user.keyboard("{Escape}");

    await waitFor(() => {
      expect(screen.queryByTestId("key-info-view")).not.toBeInTheDocument();
    });
  });

  it("should close modal when clicking outside modal", async () => {
    const mockKeyInfo = { key: "info" };
    const mockTransformedData = { transformed: "data" } as unknown as KeyResponse;
    mockKeyInfoV1Call.mockResolvedValue(mockKeyInfo);
    mockTransformKeyInfo.mockReturnValue(mockTransformedData);

    const user = userEvent.setup();
    const { container } = render(
      <TopKeyView
        {...baseProps}
        topKeys={[
          {
            api_key: "key-123",
            key_alias: "Test Key",
            user: null,
            spend: 100,
          },
        ]}
      />,
    );

    const keyIdButton = screen.getByText("key-123").closest("button");
    if (keyIdButton) {
      await user.click(keyIdButton);
    }

    await waitFor(() => {
      expect(screen.getByTestId("key-info-view")).toBeInTheDocument();
    });

    const modalBackdrop = container.querySelector(".fixed.inset-0");
    if (modalBackdrop) {
      await user.click(modalBackdrop);
    }

    await waitFor(() => {
      expect(screen.queryByTestId("key-info-view")).not.toBeInTheDocument();
    });
  });

  it("should not open modal when accessToken is missing", async () => {
    mockUseAuthorized.mockReturnValue({
      ...mockAuth,
      accessToken: "",
    });

    const user = userEvent.setup();
    render(
      <TopKeyView
        {...baseProps}
        topKeys={[
          {
            api_key: "key-123",
            key_alias: "Test Key",
            user: null,
            spend: 100,
          },
        ]}
      />,
    );

    const keyIdButton = screen.getByText("key-123").closest("button");
    if (keyIdButton) {
      await user.click(keyIdButton);
    }

    await waitFor(() => {
      expect(mockKeyInfoV1Call).not.toHaveBeenCalled();
    });

    expect(screen.queryByTestId("key-info-view")).not.toBeInTheDocument();
  });

  it("should handle error when fetching key info", async () => {
    const consoleErrorSpy = vi.spyOn(console, "error").mockImplementation(() => {});
    mockKeyInfoV1Call.mockRejectedValue(new Error("Network error"));

    const user = userEvent.setup();
    render(
      <TopKeyView
        {...baseProps}
        topKeys={[
          {
            api_key: "key-123",
            key_alias: "Test Key",
            user: null,
            spend: 100,
          },
        ]}
      />,
    );

    const keyIdButton = screen.getByText("key-123").closest("button");
    if (keyIdButton) {
      await user.click(keyIdButton);
    }

    await waitFor(() => {
      expect(mockKeyInfoV1Call).toHaveBeenCalled();
    });

    await waitFor(() => {
      expect(consoleErrorSpy).toHaveBeenCalled();
    });

    consoleErrorSpy.mockRestore();
  });

  it("should sort tags by usage descending", () => {
    render(
      <TopKeyView
        {...baseProps}
        topKeys={[
          {
            api_key: "key-123",
            key_alias: "Test Key",
            user: null,
            spend: 100,
            tags: [
              { tag: "tag-low", usage: 10 },
              { tag: "tag-high", usage: 50 },
              { tag: "tag-medium", usage: 30 },
            ],
          },
        ]}
        showTags={true}
      />,
    );

    const tagElements = screen.getAllByText(/tag-/);
    const tagTexts = tagElements.map((el) => el.textContent);
    // Tags are truncated to 7 characters + "...", so "tag-high" becomes "tag-hig..."
    expect(tagTexts[0]).toMatch(/^tag-hig/);
    expect(tagTexts[1]).toMatch(/^tag-med/);
  });

  it("should handle empty key list", () => {
    render(<TopKeyView {...baseProps} topKeys={[]} />);
    expect(screen.getByText("Key ID")).toBeInTheDocument();
    expect(screen.getByText("Key Alias")).toBeInTheDocument();
  });

  it("should display full key alias in table view", () => {
    render(
      <TopKeyView
        {...baseProps}
        topKeys={[
          {
            api_key: "key-123",
            key_alias: "This is a very long key alias",
            user: null,
            spend: 100,
          },
        ]}
      />,
    );
    expect(screen.getByText("This is a very long key alias")).toBeInTheDocument();
  });

  it("should handle keys with no alias", () => {
    render(
      <TopKeyView
        {...baseProps}
        topKeys={[
          {
            api_key: "key-123",
            key_alias: null,
            user: null,
            spend: 100,
          },
        ]}
      />,
    );
    expect(screen.getAllByText("-")).toHaveLength(1);
  });
});
