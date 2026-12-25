import { toast } from "@/lib/toast";
import { getProxyBaseUrl, getPublicModelHubInfo, updateUsefulLinksCall } from "@/components/networking";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import UsefulLinksManagement from "./UsefulLinksManagement";

vi.mock("@/components/networking", () => ({
  getPublicModelHubInfo: vi.fn(),
  updateUsefulLinksCall: vi.fn(),
  getProxyBaseUrl: vi.fn(),
  getUiPageUrl: (url: string) => url,
}));

const mockedGetPublicModelHubInfo = vi.mocked(getPublicModelHubInfo);
const mockedUpdateUsefulLinksCall = vi.mocked(updateUsefulLinksCall);
const mockedGetProxyBaseUrl = vi.mocked(getProxyBaseUrl);
const mockedNotifications = vi.mocked(toast);

describe("UsefulLinksManagement", () => {
  beforeEach(() => {
    mockedGetPublicModelHubInfo.mockResolvedValue({
      docs_title: "Docs",
      custom_docs_description: null,
      litellm_version: "1.0.0",
      useful_links: {},
    });
    mockedUpdateUsefulLinksCall.mockImplementation(async (_accessToken, useful_links) => ({ useful_links }));
    mockedGetProxyBaseUrl.mockReturnValue("https://proxy.example.com");
  });

  afterEach(() => {
    vi.clearAllMocks();
  });

  it("should render link management for admin users", async () => {
    render(<UsefulLinksManagement accessToken="token" userRole="Admin" />);

    expect(await screen.findByText("Link Management")).toBeInTheDocument();
    await waitFor(() => expect(mockedGetPublicModelHubInfo).toHaveBeenCalled());
  });

  it("should add a new link when fields are valid", async () => {
    const user = userEvent.setup();
    render(<UsefulLinksManagement accessToken="token" userRole="Admin" />);

    const displayNameInput = await screen.findByPlaceholderText("Friendly name");
    const urlInput = screen.getByPlaceholderText("https://example.com");

    fireEvent.change(displayNameInput, { target: { value: "Docs" } });
    fireEvent.change(urlInput, { target: { value: "https://docs.example.com" } });
    await user.click(screen.getByRole("button", { name: /add link/i }));

    await waitFor(() =>
      expect(mockedUpdateUsefulLinksCall).toHaveBeenCalledWith(
        "token",
        { Docs: { url: "https://docs.example.com", index: 0 } },
        {},
      ),
    );

    expect(await screen.findByText("Docs")).toBeInTheDocument();
    expect(screen.getByText("https://docs.example.com")).toBeInTheDocument();
    expect(mockedNotifications.success).toHaveBeenCalledWith("Link added successfully");
  });

  it("should send the links it last saved as the starting point of the next save", async () => {
    const user = userEvent.setup();
    render(<UsefulLinksManagement accessToken="token" userRole="Admin" />);

    const displayNameInput = await screen.findByPlaceholderText("Friendly name");
    const urlInput = screen.getByPlaceholderText("https://example.com");
    fireEvent.change(displayNameInput, { target: { value: "Docs" } });
    fireEvent.change(urlInput, { target: { value: "https://docs.example.com" } });
    await user.click(screen.getByRole("button", { name: /add link/i }));
    expect(await screen.findByText("Docs")).toBeInTheDocument();

    fireEvent.change(displayNameInput, { target: { value: "Status" } });
    fireEvent.change(urlInput, { target: { value: "https://status.example.com" } });
    await user.click(screen.getByRole("button", { name: /add link/i }));

    await waitFor(() =>
      expect(mockedUpdateUsefulLinksCall).toHaveBeenLastCalledWith(
        "token",
        {
          Docs: { url: "https://docs.example.com", index: 0 },
          Status: { url: "https://status.example.com", index: 1 },
        },
        { Docs: { url: "https://docs.example.com", index: 0 } },
      ),
    );
  });

  it("should show the links the proxy kept after a save from a stale list", async () => {
    const user = userEvent.setup();
    const hubInfoInStaleTab = {
      docs_title: "Docs",
      custom_docs_description: null,
      litellm_version: "1.0.0",
      useful_links: {
        "qa-one": { url: "https://example.com/one", index: 0 },
        "qa-two": { url: "https://example.com/two", index: 1 },
        "qa-three": { url: "https://example.com/three", index: 2 },
      },
    };
    mockedGetPublicModelHubInfo.mockResolvedValue(hubInfoInStaleTab);
    const keptByProxy = { "qa-three": { url: "https://example.com/three-v2", index: 1 } };
    mockedUpdateUsefulLinksCall.mockResolvedValueOnce({ useful_links: keptByProxy });

    render(<UsefulLinksManagement accessToken="token" userRole="Admin" />);
    expect(await screen.findByText("qa-one")).toBeInTheDocument();

    await user.click(screen.getByTestId("delete-link-0-qa-one"));

    expect(await screen.findByText("https://example.com/three-v2")).toBeInTheDocument();
    expect(screen.queryByText("qa-one")).not.toBeInTheDocument();
    expect(screen.queryByText("qa-two")).not.toBeInTheDocument();
    expect(screen.queryByText("https://example.com/three")).not.toBeInTheDocument();

    await user.click(screen.getByTestId("delete-link-0-qa-three"));

    await waitFor(() => expect(mockedUpdateUsefulLinksCall).toHaveBeenLastCalledWith("token", {}, keptByProxy));
  });

  it("should rearrange links and save the new order", async () => {
    const user = userEvent.setup();
    mockedGetPublicModelHubInfo.mockResolvedValue({
      docs_title: "Docs",
      custom_docs_description: null,
      litellm_version: "1.0.0",
      useful_links: {
        "First Link": "https://first.example.com",
        "Second Link": "https://second.example.com",
        "Third Link": "https://third.example.com",
      },
    });

    render(<UsefulLinksManagement accessToken="token" userRole="Admin" />);

    expect(await screen.findByText("First Link")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /rearrange order/i }));

    const secondLinkMoveUpButton = screen.getByTestId("move-up-1-Second Link");
    await user.click(secondLinkMoveUpButton);

    await user.click(screen.getByRole("button", { name: /save order/i }));

    await waitFor(() =>
      expect(mockedUpdateUsefulLinksCall).toHaveBeenCalledWith(
        "token",
        {
          "Second Link": { url: "https://second.example.com", index: 0 },
          "First Link": { url: "https://first.example.com", index: 1 },
          "Third Link": { url: "https://third.example.com", index: 2 },
        },
        {
          "First Link": "https://first.example.com",
          "Second Link": "https://second.example.com",
          "Third Link": "https://third.example.com",
        },
      ),
    );

    expect(mockedNotifications.success).toHaveBeenCalledWith("Link order saved successfully");
  });

  it("should display the Model Hub link", async () => {
    render(<UsefulLinksManagement accessToken="token" userRole="Admin" />);

    expect(await screen.findByRole("link", { name: /public model hub/i })).toBeInTheDocument();
  });

  it("should edit a link when edit button is clicked", async () => {
    const user = userEvent.setup();
    mockedGetPublicModelHubInfo.mockResolvedValue({
      docs_title: "Docs",
      custom_docs_description: null,
      litellm_version: "1.0.0",
      useful_links: {
        "Test Link": "https://test.example.com",
      },
    });

    render(<UsefulLinksManagement accessToken="token" userRole="Admin" />);

    expect(await screen.findByText("Test Link")).toBeInTheDocument();

    // Click edit button
    const editButton = screen.getByTestId("edit-link-0-Test Link");
    await user.click(editButton);

    // Should show input fields in edit mode
    expect(screen.getByDisplayValue("Test Link")).toBeInTheDocument();
    expect(screen.getByDisplayValue("https://test.example.com")).toBeInTheDocument();
  });

  it("should update a link when save is clicked in edit mode", async () => {
    const user = userEvent.setup();
    mockedGetPublicModelHubInfo.mockResolvedValue({
      docs_title: "Docs",
      custom_docs_description: null,
      litellm_version: "1.0.0",
      useful_links: {
        "Test Link": "https://test.example.com",
      },
    });

    render(<UsefulLinksManagement accessToken="token" userRole="Admin" />);

    expect(await screen.findByText("Test Link")).toBeInTheDocument();

    // Click edit button
    const editButton = screen.getByTestId("edit-link-0-Test Link");
    await user.click(editButton);

    // Update the display name
    const displayNameInput = screen.getByDisplayValue("Test Link");
    await user.clear(displayNameInput);
    fireEvent.change(displayNameInput, { target: { value: "Updated Link" } });

    // Click save
    await user.click(screen.getByRole("button", { name: /save/i }));

    await waitFor(() =>
      expect(mockedUpdateUsefulLinksCall).toHaveBeenCalledWith(
        "token",
        { "Updated Link": { url: "https://test.example.com", index: 0 } },
        { "Test Link": "https://test.example.com" },
      ),
    );

    expect(mockedNotifications.success).toHaveBeenCalledWith("Link updated successfully");
  });

  it.each([
    { url: null, valid: false },
    { url: ["https://test.example.com"], valid: true },
  ])("edits stored URLs with browser URL validation (valid: $valid)", async ({ url, valid }) => {
    const user = userEvent.setup();
    const hubInfo = {
      docs_title: "Docs",
      custom_docs_description: null,
      litellm_version: "1.0.0",
      useful_links: { "Test Link": { url: url as unknown as string, index: 0 } },
    };
    mockedGetPublicModelHubInfo.mockResolvedValue(hubInfo);

    render(<UsefulLinksManagement accessToken="token" userRole="Admin" />);
    await user.click(await screen.findByTestId("edit-link-0-Test Link"));
    await user.click(screen.getByRole("button", { name: "Save", exact: true }));

    if (valid) {
      expect(mockedUpdateUsefulLinksCall).toHaveBeenCalledExactlyOnceWith(
        "token",
        { "Test Link": { url, index: 0 } },
        hubInfo.useful_links,
      );
      expect(mockedNotifications.success).toHaveBeenCalledWith("Link updated successfully");
    } else {
      expect(mockedUpdateUsefulLinksCall).not.toHaveBeenCalled();
      expect(mockedNotifications.fromError).toHaveBeenCalledWith("Please enter a valid URL");
      expect(screen.getByRole("button", { name: "Save", exact: true })).toBeVisible();
    }
  });

  it("should cancel editing when cancel button is clicked", async () => {
    const user = userEvent.setup();
    mockedGetPublicModelHubInfo.mockResolvedValue({
      docs_title: "Docs",
      custom_docs_description: null,
      litellm_version: "1.0.0",
      useful_links: {
        "Test Link": "https://test.example.com",
      },
    });

    render(<UsefulLinksManagement accessToken="token" userRole="Admin" />);

    expect(await screen.findByText("Test Link")).toBeInTheDocument();

    // Click edit button
    const editButton = screen.getByTestId("edit-link-0-Test Link");
    await user.click(editButton);

    // Update the display name
    const displayNameInput = screen.getByDisplayValue("Test Link");
    await user.clear(displayNameInput);
    fireEvent.change(displayNameInput, { target: { value: "Updated Link" } });

    // Click cancel
    await user.click(screen.getByRole("button", { name: /cancel/i }));

    // Should go back to normal view
    expect(screen.getByText("Test Link")).toBeInTheDocument();
    expect(screen.queryByDisplayValue("Updated Link")).not.toBeInTheDocument();
  });

  it("should not move down the last item in rearrange mode", async () => {
    const user = userEvent.setup();
    mockedGetPublicModelHubInfo.mockResolvedValue({
      docs_title: "Docs",
      custom_docs_description: null,
      litellm_version: "1.0.0",
      useful_links: {
        "First Link": "https://first.example.com",
        "Second Link": "https://second.example.com",
      },
    });

    render(<UsefulLinksManagement accessToken="token" userRole="Admin" />);

    expect(await screen.findByText("First Link")).toBeInTheDocument();

    // Enter rearrange mode
    await user.click(screen.getByRole("button", { name: /rearrange order/i }));

    // Try to move down the last item (should not do anything)
    const secondLinkMoveDownButton = screen.getByTestId("move-down-1-Second Link");
    await user.click(secondLinkMoveDownButton);

    // Links should remain in same order
    const linksAfter = screen.getAllByText(/First Link|Second Link/);
    expect(linksAfter[0]).toHaveTextContent("First Link");
    expect(linksAfter[1]).toHaveTextContent("Second Link");
  });

  it("should expand and collapse the component", async () => {
    const user = userEvent.setup();
    render(<UsefulLinksManagement accessToken="token" userRole="Admin" />);

    expect(await screen.findByText("Link Management")).toBeInTheDocument();

    // Initially expanded
    expect(screen.getByText("Manage Existing Links")).toBeInTheDocument();

    // Click to collapse
    await user.click(screen.getByText("Link Management"));

    // Should be collapsed
    expect(screen.queryByText("Manage Existing Links")).not.toBeInTheDocument();

    // Click to expand again
    await user.click(screen.getByText("Link Management"));

    // Should be expanded
    expect(screen.getByText("Manage Existing Links")).toBeInTheDocument();
  });
});
