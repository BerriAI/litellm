import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { toast } from "@/lib/toast";

import UIThemeSettings from "./UIThemeSettings";

const setLogoUrl = vi.fn();
const setLogoUrlDark = vi.fn();
const setFaviconUrl = vi.fn();

vi.mock("@/contexts/ThemeContext", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/contexts/ThemeContext")>()),
  useTheme: () => ({
    logoUrl: null,
    setLogoUrl,
    logoUrlDark: null,
    setLogoUrlDark,
    faviconUrl: null,
    setFaviconUrl,
  }),
}));

vi.mock("@/components/networking", () => ({
  getProxyBaseUrl: () => "/gateway",
  getGlobalLitellmHeaderName: () => "Authorization",
}));

const LOGO_PLACEHOLDER = "https://example.com/logo.png";
const LOGO_DARK_PLACEHOLDER = "https://example.com/logo-dark.png";
const FAVICON_PLACEHOLDER = "https://example.com/favicon.ico";
const DEFAULT_PAYLOAD = {
  logo_url: null,
  logo_url_dark: null,
  favicon_url: null,
  cli_platform_name: null,
};

const okResponse = (values: Record<string, string | null> = {}) =>
  Promise.resolve({ ok: true, json: () => Promise.resolve({ values }) } as Response);

const fetchMock = vi.fn<typeof fetch>();

const patchCalls = () => fetchMock.mock.calls.filter(([, init]) => init?.method === "PATCH");

const bodyOf = (call: Parameters<typeof fetch>) => JSON.parse(String(call[1]?.body));

describe("UIThemeSettings", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    fetchMock.mockImplementation(() => okResponse());
    vi.stubGlobal("fetch", fetchMock);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("should render nothing without an access token", () => {
    const { container } = render(<UIThemeSettings userID="user-1" userRole="Admin" accessToken={null} />);

    expect(container).toBeEmptyDOMElement();
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("should title the page with its sidebar label", () => {
    render(<UIThemeSettings userID="user-1" userRole="Admin" accessToken="sk-test" />);

    expect(screen.getByRole("heading", { level: 1, name: "UI Theme" })).toBeInTheDocument();
  });

  it("should load the saved logo and favicon urls into the inputs", async () => {
    fetchMock.mockImplementation(() =>
      okResponse({ logo_url: "https://cdn.example.com/logo.svg", favicon_url: "https://cdn.example.com/fav.ico" }),
    );

    render(<UIThemeSettings userID="user-1" userRole="Admin" accessToken="sk-test" />);

    await waitFor(() => {
      expect(screen.getByPlaceholderText(LOGO_PLACEHOLDER)).toHaveValue("https://cdn.example.com/logo.svg");
    });
    expect(screen.getByPlaceholderText(FAVICON_PLACEHOLDER)).toHaveValue("https://cdn.example.com/fav.ico");
    expect(setLogoUrl).toHaveBeenCalledWith("https://cdn.example.com/logo.svg");
    expect(setFaviconUrl).toHaveBeenCalledWith("https://cdn.example.com/fav.ico");
  });

  it("should save the entered urls and report success", async () => {
    const user = userEvent.setup();
    render(<UIThemeSettings userID="user-1" userRole="Admin" accessToken="sk-test" />);

    await waitFor(() => expect(fetchMock).toHaveBeenCalled());

    fireEvent.change(screen.getByPlaceholderText(LOGO_PLACEHOLDER), { target: { value: "https://a.test/logo.png" } });
    fireEvent.change(screen.getByPlaceholderText(FAVICON_PLACEHOLDER), { target: { value: "https://a.test/fav.ico" } });
    await user.click(screen.getByRole("button", { name: "Save Changes" }));

    await waitFor(() => expect(patchCalls()).toHaveLength(1));
    const payload = {
      logo_url: "https://a.test/logo.png",
      logo_url_dark: null,
      favicon_url: "https://a.test/fav.ico",
      cli_platform_name: null,
    };
    expect(bodyOf(patchCalls()[0])).toEqual(payload);
    await waitFor(() => expect(toast.success).toHaveBeenCalledWith("Theme settings updated successfully!"));
  });

  it("should load and save a separate dark-mode logo url", async () => {
    const user = userEvent.setup();
    fetchMock.mockImplementation(() => okResponse({ logo_url_dark: "https://cdn.example.com/logo-dark.svg" }));

    render(<UIThemeSettings userID="user-1" userRole="Admin" accessToken="sk-test" />);

    await waitFor(() => {
      expect(screen.getByPlaceholderText(LOGO_DARK_PLACEHOLDER)).toHaveValue("https://cdn.example.com/logo-dark.svg");
    });
    expect(setLogoUrlDark).toHaveBeenCalledWith("https://cdn.example.com/logo-dark.svg");

    fireEvent.change(screen.getByPlaceholderText(LOGO_DARK_PLACEHOLDER), {
      target: { value: "https://a.test/logo-dark.png" },
    });
    await user.click(screen.getByRole("button", { name: "Save Changes" }));

    await waitFor(() => expect(patchCalls()).toHaveLength(1));
    expect(bodyOf(patchCalls()[0]).logo_url_dark).toBe("https://a.test/logo-dark.png");
  });

  it("loads, saves, and resets the CLI platform name", async () => {
    const user = userEvent.setup();
    fetchMock.mockImplementation(() => okResponse({ cli_platform_name: "Example Platform" }));
    render(<UIThemeSettings userID="user-1" userRole="Admin" accessToken="sk-test" />);

    const name = screen.getByRole("textbox", { name: "CLI platform name" });
    await waitFor(() => expect(name).toHaveValue("Example Platform"));
    fireEvent.change(name, { target: { value: "  Developer Gateway  " } });
    await user.click(screen.getByRole("button", { name: "Save Changes" }));

    await waitFor(() => expect(patchCalls()).toHaveLength(1));
    expect(bodyOf(patchCalls()[0]).cli_platform_name).toBe("Developer Gateway");

    await user.click(screen.getByRole("button", { name: "Reset to Default" }));
    await waitFor(() => expect(patchCalls()).toHaveLength(2));
    expect(bodyOf(patchCalls()[1]).cli_platform_name).toBeNull();
    expect(name).toHaveValue("");
  });

  it.each(["Save Changes", "Reset to Default"])(
    "should keep local logo routes out of settings and clear preview overrides with %s",
    async (action) => {
      const user = userEvent.setup();
      fetchMock.mockImplementation(async () =>
        Response.json({
          values: { logo_url: null, logo_url_dark: null },
          logo_url_via_proxy: true,
          logo_url_dark_via_proxy: true,
        }),
      );

      render(<UIThemeSettings userID="user-1" userRole="Admin" accessToken="sk-test" />);

      await waitFor(() => expect(setLogoUrlDark).toHaveBeenCalledWith("/gateway/get_image?theme=dark"));
      expect(setLogoUrl).toHaveBeenCalledWith("/gateway/get_image");
      expect(screen.getByPlaceholderText(LOGO_PLACEHOLDER)).toHaveValue("");
      expect(screen.getByPlaceholderText(LOGO_DARK_PLACEHOLDER)).toHaveValue("");

      await user.click(screen.getByRole("button", { name: action }));
      await waitFor(() => expect(patchCalls()).toHaveLength(1));
      expect(bodyOf(patchCalls()[0])).toEqual(DEFAULT_PAYLOAD);

      expect(setLogoUrl).toHaveBeenLastCalledWith(null);
      expect(setLogoUrlDark).toHaveBeenLastCalledWith(null);
    },
  );

  it("should surface a backend failure when saving fails", async () => {
    const user = userEvent.setup();
    render(<UIThemeSettings userID="user-1" userRole="Admin" accessToken="sk-test" />);

    await waitFor(() => expect(fetchMock).toHaveBeenCalled());
    fetchMock.mockImplementation(() => Promise.resolve({ ok: false } as Response));

    await user.click(screen.getByRole("button", { name: "Save Changes" }));

    await waitFor(() => expect(toast.fromError).toHaveBeenCalledWith("Failed to update theme settings"));
    expect(toast.success).not.toHaveBeenCalled();
  });

  it("should clear both inputs and persist nulls when resetting to default", async () => {
    const user = userEvent.setup();
    fetchMock.mockImplementation(() =>
      okResponse({ logo_url: "https://cdn.example.com/logo.svg", favicon_url: "https://cdn.example.com/fav.ico" }),
    );

    render(<UIThemeSettings userID="user-1" userRole="Admin" accessToken="sk-test" />);

    await waitFor(() => {
      expect(screen.getByPlaceholderText(LOGO_PLACEHOLDER)).toHaveValue("https://cdn.example.com/logo.svg");
    });

    await user.click(screen.getByRole("button", { name: "Reset to Default" }));

    await waitFor(() => expect(patchCalls()).toHaveLength(1));
    expect(bodyOf(patchCalls()[0])).toEqual(DEFAULT_PAYLOAD);
    expect(screen.getByPlaceholderText(LOGO_PLACEHOLDER)).toHaveValue("");
    expect(screen.getByPlaceholderText(LOGO_DARK_PLACEHOLDER)).toHaveValue("");
    expect(screen.getByPlaceholderText(FAVICON_PLACEHOLDER)).toHaveValue("");
    expect(setLogoUrl).toHaveBeenLastCalledWith(null);
    expect(setLogoUrlDark).toHaveBeenLastCalledWith(null);
    expect(setFaviconUrl).toHaveBeenLastCalledWith(null);
    await waitFor(() => expect(toast.success).toHaveBeenCalledWith("Theme settings reset to default!"));
  });
});
