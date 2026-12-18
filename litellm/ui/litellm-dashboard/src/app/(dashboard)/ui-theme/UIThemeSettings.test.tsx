import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { toast } from "@/lib/toast";

import UIThemeSettings from "./UIThemeSettings";

const shown = vi.hoisted(() => ({
  logoUrl: null as string | null,
  logoUrlDark: null as string | null,
  faviconUrl: null as string | null,
}));
const setLogoUrl = vi.fn((url: string | null) => {
  shown.logoUrl = url;
});
const setLogoUrlDark = vi.fn((url: string | null) => {
  shown.logoUrlDark = url;
});
const setFaviconUrl = vi.fn((url: string | null) => {
  shown.faviconUrl = url;
});

vi.mock("@/contexts/ThemeContext", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/contexts/ThemeContext")>()),
  useTheme: () => ({
    logoUrl: shown.logoUrl,
    setLogoUrl,
    logoUrlDark: shown.logoUrlDark,
    setLogoUrlDark,
    faviconUrl: shown.faviconUrl,
    setFaviconUrl,
  }),
}));

vi.mock("@/components/networking", () => ({
  getProxyBaseUrl: () => "/gateway",
  getGlobalLitellmHeaderName: () => "Authorization",
}));

const uploads = vi.hoisted(() => ({ available: false }));

vi.mock("@/app/(dashboard)/hooks/uiSettings/useUISettings", () => ({
  useUISettings: () => ({ data: { ui_theme_image_uploads_available: uploads.available } }),
}));

const DIGEST = "ab".repeat(32);
const REFERENCE = `litellm-ui-asset://${DIGEST}`;

const uploadCalls = () => fetchMock.mock.calls.filter(([url]) => String(url).endsWith("/upload/ui_theme_asset"));

const chooseFile = (fieldLabel: string, file: File) =>
  fireEvent.change(screen.getByLabelText(`Upload image for ${fieldLabel}`), { target: { files: [file] } });

const LOGO_PLACEHOLDER = "https://example.com/logo.png";
const LOGO_DARK_PLACEHOLDER = "https://example.com/logo-dark.png";
const FAVICON_PLACEHOLDER = "https://example.com/favicon.ico";

const okResponse = (values: Record<string, string | null> = {}) =>
  Promise.resolve({ ok: true, json: () => Promise.resolve({ values }) } as Response);

const fetchMock = vi.fn<typeof fetch>();

const patchCalls = () => fetchMock.mock.calls.filter(([, init]) => init?.method === "PATCH");

const bodyOf = (call: Parameters<typeof fetch>) => JSON.parse(String(call[1]?.body));

describe("UIThemeSettings", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    Object.assign(shown, { logoUrl: null, logoUrlDark: null, faviconUrl: null });
    uploads.available = false;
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
    expect(bodyOf(patchCalls()[0])).toEqual({
      logo_url: "https://a.test/logo.png",
      logo_url_dark: null,
      favicon_url: "https://a.test/fav.ico",
    });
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
      expect(bodyOf(patchCalls()[0])).toEqual({ logo_url: null, logo_url_dark: null, favicon_url: null });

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
    expect(bodyOf(patchCalls()[0])).toEqual({ logo_url: null, logo_url_dark: null, favicon_url: null });
    expect(screen.getByPlaceholderText(LOGO_PLACEHOLDER)).toHaveValue("");
    expect(screen.getByPlaceholderText(LOGO_DARK_PLACEHOLDER)).toHaveValue("");
    expect(screen.getByPlaceholderText(FAVICON_PLACEHOLDER)).toHaveValue("");
    expect(setLogoUrl).toHaveBeenLastCalledWith(null);
    expect(setLogoUrlDark).toHaveBeenLastCalledWith(null);
    expect(setFaviconUrl).toHaveBeenLastCalledWith(null);
    await waitFor(() => expect(toast.success).toHaveBeenCalledWith("Theme settings reset to default!"));
  });

  it("should offer image uploads only when the proxy reports them as available", () => {
    const { unmount } = render(<UIThemeSettings userID="user-1" userRole="Admin" accessToken="sk-test" />);
    expect(screen.queryByRole("button", { name: "Upload image" })).not.toBeInTheDocument();
    unmount();

    uploads.available = true;
    render(<UIThemeSettings userID="user-1" userRole="Admin" accessToken="sk-test" />);

    expect(screen.getAllByRole("button", { name: "Upload image" })).toHaveLength(3);
  });

  it("should stage an uploaded logo, preview it, and save its reference", async () => {
    const user = userEvent.setup();
    uploads.available = true;
    fetchMock.mockImplementation((url) =>
      String(url).endsWith("/upload/ui_theme_asset")
        ? Promise.resolve(Response.json({ reference: REFERENCE, media_type: "image/png", size_bytes: 4 }))
        : okResponse(),
    );
    const file = new File(["logo"], "logo.png", { type: "image/png" });
    render(<UIThemeSettings userID="user-1" userRole="Admin" accessToken="sk-test" />);

    chooseFile("Custom Logo URL", file);

    expect(await screen.findByDisplayValue("Uploaded image")).toHaveAttribute("readonly");
    const [uploadUrl, uploadInit] = uploadCalls()[0];
    expect(uploadUrl).toBe("/gateway/upload/ui_theme_asset");
    expect(uploadInit?.method).toBe("POST");
    expect(uploadInit?.headers).toEqual({ Accept: "application/json", Authorization: "Bearer sk-test" });
    expect((uploadInit?.body as FormData).get("file")).toBe(file);
    expect(setLogoUrl).toHaveBeenLastCalledWith(`data:image/png;base64,${btoa("logo")}`);
    expect(toast.success).toHaveBeenCalledWith("Image uploaded. Save changes to apply it.");
    expect(patchCalls()).toHaveLength(0);

    await user.click(screen.getByRole("button", { name: "Save Changes" }));

    await waitFor(() => expect(patchCalls()).toHaveLength(1));
    expect(bodyOf(patchCalls()[0])).toEqual({ logo_url: REFERENCE, logo_url_dark: null, favicon_url: null });
    await waitFor(() => expect(toast.success).toHaveBeenCalledWith("Theme settings updated successfully!"));
    expect(setLogoUrl).toHaveBeenLastCalledWith(`data:image/png;base64,${btoa("logo")}`);
    expect(setLogoUrlDark).toHaveBeenLastCalledWith(null);
  });

  it("should point an already saved upload at the proxy when saving without a fresh preview", async () => {
    const user = userEvent.setup();
    fetchMock.mockImplementation(async () =>
      Response.json({
        values: { logo_url: REFERENCE, logo_url_dark: null, favicon_url: null },
        logo_url_via_proxy: true,
      }),
    );
    render(<UIThemeSettings userID="user-1" userRole="Admin" accessToken="sk-test" />);
    await waitFor(() => expect(setLogoUrl).toHaveBeenCalledWith(`/gateway/get_image?v=${DIGEST}`));
    setLogoUrl.mockClear();

    await user.click(screen.getByRole("button", { name: "Save Changes" }));

    await waitFor(() => expect(setLogoUrl).toHaveBeenLastCalledWith(`/gateway/get_image?v=${DIGEST}`));
  });

  it("should show a saved uploaded favicon as served by the proxy and clear it on remove", async () => {
    const user = userEvent.setup();
    fetchMock.mockImplementation(async () =>
      Response.json({
        values: { logo_url: null, logo_url_dark: REFERENCE, favicon_url: REFERENCE },
        logo_url_dark_via_proxy: true,
        favicon_url_via_proxy: true,
      }),
    );
    render(<UIThemeSettings userID="user-1" userRole="Admin" accessToken="sk-test" />);

    await waitFor(() => expect(setFaviconUrl).toHaveBeenCalledWith(`/gateway/get_favicon?v=${DIGEST}`));
    expect(setLogoUrlDark).toHaveBeenCalledWith(`/gateway/get_image?theme=dark&v=${DIGEST}`);
    expect(screen.queryByPlaceholderText(FAVICON_PLACEHOLDER)).not.toBeInTheDocument();
    expect(screen.queryByDisplayValue(REFERENCE)).not.toBeInTheDocument();

    await user.click(screen.getAllByRole("button", { name: "Remove" })[1]);

    expect(screen.getByPlaceholderText(FAVICON_PLACEHOLDER)).toHaveValue("");
    expect(setFaviconUrl).toHaveBeenLastCalledWith(null);

    await user.click(screen.getByRole("button", { name: "Save Changes" }));

    await waitFor(() => expect(patchCalls()).toHaveLength(1));
    expect(bodyOf(patchCalls()[0])).toEqual({ logo_url: null, logo_url_dark: REFERENCE, favicon_url: null });
  });

  it("should show the proxy's reason when an upload is refused and leave the field unchanged", async () => {
    uploads.available = true;
    const refusal = "File is not a supported image. Upload a PNG, JPEG, GIF, WEBP or ICO file.";
    fetchMock.mockImplementation((url) =>
      String(url).endsWith("/upload/ui_theme_asset")
        ? Promise.resolve(Response.json({ detail: { error: refusal } }, { status: 400 }))
        : okResponse(),
    );
    render(<UIThemeSettings userID="user-1" userRole="Admin" accessToken="sk-test" />);

    chooseFile("Custom Favicon URL", new File(["text"], "notes.txt", { type: "text/plain" }));

    await waitFor(() => expect(toast.fromError).toHaveBeenCalledWith(expect.objectContaining({ message: refusal })));
    expect(screen.getByPlaceholderText(FAVICON_PLACEHOLDER)).toHaveValue("");
    expect(toast.success).not.toHaveBeenCalled();
  });

  it("should hold Save and Reset until an upload in flight has finished", async () => {
    uploads.available = true;
    let finishUpload: (response: Response) => void = () => undefined;
    fetchMock.mockImplementation((url) =>
      String(url).endsWith("/upload/ui_theme_asset")
        ? new Promise<Response>((resolve) => {
            finishUpload = resolve;
          })
        : okResponse(),
    );
    render(<UIThemeSettings userID="user-1" userRole="Admin" accessToken="sk-test" />);

    chooseFile("Custom Logo URL", new File(["logo"], "logo.png", { type: "image/png" }));

    await waitFor(() => expect(screen.getByRole("button", { name: "Save Changes" })).toBeDisabled());
    expect(screen.getByRole("button", { name: "Reset to Default" })).toBeDisabled();

    finishUpload(Response.json({ reference: REFERENCE, media_type: "image/png", size_bytes: 4 }));

    await waitFor(() => expect(screen.getByRole("button", { name: "Save Changes" })).toBeEnabled());
    expect(screen.getByRole("button", { name: "Reset to Default" })).toBeEnabled();
    expect(await screen.findByDisplayValue("Uploaded image")).toBeInTheDocument();
  });
});
