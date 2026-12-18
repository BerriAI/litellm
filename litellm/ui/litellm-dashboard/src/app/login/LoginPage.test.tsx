import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { fireEvent, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { renderWithProviders, testQueryClient } from "@/../tests/test-utils";
import LoginPage from "./LoginPage";
import { toast } from "@/lib/toast";

const mockPush = vi.fn();
const mockReplace = vi.fn();
const mockAssignDocument = vi.fn();
const mockReplaceDocument = vi.fn();
const mockMutate = vi.fn();
const mockSelectWorker = vi.fn();
const mockDisconnectFromWorker = vi.fn();
const onUrlUpdate = vi.fn();
let mockWorkers: { worker_id: string; name: string; url: string }[] = [];

function renderLoginPage() {
  return renderWithProviders(<LoginPage />, {
    searchParams: window.location.search,
    onUrlUpdate,
    resetUrlUpdateQueueOnMount: false,
  });
}

vi.mock("next/navigation", () => ({
  useRouter: vi.fn(() => ({
    push: mockPush,
    replace: mockReplace,
  })),
}));

vi.mock("@/app/(dashboard)/hooks/uiConfig/useUIConfig", () => ({
  useUIConfig: vi.fn(),
}));

vi.mock("@/utils/cookieUtils", () => ({
  clearTokenCookies: vi.fn(),
  getCookieFromDocument: vi.fn(),
}));

vi.mock("@/utils/jwtUtils", () => ({
  isJwtExpired: vi.fn(),
}));

vi.mock("@/components/networking", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/components/networking")>();
  return {
    ...actual,
    getProxyBaseUrl: vi.fn().mockReturnValue("http://localhost:4000"),
    getServingProxyBaseUrl: vi.fn().mockReturnValue("http://localhost:4000"),
    switchToWorkerUrl: vi.fn(),
    exchangeLoginCode: vi.fn(),
  };
});

vi.mock("@/app/(dashboard)/hooks/login/useLogin", () => ({
  useLogin: vi.fn(() => ({
    mutate: mockMutate,
    isPending: false,
    error: null,
  })),
}));

vi.mock("@/hooks/useWorker", () => ({
  useWorker: vi.fn(() => ({
    isControlPlane: false,
    workers: mockWorkers,
    selectedWorkerId: null,
    selectedWorker: null,
    selectWorker: mockSelectWorker,
    disconnectFromWorker: mockDisconnectFromWorker,
  })),
}));

vi.mock("@/utils/workerSessions", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/utils/workerSessions")>();
  return {
    ...actual,
    workerSessionRequest: vi.fn(),
  };
});

import { useUIConfig } from "@/app/(dashboard)/hooks/uiConfig/useUIConfig";
import { clearTokenCookies, getCookieFromDocument } from "@/utils/cookieUtils";
import { isJwtExpired } from "@/utils/jwtUtils";
import { exchangeLoginCode, getProxyBaseUrl, switchToWorkerUrl } from "@/components/networking";
import {
  adoptWorkerSelection,
  confirmWorkerRoute,
  storeActiveOnlyWorkerSession,
  workerSessionRequest,
} from "@/utils/workerSessions";

describe("LoginPage", () => {
  const originalLocation = window.location;

  beforeEach(() => {
    testQueryClient.clear();
    vi.clearAllMocks();
    vi.mocked(getProxyBaseUrl).mockReturnValue("http://localhost:4000");
    mockPush.mockClear();
    mockReplace.mockClear();
    mockMutate.mockReset();
    Object.defineProperty(window, "location", {
      value: { ...originalLocation, assign: mockAssignDocument, replace: mockReplaceDocument },
      writable: true,
    });
    document.cookie = "litellm_return_url=; Max-Age=0; Path=/";
  });

  afterEach(() => {
    Object.defineProperty(window, "location", { value: originalLocation, writable: true });
    document.cookie = "litellm_return_url=; Max-Age=0; Path=/";
  });

  it("should render", async () => {
    (useUIConfig as ReturnType<typeof vi.fn>).mockReturnValue({
      data: {
        auto_redirect_to_sso: false,
        server_root_path: "/",
        proxy_base_url: null,
        sso_configured: false,
      },
      isLoading: false,
    });
    (getCookieFromDocument as ReturnType<typeof vi.fn>).mockReturnValue(null);

    renderLoginPage();

    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "Login" })).toBeInTheDocument();
    });
  });

  it("loads a fresh dashboard document when jwt is valid", async () => {
    const validToken = "valid-token";
    (useUIConfig as ReturnType<typeof vi.fn>).mockReturnValue({
      data: {
        auto_redirect_to_sso: false,
        server_root_path: "/",
        proxy_base_url: null,
        sso_configured: false,
      },
      isLoading: false,
    });
    (getCookieFromDocument as ReturnType<typeof vi.fn>).mockReturnValue(validToken);
    (isJwtExpired as ReturnType<typeof vi.fn>).mockReturnValue(false);

    renderLoginPage();

    await waitFor(() => {
      expect(mockReplaceDocument).toHaveBeenCalledWith(new URL("/ui", window.location.origin).href);
    });
  });

  it.each([null, "/ui/?page=usage"])(
    "navigates the document to SSO automatically with return URL %s",
    async (returnUrl) => {
      if (returnUrl) {
        document.cookie = `litellm_return_url=${encodeURIComponent(returnUrl)}; Path=/`;
      }
      const invalidToken = "invalid-token";
      (useUIConfig as ReturnType<typeof vi.fn>).mockReturnValue({
        data: {
          auto_redirect_to_sso: true,
          server_root_path: "/",
          proxy_base_url: null,
          sso_configured: true,
        },
        isLoading: false,
      });
      (getCookieFromDocument as ReturnType<typeof vi.fn>).mockReturnValue(invalidToken);
      (isJwtExpired as ReturnType<typeof vi.fn>).mockReturnValue(true);

      renderLoginPage();

      await waitFor(() => {
        expect(mockAssignDocument).toHaveBeenCalledWith(
          `http://localhost:4000/sso/key/generate${returnUrl ? `?redirect_to=${encodeURIComponent(returnUrl)}` : ""}`,
        );
      });
      expect(mockPush).not.toHaveBeenCalled();
    },
  );

  it("should not call router when jwt is invalid and auto_redirect_to_sso is false", async () => {
    const invalidToken = "invalid-token";
    (useUIConfig as ReturnType<typeof vi.fn>).mockReturnValue({
      data: {
        auto_redirect_to_sso: false,
        server_root_path: "/",
        proxy_base_url: null,
        sso_configured: false,
      },
      isLoading: false,
    });
    (getCookieFromDocument as ReturnType<typeof vi.fn>).mockReturnValue(invalidToken);
    (isJwtExpired as ReturnType<typeof vi.fn>).mockReturnValue(true);

    renderLoginPage();

    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "Login" })).toBeInTheDocument();
    });

    expect(mockPush).not.toHaveBeenCalled();
    expect(mockReplace).not.toHaveBeenCalled();
  });

  it("should send user to dashboard when jwt is valid even if auto_redirect_to_sso is true", async () => {
    const validToken = "valid-token";
    (useUIConfig as ReturnType<typeof vi.fn>).mockReturnValue({
      data: {
        auto_redirect_to_sso: true,
        server_root_path: "/",
        proxy_base_url: null,
        sso_configured: true,
      },
      isLoading: false,
    });
    (getCookieFromDocument as ReturnType<typeof vi.fn>).mockReturnValue(validToken);
    (isJwtExpired as ReturnType<typeof vi.fn>).mockReturnValue(false);

    renderLoginPage();

    await waitFor(() => {
      expect(mockReplaceDocument).toHaveBeenCalledWith(new URL("/ui", window.location.origin).href);
    });

    expect(mockPush).not.toHaveBeenCalled();
  });

  it("should show alert when admin_ui_disabled is true", async () => {
    (useUIConfig as ReturnType<typeof vi.fn>).mockReturnValue({
      data: {
        admin_ui_disabled: true,
        server_root_path: "/",
        proxy_base_url: null,
        sso_configured: false,
      },
      isLoading: false,
    });
    (getCookieFromDocument as ReturnType<typeof vi.fn>).mockReturnValue(null);

    renderLoginPage();

    await waitFor(() => {
      expect(screen.getByRole("alert")).toBeInTheDocument();
      expect(screen.getByText("Admin UI Disabled")).toBeInTheDocument();
    });

    expect(mockPush).not.toHaveBeenCalled();
    expect(mockReplace).not.toHaveBeenCalled();
  });

  it("loads the logo from the proxy so a custom UI_LOGO_PATH logo is shown", async () => {
    (useUIConfig as ReturnType<typeof vi.fn>).mockReturnValue({
      data: { auto_redirect_to_sso: false, server_root_path: "/", proxy_base_url: null, sso_configured: false },
      isLoading: false,
    });
    (getCookieFromDocument as ReturnType<typeof vi.fn>).mockReturnValue(null);

    renderLoginPage();

    const [lightLogo, darkLogo] = await screen.findAllByAltText("LiteLLM");
    expect(lightLogo).toHaveAttribute("src", "http://localhost:4000/get_image");
    expect(darkLogo).toHaveAttribute("src", "http://localhost:4000/get_image?theme=dark");
  });

  it("loads the logo from the proxy that served the page, even when a worker is selected", async () => {
    (useUIConfig as ReturnType<typeof vi.fn>).mockReturnValue({
      data: {
        auto_redirect_to_sso: false,
        server_root_path: "/",
        proxy_base_url: null,
        sso_configured: false,
        is_control_plane: true,
      },
      isLoading: false,
    });
    (getCookieFromDocument as ReturnType<typeof vi.fn>).mockReturnValue(null);
    vi.mocked(getProxyBaseUrl).mockReturnValue("http://worker.example:4000");

    renderLoginPage();

    const [lightLogo, darkLogo] = await screen.findAllByAltText("LiteLLM");
    expect(lightLogo).toHaveAttribute("src", "http://localhost:4000/get_image");
    expect(darkLogo).toHaveAttribute("src", "http://localhost:4000/get_image?theme=dark");
  });

  it("falls back to the bundled logo when the proxy logo fails to load", async () => {
    (useUIConfig as ReturnType<typeof vi.fn>).mockReturnValue({
      data: { auto_redirect_to_sso: false, server_root_path: "/", proxy_base_url: null, sso_configured: false },
      isLoading: false,
    });
    (getCookieFromDocument as ReturnType<typeof vi.fn>).mockReturnValue(null);

    renderLoginPage();

    const [lightLogo, darkLogo] = await screen.findAllByAltText("LiteLLM");
    fireEvent.error(lightLogo);
    fireEvent.error(darkLogo);

    expect(lightLogo).toHaveAttribute("src", expect.stringMatching(/assets\/logos\/litellm_logo\.png$/));
    expect(darkLogo).toHaveAttribute("src", expect.stringMatching(/assets\/logos\/litellm_logo_dark\.png$/));
  });

  it("should show Login with SSO button when sso_configured is true", async () => {
    (useUIConfig as ReturnType<typeof vi.fn>).mockReturnValue({
      data: {
        auto_redirect_to_sso: false,
        server_root_path: "/",
        proxy_base_url: null,
        sso_configured: true,
      },
      isLoading: false,
    });
    (getCookieFromDocument as ReturnType<typeof vi.fn>).mockReturnValue(null);
    (isJwtExpired as ReturnType<typeof vi.fn>).mockReturnValue(true);

    renderLoginPage();

    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "Login" })).toBeInTheDocument();
    });

    expect(screen.getByRole("button", { name: "Login with SSO" })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Login with SSO" }));
    expect(mockAssignDocument).toHaveBeenCalledWith(
      `http://localhost:4000/sso/key/generate?return_to=${encodeURIComponent(`${window.location.origin}/ui/login/`)}`,
    );
    expect(mockPush).not.toHaveBeenCalled();
  });

  it("should show disabled Login with SSO button with popover when sso_configured is false", async () => {
    (useUIConfig as ReturnType<typeof vi.fn>).mockReturnValue({
      data: {
        auto_redirect_to_sso: false,
        server_root_path: "/",
        proxy_base_url: null,
        sso_configured: false,
      },
      isLoading: false,
    });
    (getCookieFromDocument as ReturnType<typeof vi.fn>).mockReturnValue(null);
    (isJwtExpired as ReturnType<typeof vi.fn>).mockReturnValue(true);

    renderLoginPage();

    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "Login" })).toBeInTheDocument();
    });

    const ssoButton = screen.getByRole("button", { name: "Login with SSO" });
    expect(ssoButton).toBeInTheDocument();
    expect(ssoButton).toBeDisabled();
  });

  describe("post-login document navigation", () => {
    beforeEach(() => {
      vi.mocked(useUIConfig).mockReturnValue({
        data: { auto_redirect_to_sso: false, server_root_path: "/", proxy_base_url: null, sso_configured: false },
        isLoading: false,
      } as ReturnType<typeof useUIConfig>);
      vi.mocked(getCookieFromDocument).mockReturnValue(null);
      vi.mocked(isJwtExpired).mockReturnValue(true);
    });

    it.each([
      [null, "/ui/?login=success"],
      ["/ui/teams/?tab=all", "/ui/teams/?tab=all"],
      ["https://untrusted.example/ui/", "/ui/?login=success"],
      ["/\\attacker.example/ui/", "/ui/?login=success"],
      ["/\t/attacker.example/ui/", "/ui/?login=success"],
      ["javascript://localhost/%0Aalert(1)", "/ui/?login=success"],
    ])("loads the dashboard document after password login with return URL %s", async (returnUrl, expectedUrl) => {
      if (returnUrl) document.cookie = `litellm_return_url=${encodeURIComponent(returnUrl)}; Path=/`;
      mockMutate.mockImplementation((_input, options) => options.onSuccess({ redirect_url: "/ui/?login=success" }));
      renderLoginPage();
      await screen.findByRole("heading", { name: "Login" });
      fireEvent.change(screen.getByLabelText("Username"), { target: { value: "admin" } });
      fireEvent.change(screen.getByLabelText("Password"), { target: { value: "test-password" } });
      fireEvent.click(screen.getByRole("button", { name: "Login", exact: true }));

      await waitFor(() =>
        expect(mockAssignDocument).toHaveBeenCalledWith(new URL(expectedUrl, window.location.origin).href),
      );
      expect(mockPush).not.toHaveBeenCalled();
    });

    it("replaces the login document after SSO code exchange succeeds", async () => {
      window.location.search = "?code=single-use-code";
      vi.mocked(exchangeLoginCode).mockResolvedValue("session-jwt");
      renderLoginPage();

      await waitFor(() => expect(mockReplaceDocument).toHaveBeenCalledWith("/ui/?login=success"));
      expect(exchangeLoginCode).toHaveBeenCalledWith("single-use-code", null);
      expect(onUrlUpdate).toHaveBeenCalledBefore(vi.mocked(exchangeLoginCode));
      expect(onUrlUpdate).toHaveBeenCalledWith(expect.objectContaining({ queryString: "" }));
      expect(mockReplace).not.toHaveBeenCalled();
    });

    it.each(["https://untrusted.example/ui/", "javascript://localhost/%0Aalert(1)"])(
      "rejects an unsafe server-provided login redirect %j",
      async (redirectUrl) => {
        mockMutate.mockImplementation((_input, options) => options.onSuccess({ redirect_url: redirectUrl }));
        renderLoginPage();
        await screen.findByRole("heading", { name: "Login" });
        fireEvent.change(screen.getByLabelText("Username"), { target: { value: "admin" } });
        fireEvent.change(screen.getByLabelText("Password"), { target: { value: "test-password" } });
        fireEvent.click(screen.getByRole("button", { name: "Login", exact: true }));

        await waitFor(() => expect(mockAssignDocument).toHaveBeenCalledWith("/ui"));
      },
    );

    it("replaces the login document with a valid return URL for an existing session", async () => {
      document.cookie = `litellm_return_url=${encodeURIComponent("/ui/teams/")}; Path=/`;
      vi.mocked(getCookieFromDocument).mockReturnValue("valid-session");
      vi.mocked(isJwtExpired).mockReturnValue(false);
      renderLoginPage();

      await waitFor(() =>
        expect(mockReplaceDocument).toHaveBeenCalledWith(new URL("/ui/teams/", window.location.origin).href),
      );
      expect(mockReplace).not.toHaveBeenCalled();
    });

    it.each(["/\\attacker.example/ui/", "javascript://localhost/%0Aalert(1)"])(
      "keeps an existing session on the dashboard for unsafe return URL %j",
      async (returnUrl) => {
        window.location.search = `?redirect_to=${encodeURIComponent(returnUrl)}`;
        vi.mocked(getCookieFromDocument).mockReturnValue("valid-session");
        vi.mocked(isJwtExpired).mockReturnValue(false);
        renderLoginPage();

        await waitFor(() =>
          expect(mockReplaceDocument).toHaveBeenCalledWith(new URL("/ui", window.location.origin).href),
        );
      },
    );
  });

  describe("URL ?token= legacy path is rejected (security regression test)", () => {
    const originalLocation = window.location;

    beforeEach(() => {
      Object.defineProperty(window, "location", {
        value: {
          ...window.location,
          href: "http://localhost:3000/ui/login?token=attacker.jwt.value",
          pathname: "/ui/login",
          search: "?token=attacker.jwt.value",
        },
        writable: true,
      });
      document.cookie = "token=; expires=Thu, 01 Jan 1970 00:00:00 GMT; path=/; SameSite=Lax";
    });

    afterEach(() => {
      Object.defineProperty(window, "location", {
        value: originalLocation,
        writable: true,
      });
    });

    it("must not set a token cookie or redirect to /ui/?login=success when ?token= is in the URL", async () => {
      (useUIConfig as ReturnType<typeof vi.fn>).mockReturnValue({
        data: {
          auto_redirect_to_sso: false,
          server_root_path: "/",
          proxy_base_url: null,
          sso_configured: false,
        },
        isLoading: false,
      });
      (getCookieFromDocument as ReturnType<typeof vi.fn>).mockReturnValue(null);
      (isJwtExpired as ReturnType<typeof vi.fn>).mockReturnValue(false);

      renderLoginPage();

      await waitFor(() => {
        expect(screen.getByRole("heading", { name: "Login" })).toBeInTheDocument();
      });

      expect(document.cookie).not.toContain("token=attacker.jwt.value");
      expect(mockReplaceDocument).not.toHaveBeenCalledWith("/ui/?login=success");
    });

    it("must not overwrite an existing valid session cookie when ?token= is in the URL", async () => {
      (useUIConfig as ReturnType<typeof vi.fn>).mockReturnValue({
        data: {
          auto_redirect_to_sso: false,
          server_root_path: "/",
          proxy_base_url: null,
          sso_configured: false,
        },
        isLoading: false,
      });
      (getCookieFromDocument as ReturnType<typeof vi.fn>).mockReturnValue("legitimate-session-jwt");
      (isJwtExpired as ReturnType<typeof vi.fn>).mockReturnValue(false);

      renderLoginPage();

      await waitFor(() => {
        expect(mockReplaceDocument).toHaveBeenCalledWith(new URL("/ui", window.location.origin).href);
      });

      expect(document.cookie).not.toContain("token=attacker.jwt.value");
      expect(mockReplaceDocument).not.toHaveBeenCalledWith("/ui/?login=success");
    });
  });

  describe("worker SSO and binding", () => {
    const setLoginSearch = (search: string) => {
      Object.defineProperty(window, "location", {
        value: {
          ...originalLocation,
          pathname: "/ui/login",
          search,
          href: `http://localhost:3000/ui/login${search}`,
          assign: mockAssignDocument,
          replace: mockReplaceDocument,
        },
        writable: true,
        configurable: true,
      });
    };

    beforeEach(() => {
      sessionStorage.clear();
      mockWorkers = [];
      mockSelectWorker.mockImplementation((id: string) => {
        const worker = mockWorkers.find((entry) => entry.worker_id === id);
        if (!worker) return;
        sessionStorage.setItem("litellm_selected_worker_id", id);
        sessionStorage.setItem("litellm_worker_url", worker.url);
        switchToWorkerUrl(worker.url);
      });
      (getCookieFromDocument as ReturnType<typeof vi.fn>).mockReturnValue(null);
      (isJwtExpired as ReturnType<typeof vi.fn>).mockReturnValue(true);
      vi.mocked(exchangeLoginCode).mockReset();
      setLoginSearch("");
    });

    it("does not exchange an SSO code when the selected worker URL changed during sign-in", async () => {
      sessionStorage.setItem("litellm_selected_worker_id", "worker-a");
      sessionStorage.setItem("litellm_worker_url", "https://old-worker.example");
      mockWorkers = [{ worker_id: "worker-a", name: "Worker A", url: "https://worker.example" }];
      (useUIConfig as ReturnType<typeof vi.fn>).mockReturnValue({
        data: { is_control_plane: true, workers: mockWorkers, sso_configured: true },
        isLoading: false,
      });
      setLoginSearch("?login=success&code=test-code");

      renderLoginPage();

      expect(await screen.findByRole("button", { name: "Login with SSO" })).toBeVisible();
      expect(mockDisconnectFromWorker).toHaveBeenCalled();
      await waitFor(() =>
        expect(onUrlUpdate).toHaveBeenCalledWith(expect.objectContaining({ queryString: "?login=success" })),
      );
      expect(exchangeLoginCode).not.toHaveBeenCalled();
    });

    it("keeps a worker SSO code for retry when discovery fails", async () => {
      const showError = vi.spyOn(toast, "error").mockImplementation(() => undefined);
      sessionStorage.setItem("litellm_selected_worker_id", "worker-a");
      sessionStorage.setItem("litellm_worker_url", "https://worker.example");
      vi.mocked(useUIConfig).mockReturnValue({ data: undefined, isLoading: false, isError: true } as ReturnType<
        typeof useUIConfig
      >);
      vi.mocked(exchangeLoginCode).mockReturnValueOnce(Promise.withResolvers<string>().promise);
      setLoginSearch("?login=success&code=test-code");

      renderLoginPage();

      expect(exchangeLoginCode).not.toHaveBeenCalled();
      expect(await screen.findByRole("heading", { name: "Login" })).toBeVisible();
      expect(showError).toHaveBeenCalledWith("Service Unavailable");
      expect(window.location.search).toBe("?login=success&code=test-code");
      expect(mockDisconnectFromWorker).not.toHaveBeenCalled();
    });

    it.each([false, undefined])(
      "clears stale worker context and code on SSO callback when deployment is not a control plane (is_control_plane: %s)",
      async (isControlPlane) => {
        const showError = vi.spyOn(toast, "error").mockImplementation(() => undefined);
        sessionStorage.setItem("litellm_selected_worker_id", "worker-a");
        sessionStorage.setItem("litellm_worker_url", "https://worker.example");
        mockDisconnectFromWorker.mockImplementation(() => {
          sessionStorage.removeItem("litellm_selected_worker_id");
          sessionStorage.removeItem("litellm_worker_url");
        });
        vi.mocked(useUIConfig).mockReturnValue({
          data: { is_control_plane: isControlPlane, workers: [], sso_configured: true },
          isLoading: false,
          isSuccess: true,
        } as ReturnType<typeof useUIConfig>);
        setLoginSearch("?worker=worker-a&code=stale-code&notice=1");
        const user = userEvent.setup();
        renderLoginPage();

        const login = await screen.findByRole("button", { name: "Login" });
        expect(login).toBeEnabled();
        expect(screen.getByRole("button", { name: "Login with SSO" })).toBeEnabled();
        expect(mockDisconnectFromWorker).toHaveBeenCalled();
        expect(showError).toHaveBeenCalledWith("Service Unavailable");
        expect(exchangeLoginCode).not.toHaveBeenCalled();
        await waitFor(() =>
          expect(onUrlUpdate).toHaveBeenCalledWith(expect.objectContaining({ queryString: "?notice=1" })),
        );

        fireEvent.change(screen.getByLabelText("Username"), { target: { value: "admin" } });
        fireEvent.change(screen.getByLabelText("Password"), { target: { value: "test-password" } });
        await user.click(login);

        expect(mockMutate.mock.calls[0][0]).toStrictEqual({
          username: "admin",
          password: "test-password",
          useV3: false,
        });
      },
    );

    it("clears a removed worker hint and code on SSO callback when another worker remains registered", async () => {
      const showError = vi.spyOn(toast, "error").mockImplementation(() => undefined);
      mockWorkers = [{ worker_id: "worker-b", name: "Worker B", url: "https://worker-b.example" }];
      sessionStorage.setItem("litellm_selected_worker_id", "worker-a");
      sessionStorage.setItem("litellm_worker_url", "https://worker-a.example");
      mockDisconnectFromWorker.mockImplementation(() => {
        sessionStorage.removeItem("litellm_selected_worker_id");
        sessionStorage.removeItem("litellm_worker_url");
      });
      vi.mocked(useUIConfig).mockReturnValue({
        data: { is_control_plane: true, workers: mockWorkers, sso_configured: true },
        isLoading: false,
        isSuccess: true,
      } as ReturnType<typeof useUIConfig>);
      setLoginSearch("?worker=worker-a&code=stale-code&notice=1");
      renderLoginPage();

      expect(await screen.findByRole("button", { name: "Login" })).toBeEnabled();
      expect(screen.getByRole("button", { name: "Login with SSO" })).toBeEnabled();
      expect(screen.getByRole("combobox", { name: "Worker" })).toHaveTextContent("Choose a worker to connect to");
      expect(mockDisconnectFromWorker).toHaveBeenCalled();
      expect(showError).toHaveBeenCalledWith("Service Unavailable");
      expect(exchangeLoginCode).not.toHaveBeenCalled();
      await waitFor(() =>
        expect(onUrlUpdate).toHaveBeenCalledWith(expect.objectContaining({ queryString: "?notice=1" })),
      );
    });

    it("blocks password login to the control plane when worker discovery fails with a stored worker", async () => {
      const showError = vi.spyOn(toast, "error").mockImplementation(() => undefined);
      sessionStorage.setItem("litellm_selected_worker_id", "worker-a");
      sessionStorage.setItem("litellm_worker_url", "https://worker.example");
      vi.mocked(useUIConfig).mockReturnValue({ data: undefined, isLoading: false, isError: true } as ReturnType<
        typeof useUIConfig
      >);

      renderLoginPage();

      expect(await screen.findByRole("button", { name: "Login" })).toBeDisabled();
      expect(screen.getByText("Service Unavailable")).toBeVisible();
      fireEvent.change(screen.getByLabelText("Username"), { target: { value: "admin" } });
      fireEvent.change(screen.getByLabelText("Password"), { target: { value: "test-password" } });
      fireEvent.submit(screen.getByLabelText("Password"));

      await waitFor(() => expect(showError).toHaveBeenCalledWith("Service Unavailable"));
      expect(mockMutate).not.toHaveBeenCalled();
    });

    it.each([false, true])("clears a removed worker after discovery (other workers: %s)", async (hasOtherWorkers) => {
      if (hasOtherWorkers) {
        mockWorkers = [{ worker_id: "worker-b", name: "Worker B", url: "https://worker-b.example" }];
      }
      vi.mocked(useUIConfig).mockReturnValue({
        data: { is_control_plane: hasOtherWorkers, workers: mockWorkers, sso_configured: true },
        isLoading: false,
        isSuccess: true,
      } as ReturnType<typeof useUIConfig>);
      setLoginSearch("?worker=worker-a&notice=1");
      const user = userEvent.setup();
      renderLoginPage();

      const login = await screen.findByRole("button", { name: "Login" });
      expect(login).toBeEnabled();
      expect(screen.getByRole("button", { name: "Login with SSO" })).toBeEnabled();
      await waitFor(() =>
        expect(onUrlUpdate).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ queryString: "?notice=1" })),
      );
      if (hasOtherWorkers) {
        expect(screen.getByRole("combobox", { name: "Worker" })).toHaveTextContent("Choose a worker to connect to");
      } else {
        expect(screen.queryByRole("combobox", { name: "Worker" })).not.toBeInTheDocument();
      }
      fireEvent.change(screen.getByLabelText("Username"), { target: { value: "admin" } });
      fireEvent.change(screen.getByLabelText("Password"), { target: { value: "test-password" } });
      await user.click(login);

      expect(mockMutate.mock.calls[0][0]).toStrictEqual({
        username: "admin",
        password: "test-password",
        useV3: false,
      });
      expect(mockSelectWorker).not.toHaveBeenCalled();
    });

    it("preserves a still-registered stored worker binding when a stale worker query param is discarded", async () => {
      mockWorkers = [{ worker_id: "worker-b", name: "Worker B", url: "https://worker-b.example" }];
      sessionStorage.setItem("litellm_selected_worker_id", "worker-b");
      sessionStorage.setItem("litellm_worker_url", "https://worker-b.example");
      vi.mocked(useUIConfig).mockReturnValue({
        data: { is_control_plane: true, workers: mockWorkers, sso_configured: true },
        isLoading: false,
        isSuccess: true,
      } as ReturnType<typeof useUIConfig>);
      setLoginSearch("?worker=worker-a&notice=1");

      renderLoginPage();

      expect(await screen.findByRole("button", { name: "Login" })).toBeEnabled();
      expect(screen.getByRole("combobox", { name: "Worker" })).toHaveTextContent("Worker B");
      expect(mockDisconnectFromWorker).not.toHaveBeenCalled();
      expect(sessionStorage.getItem("litellm_selected_worker_id")).toBe("worker-b");
      expect(sessionStorage.getItem("litellm_worker_url")).toBe("https://worker-b.example");
      await waitFor(() =>
        expect(onUrlUpdate).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ queryString: "?notice=1" })),
      );
    });

    it("retains saved worker sessions when opening a control-plane login URL with a worker query param", async () => {
      mockWorkers = [{ worker_id: "worker-b", name: "Worker B", url: "https://worker-b.example" }];
      vi.mocked(useUIConfig).mockReturnValue({
        data: { is_control_plane: true, workers: mockWorkers, sso_configured: true },
        isLoading: false,
        isSuccess: true,
      } as ReturnType<typeof useUIConfig>);
      setLoginSearch("?worker=worker-b");

      renderLoginPage();

      expect(await screen.findByRole("button", { name: "Login" })).toBeEnabled();
      expect(clearTokenCookies).toHaveBeenCalledWith(true);
    });

    it("opens the dashboard for an active non-loopback HTTP login without probing the worker", async () => {
      const url = "http://worker.example";
      mockWorkers = [{ worker_id: "worker-a", name: "Worker A", url }];
      sessionStorage.setItem("litellm_selected_worker_id", "worker-a");
      sessionStorage.setItem("litellm_worker_url", url);
      adoptWorkerSelection();
      confirmWorkerRoute();
      storeActiveOnlyWorkerSession("worker-a", { url, token: "worker-token" });
      vi.mocked(isJwtExpired).mockReturnValue(false);
      vi.mocked(useUIConfig).mockReturnValue({
        data: { is_control_plane: true, workers: mockWorkers, sso_configured: true },
        isLoading: false,
        isSuccess: true,
      } as ReturnType<typeof useUIConfig>);

      renderLoginPage();

      await waitFor(() =>
        expect(mockReplaceDocument).toHaveBeenCalledWith(new URL("/ui", window.location.origin).href),
      );
      expect(workerSessionRequest).not.toHaveBeenCalled();
    });

    it.each([
      ["rejected", true],
      ["forbidden", false],
    ] as const)(
      "stays on login when saved worker session validation returns %s (clears session: %s)",
      async (validationResult, shouldClearSession) => {
        mockWorkers = [{ worker_id: "worker-a", name: "Worker A", url: "https://worker.example" }];
        sessionStorage.setItem("litellm_selected_worker_id", "worker-a");
        sessionStorage.setItem("litellm_worker_url", "https://worker.example");
        const storedSessions = JSON.stringify({
          "worker-a": { url: "https://worker.example", token: "saved-worker-jwt" },
        });
        sessionStorage.setItem("litellm_worker_sessions", storedSessions);
        adoptWorkerSelection();
        confirmWorkerRoute();
        vi.mocked(isJwtExpired).mockReturnValue(false);
        vi.mocked(workerSessionRequest).mockResolvedValueOnce(validationResult);
        vi.mocked(useUIConfig).mockReturnValue({
          data: { is_control_plane: true, workers: mockWorkers, sso_configured: true },
          isLoading: false,
          isSuccess: true,
        } as ReturnType<typeof useUIConfig>);

        renderLoginPage();

        expect(await screen.findByRole("button", { name: "Login" })).toBeEnabled();
        expect(workerSessionRequest).toHaveBeenCalledWith(
          { url: "https://worker.example", token: "saved-worker-jwt" },
          "validate",
        );
        expect(mockReplaceDocument).not.toHaveBeenCalled();
        expect(sessionStorage.getItem("litellm_worker_sessions")).toBe(shouldClearSession ? null : storedSessions);
      },
    );

    it("still exchanges a non-worker SSO code when discovery fails", async () => {
      vi.mocked(useUIConfig).mockReturnValue({ data: undefined, isLoading: false, isError: true } as ReturnType<
        typeof useUIConfig
      >);
      vi.mocked(exchangeLoginCode).mockReturnValueOnce(Promise.withResolvers<string>().promise);
      setLoginSearch("?login=success&code=standalone-code");

      renderLoginPage();

      await waitFor(() => expect(exchangeLoginCode).toHaveBeenCalledExactlyOnceWith("standalone-code", null));
    });

    it("exchanges an SSO code on a control plane when no worker is selected", async () => {
      const showError = vi.spyOn(toast, "error").mockImplementation(() => undefined);
      mockWorkers = [{ worker_id: "worker-a", name: "Worker A", url: "https://worker.example" }];
      (useUIConfig as ReturnType<typeof vi.fn>).mockReturnValue({
        data: { is_control_plane: true, workers: mockWorkers, sso_configured: true },
        isLoading: false,
      });
      vi.mocked(exchangeLoginCode).mockReturnValueOnce(Promise.withResolvers<string>().promise);
      setLoginSearch("?login=success&code=cp-code");

      renderLoginPage();

      await waitFor(() => expect(exchangeLoginCode).toHaveBeenCalledExactlyOnceWith("cp-code", null));
      expect(mockDisconnectFromWorker).not.toHaveBeenCalled();
      expect(showError).not.toHaveBeenCalled();
    });

    it("rejects an SSO code on a control plane when a worker param has no stored worker binding", async () => {
      const showError = vi.spyOn(toast, "error").mockImplementation(() => undefined);
      mockWorkers = [{ worker_id: "worker-a", name: "Worker A", url: "https://worker.example" }];
      (useUIConfig as ReturnType<typeof vi.fn>).mockReturnValue({
        data: { is_control_plane: true, workers: mockWorkers, sso_configured: true },
        isLoading: false,
      });
      setLoginSearch("?worker=worker-a&code=worker-code");

      renderLoginPage();

      expect(await screen.findByRole("button", { name: "Login with SSO" })).toBeVisible();
      expect(mockDisconnectFromWorker).toHaveBeenCalled();
      expect(showError).toHaveBeenCalledWith("Service Unavailable");
      expect(exchangeLoginCode).not.toHaveBeenCalled();
    });

    it("exchanges a one-time SSO code only once when uiConfig updates while the exchange is in flight", async () => {
      const deferred = Promise.withResolvers<string>();
      mockWorkers = [{ worker_id: "worker-a", name: "Worker A", url: "https://worker.example" }];
      sessionStorage.setItem("litellm_selected_worker_id", "worker-a");
      sessionStorage.setItem("litellm_worker_url", "https://worker.example");
      vi.mocked(useUIConfig).mockReturnValue({
        data: { is_control_plane: true, workers: mockWorkers, sso_configured: true },
        isLoading: false,
      } as ReturnType<typeof useUIConfig>);
      vi.mocked(exchangeLoginCode).mockReturnValueOnce(deferred.promise);
      setLoginSearch("?login=success&code=once-code");

      const { rerender } = renderLoginPage();
      await waitFor(() =>
        expect(exchangeLoginCode).toHaveBeenCalledExactlyOnceWith("once-code", "https://worker.example"),
      );

      vi.mocked(useUIConfig).mockReturnValue({
        data: { is_control_plane: true, workers: [...mockWorkers], sso_configured: true },
        isLoading: false,
      } as ReturnType<typeof useUIConfig>);
      rerender(<LoginPage />);

      expect(exchangeLoginCode).toHaveBeenCalledTimes(1);
      expect(mockDisconnectFromWorker).not.toHaveBeenCalled();
    });

    it("surfaces an error and keeps the worker binding when worker SSO code exchange fails", async () => {
      const showError = vi.spyOn(toast, "error").mockImplementation(() => undefined);
      mockWorkers = [{ worker_id: "worker-a", name: "Worker A", url: "https://worker.example" }];
      sessionStorage.setItem("litellm_selected_worker_id", "worker-a");
      sessionStorage.setItem("litellm_worker_url", "https://worker.example");
      vi.mocked(useUIConfig).mockReturnValue({
        data: { is_control_plane: true, workers: mockWorkers, sso_configured: true },
        isLoading: false,
        isSuccess: true,
      } as ReturnType<typeof useUIConfig>);
      vi.mocked(exchangeLoginCode).mockRejectedValueOnce(new Error("SSO exchange failed"));
      setLoginSearch("?code=failed-code");

      renderLoginPage();

      expect(await screen.findByText("SSO exchange failed")).toBeVisible();
      expect(showError).toHaveBeenCalledWith("SSO exchange failed");
      expect(mockDisconnectFromWorker).not.toHaveBeenCalled();
      expect(sessionStorage.getItem("litellm_selected_worker_id")).toBe("worker-a");
      expect(sessionStorage.getItem("litellm_worker_url")).toBe("https://worker.example");
      expect(screen.getByRole("button", { name: "Login" })).toBeEnabled();
      expect(screen.getByRole("button", { name: "Login with SSO" })).toBeEnabled();
      expect(screen.getByRole("combobox", { name: "Worker" })).toHaveTextContent("Worker A");
    });

    it("reauthenticates to the saved worker from login without a worker parameter", async () => {
      const user = userEvent.setup();
      const url = "https://worker.example";
      mockWorkers = [{ worker_id: "worker-a", name: "Worker A", url }];
      sessionStorage.setItem("litellm_selected_worker_id", "worker-a");
      sessionStorage.setItem("litellm_worker_url", url);
      vi.mocked(useUIConfig).mockReturnValue({
        data: { is_control_plane: true, workers: mockWorkers },
        isLoading: false,
      } as ReturnType<typeof useUIConfig>);

      renderLoginPage();

      fireEvent.change(await screen.findByLabelText("Username"), { target: { value: "admin" } });
      fireEvent.change(screen.getByLabelText("Password"), { target: { value: "test-password" } });
      await user.click(screen.getByRole("button", { name: "Login" }));

      expect(mockMutate.mock.calls[0][0]).toStrictEqual({
        username: "admin",
        password: "test-password",
        useV3: true,
      });
      expect(switchToWorkerUrl).toHaveBeenCalledWith(url);
    });
  });
});
