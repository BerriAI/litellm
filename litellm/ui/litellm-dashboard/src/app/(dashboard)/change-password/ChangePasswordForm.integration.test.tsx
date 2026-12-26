import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { switchToWorkerUrl } from "@/components/networking";
import { AuthProvider } from "@/contexts/AuthContext";
import { toast } from "@/lib/toast";
import { clearTokenCookies, getCookie } from "@/utils/cookieUtils";
import { readWorkerSessions, SELECTED_WORKER_KEY, WORKER_URL_KEY, writeWorkerSessions } from "@/utils/workerSessions";
import ChangePasswordForm from "./ChangePasswordForm";

vi.unmock("@/app/(dashboard)/hooks/useAuthorized");

const sessionAccessToken = ["sk", "session", "token"].join("-");
const createJwt = (claims: Record<string, unknown>) => {
  const payload = {
    exp: Math.floor(Date.now() / 1000) + 3600,
    user_id: "user-123",
    user_email: "user@example.com",
    user_role: "internal_user",
    ...claims,
  };
  const header = btoa(JSON.stringify({ alg: "HS256" }));
  return [header, btoa(JSON.stringify(payload)), "signature"].join(".");
};

const defaultLocation = {
  search: "",
  pathname: "/ui/change-password/",
  hostname: "proxy.example.com",
  origin: "https://proxy.example.com",
  protocol: "https:",
};

const realLocation = window.location;
let replaceMock: ReturnType<typeof vi.fn>;
let toastSuccessSpy: ReturnType<typeof vi.spyOn>;

type FetchStubOptions = {
  uiConfig?: Record<string, unknown>;
  changePasswordResponse?: () => Response;
};

const requestUrl = (input: RequestInfo | URL): string => {
  if (typeof input === "string") return input;
  if (input instanceof URL) return input.toString();
  return input.url;
};

const stubProxyFetch = (options: FetchStubOptions = {}) => {
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = requestUrl(input);
    const method = (init?.method ?? (input instanceof Request ? input.method : "GET")).toUpperCase();

    if (url.endsWith("/litellm/.well-known/litellm-ui-config")) {
      return Response.json(options.uiConfig ?? { server_root_path: "" });
    }
    if (url.endsWith("/management/v1/users/me")) {
      return Response.json({
        user_id: "user-123",
        user_email: "user@example.com",
        user_role: "internal_user",
      });
    }
    if (url.endsWith("/user/password/change") && method === "POST") {
      return options.changePasswordResponse
        ? options.changePasswordResponse()
        : Response.json({ user_id: "user-123", message: "Password updated successfully." });
    }
    if (url.endsWith("/session/logout") && method === "POST") {
      return Response.json({ message: "Session revoked." });
    }
    return new Response(null, { status: 404 });
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
};

const setLocation = (search = "") => {
  replaceMock = vi.fn();
  Object.defineProperty(window, "location", {
    configurable: true,
    value: {
      ...defaultLocation,
      search,
      replace: replaceMock,
    },
  });
  return replaceMock;
};

const setCookieToken = (passwordResetRequired = false) => {
  document.cookie = `token=${createJwt({
    key: sessionAccessToken,
    password_reset_required: passwordResetRequired,
  })}; path=/`;
};

const renderForm = () => {
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: { retry: false },
    },
  });
  return render(
    <QueryClientProvider client={queryClient}>
      <AuthProvider>
        <ChangePasswordForm />
      </AuthProvider>
    </QueryClientProvider>,
  );
};

const fillForm = (values: { current: string; next: string; confirm: string }) => {
  fireEvent.change(screen.getByLabelText("Current Password"), { target: { value: values.current } });
  fireEvent.change(screen.getByLabelText("New Password"), { target: { value: values.next } });
  fireEvent.change(screen.getByLabelText("Confirm New Password"), { target: { value: values.confirm } });
};

const submit = () => fireEvent.click(screen.getByRole("button", { name: "Change Password" }));

const changePasswordUnderForcedReset = async (search: string) => {
  const fetchMock = stubProxyFetch();
  setLocation(search);
  setCookieToken(true);
  renderForm();

  await screen.findByText(/must be changed before you can use the dashboard/);
  fillForm({ current: "OldP@ssw0rd-2026", next: "NewP@ssw0rd-2026", confirm: "NewP@ssw0rd-2026" });
  submit();
  await waitFor(() => expect(replaceMock).toHaveBeenCalled());
  return { replaceMock, fetchMock };
};

describe("ChangePasswordForm", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    sessionStorage.clear();
    clearTokenCookies();
    switchToWorkerUrl(null);
    setLocation("");
    toastSuccessSpy = vi.spyOn(toast, "success").mockImplementation(() => "");
  });

  afterEach(() => {
    Object.defineProperty(window, "location", { configurable: true, value: realLocation });
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
    sessionStorage.clear();
    clearTokenCookies();
    switchToWorkerUrl(null);
  });

  it("sends the current and new password to the change endpoint and resets on success", async () => {
    const fetchMock = stubProxyFetch();
    setCookieToken(false);
    renderForm();

    await waitFor(() =>
      expect(fetchMock).toHaveBeenCalledWith(
        expect.stringContaining("/litellm/.well-known/litellm-ui-config"),
        expect.anything(),
      ),
    );
    fillForm({ current: "OldP@ssw0rd-2026", next: "NewP@ssw0rd-2026", confirm: "NewP@ssw0rd-2026" });
    submit();

    expect(await screen.findByLabelText("Current Password")).toHaveValue("");
    const changeCall = fetchMock.mock.calls.find(([input]) => String(input).endsWith("/user/password/change"));
    expect(changeCall).toBeDefined();
    expect(changeCall?.[1]).toEqual(
      expect.objectContaining({
        method: "POST",
        headers: expect.objectContaining({ Authorization: `Bearer ${sessionAccessToken}` }),
        body: JSON.stringify({ current_password: "OldP@ssw0rd-2026", new_password: "NewP@ssw0rd-2026" }),
      }),
    );
    expect(toastSuccessSpy).toHaveBeenCalled();
  });

  it("blocks submission when the confirmation does not match", async () => {
    const fetchMock = stubProxyFetch();
    setCookieToken(false);
    renderForm();

    fillForm({ current: "OldP@ssw0rd-2026", next: "NewP@ssw0rd-2026", confirm: "Different-2026" });
    submit();

    expect(await screen.findByText("New passwords do not match")).toBeInTheDocument();
    expect(fetchMock.mock.calls.some(([input]) => String(input).endsWith("/user/password/change"))).toBe(false);
  });

  it("shows the proxy's rejection message unwrapped", async () => {
    stubProxyFetch({
      changePasswordResponse: () =>
        Response.json({ detail: "{'error': 'Current password is incorrect.'}" }, { status: 400 }),
    });
    setCookieToken(false);
    renderForm();

    fillForm({ current: "wrong-password", next: "NewP@ssw0rd-2026", confirm: "NewP@ssw0rd-2026" });
    submit();

    expect(await screen.findByText("Current password is incorrect.")).toBeInTheDocument();
    expect(toastSuccessSpy).not.toHaveBeenCalled();
  });

  describe("forced password reset", () => {
    it("shows the forced-reset warning only when the session is flagged", async () => {
      stubProxyFetch();
      setCookieToken(true);
      renderForm();

      expect(await screen.findByText(/must be changed before you can use the dashboard/)).toBeInTheDocument();
    });

    it("hides the forced-reset warning for a normal session", async () => {
      const fetchMock = stubProxyFetch();
      setCookieToken(false);
      renderForm();

      await waitFor(() =>
        expect(fetchMock).toHaveBeenCalledWith(
          expect.stringContaining("/litellm/.well-known/litellm-ui-config"),
          expect.anything(),
        ),
      );
      expect(screen.queryByText(/must be changed before you can use the dashboard/)).not.toBeInTheDocument();
    });

    it("signs the user out to re-login after a successful forced change", async () => {
      const { replaceMock: replace, fetchMock } = await changePasswordUnderForcedReset("");

      expect(replace).toHaveBeenCalledWith("https://proxy.example.com/ui/login/");
      expect(getCookie("token")).toBeNull();
      expect(fetchMock.mock.calls.some(([input]) => String(input).endsWith("/session/logout"))).toBe(true);
    });

    it("revokes the current session and keeps another worker signed in", async () => {
      const workerA = {
        url: "https://a.example",
        token: createJwt({ key: sessionAccessToken, password_reset_required: true }),
      };
      const workerB = {
        url: "https://b.example",
        token: createJwt({ key: "other-session" }),
      };
      sessionStorage.setItem(SELECTED_WORKER_KEY, "a");
      switchToWorkerUrl(workerA.url);
      writeWorkerSessions(
        new Map([
          ["a", workerA],
          ["b", workerB],
        ]),
      );
      const fetchMock = stubProxyFetch({
        uiConfig: {
          server_root_path: "",
          is_control_plane: true,
          workers: [
            { worker_id: "a", url: workerA.url },
            { worker_id: "b", url: workerB.url },
          ],
        },
      });
      renderForm();

      await screen.findByText(/must be changed before you can use the dashboard/);
      fillForm({ current: "OldP@ssw0rd-2026", next: "NewP@ssw0rd-2026", confirm: "NewP@ssw0rd-2026" });
      submit();
      await waitFor(() => expect(replaceMock).toHaveBeenCalledWith("https://proxy.example.com/ui/login/?worker=a"));

      const changeCall = fetchMock.mock.calls.find(
        ([input]) => String(input) === `${workerA.url}/user/password/change`,
      );
      expect(changeCall).toBeDefined();
      expect(changeCall?.[1]).toEqual(
        expect.objectContaining({
          method: "POST",
          headers: expect.objectContaining({ Authorization: `Bearer ${sessionAccessToken}` }),
        }),
      );
      const logoutCalls = fetchMock.mock.calls.filter(([input]) => String(input).endsWith("/session/logout"));
      expect(logoutCalls).toHaveLength(1);
      const expectedLogoutInit = {
        method: "POST",
        credentials: "omit",
        redirect: "error",
        headers: expect.objectContaining({ Authorization: `Bearer ${sessionAccessToken}` }),
      };
      expect(logoutCalls[0]).toEqual([`${workerA.url}/session/logout`, expect.objectContaining(expectedLogoutInit)]);
      expect(readWorkerSessions()).toEqual(new Map([["b", workerB]]));
      expect(sessionStorage.getItem(SELECTED_WORKER_KEY)).toBeNull();
      expect(sessionStorage.getItem(WORKER_URL_KEY)).toBeNull();
    });

    it("carries the sign-in link it was sent from on to the login page", async () => {
      const cliSignIn = "/sso/key/generate?source=litellm-cli&key=cli-x";
      const { replaceMock: replace } = await changePasswordUnderForcedReset(
        `?redirect_to=${encodeURIComponent(cliSignIn)}`,
      );

      expect(replace).toHaveBeenCalledWith(
        `https://proxy.example.com/ui/login/?redirect_to=${encodeURIComponent(cliSignIn)}`,
      );
    });

    it("drops a redirect_to that points off the proxy", async () => {
      const { replaceMock: replace } = await changePasswordUnderForcedReset(
        `?redirect_to=${encodeURIComponent("https://attacker.example.net/collect")}`,
      );

      expect(replace).toHaveBeenCalledWith("https://proxy.example.com/ui/login/");
    });
  });
});
