import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { readWorkerSessions, SELECTED_WORKER_KEY, WORKER_URL_KEY, writeWorkerSessions } from "@/utils/workerSessions";
import ChangePasswordForm from "./ChangePasswordForm";

const mockChangePasswordCall = vi.fn();
const mockToastSuccess = vi.fn();
const mockClearTokenCookies = vi.fn();
const mockSessionLogoutCall = vi.fn().mockResolvedValue({ message: "Session revoked." });
const sessionAccessToken = ["sk", "session", "token"].join("-");
let mockPasswordResetRequired = false;

vi.mock("@/components/networking", () => ({
  changePasswordCall: (...args: unknown[]) => mockChangePasswordCall(...args),
  getProxyBaseUrl: () => "",
  getUiPageUrl: (url: string) => url,
  sessionLogoutCall: (...args: unknown[]) => mockSessionLogoutCall(...args),
  getWorkersForLogout: async () => [
    { worker_id: "a", url: "https://a.example" },
    { worker_id: "b", url: "https://b.example" },
  ],
}));

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: () => ({ accessToken: sessionAccessToken, passwordResetRequired: mockPasswordResetRequired }),
}));

vi.mock("@/lib/toast", () => ({
  toast: {
    success: (...args: unknown[]) => mockToastSuccess(...args),
    fromError: vi.fn(),
  },
}));

vi.mock("@/utils/cookieUtils", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/utils/cookieUtils")>();
  return {
    ...actual,
    clearTokenCookies: (...args: Parameters<typeof actual.clearTokenCookies>) => {
      mockClearTokenCookies(...args);
      actual.clearTokenCookies(...args);
    },
  };
});

const fillForm = (values: { current: string; next: string; confirm: string }) => {
  fireEvent.change(screen.getByLabelText("Current Password"), { target: { value: values.current } });
  fireEvent.change(screen.getByLabelText("New Password"), { target: { value: values.next } });
  fireEvent.change(screen.getByLabelText("Confirm New Password"), { target: { value: values.confirm } });
};

const submit = () => fireEvent.click(screen.getByRole("button", { name: "Change Password" }));

const changePasswordUnderForcedReset = async (search: string) => {
  mockPasswordResetRequired = true;
  mockChangePasswordCall.mockResolvedValue({ user_id: "user-123", message: "Password updated successfully." });
  const replaceMock = vi.fn();
  const realLocation = window.location;
  Object.defineProperty(window, "location", {
    configurable: true,
    value: {
      replace: replaceMock,
      search,
      pathname: "/ui/change-password/",
      hostname: "proxy.example.com",
      origin: "https://proxy.example.com",
      protocol: "https:",
    },
  });

  try {
    render(<ChangePasswordForm />);
    fillForm({ current: "OldP@ssw0rd-2026", next: "NewP@ssw0rd-2026", confirm: "NewP@ssw0rd-2026" });
    submit();
    await waitFor(() => expect(replaceMock).toHaveBeenCalled());
    return replaceMock;
  } finally {
    Object.defineProperty(window, "location", { configurable: true, value: realLocation });
  }
};

describe("ChangePasswordForm", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockPasswordResetRequired = false;
  });

  it("sends the current and new password to the change endpoint and resets on success", async () => {
    mockChangePasswordCall.mockResolvedValue({ user_id: "user-123", message: "Password updated successfully." });
    render(<ChangePasswordForm />);

    fillForm({ current: "OldP@ssw0rd-2026", next: "NewP@ssw0rd-2026", confirm: "NewP@ssw0rd-2026" });
    submit();

    expect(await screen.findByLabelText("Current Password")).toHaveValue("");
    expect(mockChangePasswordCall).toHaveBeenCalledWith("sk-session-token", "OldP@ssw0rd-2026", "NewP@ssw0rd-2026");
    expect(mockToastSuccess).toHaveBeenCalled();
  });

  it("blocks submission when the confirmation does not match", async () => {
    render(<ChangePasswordForm />);

    fillForm({ current: "OldP@ssw0rd-2026", next: "NewP@ssw0rd-2026", confirm: "Different-2026" });
    submit();

    expect(await screen.findByText("New passwords do not match")).toBeInTheDocument();
    expect(mockChangePasswordCall).not.toHaveBeenCalled();
  });

  it("shows the proxy's rejection message unwrapped", async () => {
    mockChangePasswordCall.mockRejectedValue(new Error("{'error': 'Current password is incorrect.'}"));
    render(<ChangePasswordForm />);

    fillForm({ current: "wrong-password", next: "NewP@ssw0rd-2026", confirm: "NewP@ssw0rd-2026" });
    submit();

    expect(await screen.findByText("Current password is incorrect.")).toBeInTheDocument();
    expect(mockToastSuccess).not.toHaveBeenCalled();
  });

  describe("forced password reset", () => {
    it("shows the forced-reset warning only when the session is flagged", () => {
      mockPasswordResetRequired = true;
      render(<ChangePasswordForm />);

      expect(screen.getByText(/must be changed before you can use the dashboard/)).toBeInTheDocument();
    });

    it("hides the forced-reset warning for a normal session", () => {
      render(<ChangePasswordForm />);

      expect(screen.queryByText(/must be changed before you can use the dashboard/)).not.toBeInTheDocument();
    });

    it("signs the user out to re-login after a successful forced change", async () => {
      const replaceMock = await changePasswordUnderForcedReset("");

      expect(replaceMock).toHaveBeenCalledWith("/ui/login/");
      expect(mockClearTokenCookies).toHaveBeenCalled();
    });

    it("revokes the current session and keeps another worker signed in", async () => {
      const createToken = (key: string) => `header.${btoa(JSON.stringify({ key }))}.signature`;
      const workerA = { url: "https://a.example", token: createToken(sessionAccessToken) };
      const workerB = { url: "https://b.example", token: createToken("other-session") };
      sessionStorage.setItem(SELECTED_WORKER_KEY, "a");
      sessionStorage.setItem(WORKER_URL_KEY, workerA.url);
      writeWorkerSessions(
        new Map([
          ["a", workerA],
          ["b", workerB],
        ]),
      );
      const fetchWorker = vi.fn(async () => Response.json({}));
      vi.stubGlobal("fetch", fetchWorker);

      try {
        await changePasswordUnderForcedReset("");

        expect(readWorkerSessions()).toEqual(new Map([["b", workerB]]));
        expect(fetchWorker).toHaveBeenCalledExactlyOnceWith(
          `${workerA.url}/session/logout`,
          expect.objectContaining({
            method: "POST",
            credentials: "omit",
            redirect: "error",
            headers: expect.objectContaining({ Authorization: `Bearer ${sessionAccessToken}` }),
          }),
        );
        expect(mockSessionLogoutCall).not.toHaveBeenCalled();
        expect(sessionStorage.getItem(SELECTED_WORKER_KEY)).toBeNull();
        expect(sessionStorage.getItem(WORKER_URL_KEY)).toBeNull();
      } finally {
        vi.unstubAllGlobals();
        writeWorkerSessions(new Map());
        sessionStorage.removeItem(SELECTED_WORKER_KEY);
        sessionStorage.removeItem(WORKER_URL_KEY);
      }
    });

    it("carries the sign-in link it was sent from on to the login page", async () => {
      const cliSignIn = "/sso/key/generate?source=litellm-cli&key=cli-x";
      const replaceMock = await changePasswordUnderForcedReset(`?redirect_to=${encodeURIComponent(cliSignIn)}`);

      expect(replaceMock).toHaveBeenCalledWith(`/ui/login/?redirect_to=${encodeURIComponent(cliSignIn)}`);
    });

    it("drops a redirect_to that points off the proxy", async () => {
      const replaceMock = await changePasswordUnderForcedReset(
        `?redirect_to=${encodeURIComponent("https://attacker.example.net/collect")}`,
      );

      expect(replaceMock).toHaveBeenCalledWith("/ui/login/");
    });
  });
});
