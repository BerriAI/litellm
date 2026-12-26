// @vitest-environment jsdom

import { describe, it, expect, beforeEach, vi } from "vitest";
import { clearTokenCookies, getCookie, getCookieFromDocument, storeLoginToken } from "./cookieUtils";
import { getToken, setToken } from "./mcpTokenStore";
import { adoptWorkerSelection } from "./workerSessions";

const getWorkersForLogout = vi.hoisted(() => vi.fn());
vi.mock("@/components/networking", () => ({ getWorkersForLogout }));

describe("cookieUtils", () => {
  beforeEach(() => {
    document.cookie.split(";").forEach((c) => {
      document.cookie = c.replace(/^ +/, "").replace(/=.*/, "=;expires=" + new Date().toUTCString() + ";path=/");
    });
    sessionStorage.clear();
    adoptWorkerSelection();
    localStorage.clear();

    vi.spyOn(console, "log").mockImplementation(() => {});
  });

  describe("clearTokenCookies", () => {
    it("should clear token cookie from root path", () => {
      document.cookie = "token=test-token-value; path=/";
      expect(getCookie("token")).toBe("test-token-value");

      clearTokenCookies();
      expect(getCookie("token")).toBeNull();
    });

    it("should clear MCP session tokens on logout", () => {
      setToken("server-1", { access_token: "mcp-tok" }, "user-a");
      expect(getToken("server-1", "user-a")).not.toBeNull();

      clearTokenCookies();

      expect(getToken("server-1", "user-a")).toBeNull();
    });

    it("should clear token cookie from /ui path", () => {
      document.cookie = "token=test-token-value; path=/ui";
      clearTokenCookies();
      expect(getCookie("token")).toBeNull();
    });

    it("should clear token cookies with different SameSite values", () => {
      document.cookie = "token=test-lax; path=/; SameSite=Lax";
      clearTokenCookies();
      expect(getCookie("token")).toBeNull();

      document.cookie = "token=test-strict; path=/; SameSite=Strict";
      clearTokenCookies();
      expect(getCookie("token")).toBeNull();
    });

    it("should handle multiple clearing attempts", () => {
      document.cookie = "token=test-value; path=/";

      clearTokenCookies();
      clearTokenCookies();
      clearTokenCookies();

      expect(getCookie("token")).toBeNull();
    });

    it("should return early when window is undefined (server-side rendering)", () => {
      const originalWindow = global.window;
      const originalDocument = global.document;

      // Mock server-side environment
      delete (global as any).window;
      delete (global as any).document;

      // This should not throw an error and should return early
      expect(() => clearTokenCookies()).not.toThrow();

      // Restore globals
      global.window = originalWindow;
      global.document = originalDocument;
    });

    it("should return early when document is undefined (server-side rendering)", () => {
      const originalDocument = global.document;

      // Mock server-side environment where document is undefined
      delete (global as any).document;

      // This should not throw an error and should return early
      expect(() => clearTokenCookies()).not.toThrow();

      // Restore globals
      global.document = originalDocument;
    });

    it("should add current path directory to paths array when different from root and /ui", () => {
      // Mock window.location.pathname using vi.stubGlobal
      const originalLocation = window.location;
      vi.stubGlobal("location", { ...originalLocation, pathname: "/custom/path/page.html" });

      // Spy on document.cookie to verify the paths being used
      const cookieSpy = vi.spyOn(document, "cookie", "set");

      clearTokenCookies();

      // Verify that cookies were cleared for /custom/path/ path
      expect(cookieSpy).toHaveBeenCalledWith(expect.stringContaining("path=/custom/path/"));

      vi.restoreAllMocks();
    });

    it("should not add current path directory when it's already in paths array", () => {
      // Mock window.location.pathname using vi.stubGlobal
      const originalLocation = window.location;
      vi.stubGlobal("location", { ...originalLocation, pathname: "/" });

      // Spy on document.cookie to count calls
      const cookieSpy = vi.spyOn(document, "cookie", "set");

      clearTokenCookies();

      // Count how many times each path was used
      const rootPathCalls = cookieSpy.mock.calls.filter(
        (call) => call[0].includes("path=/;") || call[0].includes("path=/ "),
      );
      const uiPathCalls = cookieSpy.mock.calls.filter(
        (call) => call[0].includes("path=/ui;") || call[0].includes("path=/ui "),
      );

      // Should have calls for root and /ui paths, but not duplicate root
      expect(rootPathCalls.length).toBeGreaterThan(0);
      expect(uiPathCalls.length).toBeGreaterThan(0);

      vi.restoreAllMocks();
    });

    it("should clear sessionStorage token", () => {
      sessionStorage.setItem("token", "stored-token");
      clearTokenCookies();
      expect(sessionStorage.getItem("token")).toBeNull();
    });
  });

  describe("storeLoginToken", () => {
    it.each([
      { scenario: "different key", discoveredId: "a" },
      { scenario: "same token", discoveredId: "a" },
      { scenario: "same key", discoveredId: "a" },
      { scenario: "different URL", discoveredId: "a" },
      { scenario: "registry unavailable", discoveredId: null },
      { scenario: "worker moved", discoveredId: "a", discoveredUrl: "https://moved.example" },
      { scenario: "different worker at old URL", discoveredId: "b" },
    ])("replaces a retained worker session ($scenario)", async ({ scenario, discoveredId, discoveredUrl }) => {
      const url = "https://worker.example";
      const worker = { id: "a", url };
      getWorkersForLogout
        .mockReset()
        .mockResolvedValue(discoveredId ? [{ worker_id: discoveredId, url: discoveredUrl ?? url }] : null);
      const jwt = (key: string, nonce: number) => ["e30", btoa(JSON.stringify({ key, nonce })), "signature"].join(".");
      const previous = jwt("old-key", 1);
      const next = scenario === "same token" ? previous : jwt(scenario === "same key" ? "old-key" : "new-key", 2);
      const previousUrl = scenario === "different URL" ? "https://old.example" : url;
      sessionStorage.setItem("litellm_worker_sessions", JSON.stringify({ a: { url: previousUrl, token: previous } }));
      sessionStorage.setItem("litellm_selected_worker_id", worker.id);
      sessionStorage.setItem("litellm_worker_url", url);
      adoptWorkerSelection();
      const fetchWorker = vi.fn(async () => Response.json({}, { status: 503 }));
      vi.stubGlobal("fetch", fetchWorker);
      try {
        await storeLoginToken(next, worker);

        expect(getCookie("token")).toBe(next);
        const needsDiscovery = !["same token", "same key", "different URL"].includes(scenario);
        expect(getWorkersForLogout).toHaveBeenCalledTimes(needsDiscovery ? 1 : 0);
        if (scenario === "different key") {
          const options = {
            method: "POST",
            headers: expect.objectContaining({ Authorization: ["Bearer", "old-key"].join(" ") }),
            credentials: "omit",
            redirect: "error",
          };
          expect(fetchWorker).toHaveBeenCalledExactlyOnceWith(
            `${url}/session/logout`,
            expect.objectContaining(options),
          );
        } else {
          expect(fetchWorker).not.toHaveBeenCalled();
        }
      } finally {
        vi.unstubAllGlobals();
      }
    });
    it("does not expose a worker token in cookies or when a different worker is active", () => {
      document.cookie = "token=control-plane-token; path=/";
      sessionStorage.setItem("litellm_selected_worker_id", "a");
      sessionStorage.setItem("litellm_worker_url", "https://a.example");
      adoptWorkerSelection();
      storeLoginToken("worker-a-token", { id: "a", url: "https://a.example" });
      expect(getCookie("token")).toBe("worker-a-token");
      expect(document.cookie).toBe("token=control-plane-token");

      sessionStorage.setItem("litellm_worker_url", "https://b.example");
      expect(getCookie("token")).toBeNull();
    });

    it.each(["http://localhost:4000", "http://127.0.0.1:4000", "http://[::1]:4000"])(
      "retains a worker session for loopback development at %s",
      (url) => {
        sessionStorage.setItem("litellm_selected_worker_id", "a");
        sessionStorage.setItem("litellm_worker_url", url);
        adoptWorkerSelection();

        storeLoginToken("worker-token", { id: "a", url });
        clearTokenCookies(true);

        expect(getCookie("token")).toBe("worker-token");
      },
    );

    it("uses a non-loopback HTTP login only while its worker is active", () => {
      const url = "http://localhost.example";
      sessionStorage.setItem("litellm_selected_worker_id", "a");
      sessionStorage.setItem("litellm_worker_url", url);
      adoptWorkerSelection();

      storeLoginToken("worker-token", { id: "a", url });

      expect(getCookie("token")).toBe("worker-token");
      expect(sessionStorage.getItem("litellm_worker_sessions")).toBeNull();
      clearTokenCookies(true);
      expect(getCookie("token")).toBeNull();
    });

    it("ignores a late login response for another worker registered at the same URL", () => {
      const url = "https://worker.example";
      sessionStorage.setItem("litellm_selected_worker_id", "b");
      sessionStorage.setItem("litellm_worker_url", url);
      adoptWorkerSelection();
      storeLoginToken("worker-a-token", { id: "a", url });
      expect(getCookie("token")).toBeNull();
      expect(sessionStorage.getItem("litellm_worker_sessions")).toBeNull();
    });

    it("should store the token in sessionStorage", () => {
      storeLoginToken("my-jwt-token");
      expect(sessionStorage.getItem("token")).toBe("my-jwt-token");
    });

    it("should overwrite an existing token in sessionStorage", () => {
      storeLoginToken("old-token");
      expect(sessionStorage.getItem("token")).toBe("old-token");

      storeLoginToken("new-token");
      expect(sessionStorage.getItem("token")).toBe("new-token");
    });

    it("should not throw when window is undefined (server-side rendering)", () => {
      const originalWindow = global.window;
      delete (global as any).window;

      expect(() => storeLoginToken("token")).not.toThrow();

      global.window = originalWindow;
    });

    it("should not store empty string token", () => {
      storeLoginToken("");
      expect(sessionStorage.getItem("token")).toBeNull();
    });

    it("should not store whitespace-only token", () => {
      storeLoginToken("   ");
      expect(sessionStorage.getItem("token")).toBeNull();
    });

    it("should set a JS-accessible cookie at /ui path", () => {
      const cookieSpy = vi.spyOn(document, "cookie", "set");
      storeLoginToken("my-jwt-token");
      expect(cookieSpy).toHaveBeenCalledWith(expect.stringContaining("path=/ui"));
      vi.restoreAllMocks();
    });

    it("should write the cookie with Secure on an https page", () => {
      vi.stubGlobal("location", { ...window.location, protocol: "https:" });
      const cookieSpy = vi.spyOn(document, "cookie", "set");

      storeLoginToken("https-jwt");

      expect(cookieSpy).toHaveBeenCalledWith(expect.stringMatching(/^token=https-jwt; .*; Secure$/));
      vi.unstubAllGlobals();
      vi.restoreAllMocks();
    });

    it("should write the cookie without Secure on an http page", () => {
      vi.stubGlobal("location", { ...window.location, protocol: "http:" });
      const cookieSpy = vi.spyOn(document, "cookie", "set");

      storeLoginToken("http-jwt");

      expect(cookieSpy).toHaveBeenCalledWith(expect.stringMatching(/^token=http-jwt; /));
      expect(cookieSpy).not.toHaveBeenCalledWith(expect.stringContaining("Secure"));
      vi.unstubAllGlobals();
      vi.restoreAllMocks();
    });
  });

  describe("getCookie", () => {
    it.each([getCookie, getCookieFromDocument])(
      "keeps the control-plane cookie when legacy storage is inaccessible",
      (readToken) => {
        const token = "current-control-plane-session";
        document.cookie = `token=${token}; path=/`;
        sessionStorage.setItem("token", token);
        const storage = vi.spyOn(window, "localStorage", "get").mockImplementation(() => {
          throw new DOMException("Access to storage denied", "SecurityError");
        });
        try {
          expect(readToken("token")).toBe(token);
          expect(document.cookie).toContain(`token=${token}`);
          expect(sessionStorage.getItem("token")).toBe(token);
        } finally {
          storage.mockRestore();
        }
      },
    );

    it("discards a legacy fallback in a second tab without clearing a new control-plane cookie", () => {
      localStorage.setItem("litellm_worker_url", "https://legacy.example");
      expect(getCookie("token")).toBeNull();

      sessionStorage.clear();
      sessionStorage.setItem("token", "legacy-worker-session");
      document.cookie = "token=current-control-plane-session; path=/";

      expect(getCookie("token")).toBe("current-control-plane-session");
      expect(sessionStorage.getItem("token")).toBeNull();
    });

    it.each([getCookie, getCookieFromDocument])(
      "discards legacy worker credentials before reading an unscoped token",
      (readToken) => {
        localStorage.setItem("litellm_selected_worker_id", "legacy");
        localStorage.setItem("litellm_worker_url", "https://legacy.example");
        document.cookie = "token=legacy-worker-session; path=/";
        sessionStorage.setItem("token", "legacy-worker-session");
        try {
          expect(readToken("token")).toBeNull();
          expect(document.cookie).not.toContain("token=");
          expect(sessionStorage.getItem("token")).toBeNull();
          expect(localStorage.getItem("litellm_selected_worker_id")).toBeNull();
          expect(localStorage.getItem("litellm_worker_url")).toBeNull();
        } finally {
          localStorage.removeItem("litellm_selected_worker_id");
          localStorage.removeItem("litellm_worker_url");
        }
      },
    );

    it("should return cookie value when it exists", () => {
      document.cookie = "token=my-test-token; path=/";
      expect(getCookie("token")).toBe("my-test-token");
    });

    it("should return null when cookie does not exist", () => {
      expect(getCookie("nonexistent")).toBeNull();
    });

    it("should handle JWT tokens with special characters", () => {
      const jwt = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJ1c2VyX2lkIjoidGVzdCJ9.signature";
      document.cookie = `token=${jwt}; path=/`;
      expect(getCookie("token")).toBe(jwt);
    });

    it("should return only the specified cookie", () => {
      document.cookie = "token=token-value; path=/";
      document.cookie = "other=other-value; path=/";

      expect(getCookie("token")).toBe("token-value");
      expect(getCookie("other")).toBe("other-value");
    });

    it("should handle values containing '=' characters", () => {
      document.cookie = "token=abc=def=ghi; path=/";
      expect(getCookie("token")).toBe("abc=def=ghi");
    });

    it("should fall back to sessionStorage when cookie is not found", () => {
      sessionStorage.setItem("token", "session-stored-jwt");
      expect(getCookie("token")).toBe("session-stored-jwt");
    });

    it("should prefer cookie over sessionStorage", () => {
      document.cookie = "token=cookie-value; path=/";
      sessionStorage.setItem("token", "session-value");
      expect(getCookie("token")).toBe("cookie-value");
    });

    it("should not fall back to sessionStorage for non-token keys", () => {
      sessionStorage.setItem("other", "other-value");
      expect(getCookie("other")).toBeNull();
    });
  });
});
