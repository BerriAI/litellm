import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { holdLoginRedirectForLogout, redirectToLogin } from "./redirectToLogin";

const originalLocation = window.location;
const replace = vi.fn();
const reload = vi.fn();

const showPage = ({ persisted }: { persisted: boolean }) =>
  window.dispatchEvent(Object.assign(new Event("pageshow"), { persisted }));

beforeEach(() => {
  vi.useFakeTimers();
  Object.defineProperty(window, "location", {
    value: { href: "http://proxy.example/ui/", origin: "http://proxy.example", protocol: "http:", replace, reload },
    writable: true,
  });
});

afterEach(() => {
  Object.defineProperty(window, "location", { value: originalLocation, writable: true });
  vi.useRealTimers();
  vi.clearAllMocks();
});

it("still reaches the login page when the logout navigation never leaves the dashboard", () => {
  holdLoginRedirectForLogout();
  redirectToLogin();
  expect(replace).not.toHaveBeenCalled();

  vi.runAllTimers();
  expect(replace).toHaveBeenCalledExactlyOnceWith(expect.stringContaining("/ui/login/"));
});

it("reloads a signed-out dashboard that the Back button restores from the browser cache", () => {
  holdLoginRedirectForLogout();

  showPage({ persisted: false });
  expect(reload).not.toHaveBeenCalled();

  showPage({ persisted: true });
  expect(reload).toHaveBeenCalledOnce();
});
