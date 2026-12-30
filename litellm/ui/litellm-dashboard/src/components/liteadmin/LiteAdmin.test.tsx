import { render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { LiteAdminFrame, LiteAdminPage } from "./LiteAdmin";

const { chunk, auth } = vi.hoisted(() => ({
  auth: { userId: "admin" },
  chunk: { load: (): Promise<{ default: () => string }> => new Promise(() => undefined) },
}));

vi.mock("./AriaSession", () => chunk.load());
vi.mock("next/navigation", () => ({ useRouter: () => ({ push: vi.fn() }) }));
vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: () => ({
    isLoading: false,
    isAuthorized: true,
    premiumUser: true,
    isViewOnly: false,
    userRole: "proxy_admin",
    userId: auth.userId,
    token: "session-token",
    accessToken: "access-token",
  }),
}));
vi.mock("@/app/(dashboard)/hooks/useDisableLiteAdmin", () => ({ useDisableLiteAdmin: () => [false] }));
vi.mock("@/app/(dashboard)/hooks/uiSettings/useUISettings", () => ({
  useUISettings: () => ({ data: { values: {} } }),
}));

const renderAriaPage = () =>
  render(
    <LiteAdminFrame>
      <nav>Dashboard navigation</nav>
      <LiteAdminPage />
    </LiteAdminFrame>,
  );

afterEach(() => {
  auth.userId = "admin";
  vi.resetModules();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

it("shows a loading placeholder while the Aria chunk downloads", async () => {
  renderAriaPage();

  expect(await screen.findByLabelText("Loading gateway settings")).toBeInTheDocument();
});

it("keeps the dashboard and reports Aria unavailable when its chunk fails to load", async () => {
  vi.spyOn(console, "error").mockImplementation(() => undefined);
  chunk.load = () => Promise.reject(new Error("ChunkLoadError"));
  vi.resetModules();
  const failing = await import("./LiteAdmin");

  render(
    <failing.LiteAdminFrame>
      <nav>Dashboard navigation</nav>
      <failing.LiteAdminPage />
    </failing.LiteAdminFrame>,
  );

  expect(await screen.findByRole("alert")).toHaveTextContent("Aria is not available for this session.");
  expect(screen.getByText("Dashboard navigation")).toBeInTheDocument();
});

it("requests the Aria chunk once when it fails for a session that became ready after mount", async () => {
  vi.spyOn(console, "error").mockImplementation(() => undefined);
  const load = vi.fn(() => Promise.reject(new Error("ChunkLoadError")));
  chunk.load = load;
  auth.userId = "";
  vi.resetModules();
  const failing = await import("./LiteAdmin");
  const frame = () => (
    <failing.LiteAdminFrame>
      <failing.LiteAdminPage />
    </failing.LiteAdminFrame>
  );
  const { rerender } = render(frame());

  auth.userId = "admin";
  rerender(frame());

  expect(await screen.findByRole("alert")).toBeInTheDocument();
  expect(load).toHaveBeenCalledTimes(1);
});

it("loads Aria again when the page is reopened after a failed chunk load", async () => {
  vi.spyOn(console, "error").mockImplementation(() => undefined);
  chunk.load = () => Promise.reject(new Error("ChunkLoadError"));
  vi.resetModules();
  const failing = await import("./LiteAdmin");
  const frame = (onAriaPage: boolean) => (
    <failing.LiteAdminFrame>{onAriaPage && <failing.LiteAdminPage />}</failing.LiteAdminFrame>
  );
  const { rerender } = render(frame(true));
  expect(await screen.findByRole("alert")).toBeInTheDocument();

  chunk.load = () => Promise.resolve({ default: () => "Aria conversation" });
  rerender(frame(false));
  rerender(frame(true));

  expect(await screen.findByText("Aria conversation")).toBeInTheDocument();
  expect(screen.queryByRole("alert")).not.toBeInTheDocument();
});

it("loads Aria again when the session changes while a chunk load is failing", async () => {
  vi.spyOn(console, "error").mockImplementation(() => undefined);
  let failChunk = (_: Error) => undefined;
  chunk.load = () => new Promise((_, reject) => (failChunk = reject));
  vi.resetModules();
  const failing = await import("./LiteAdmin");
  const frame = () => (
    <failing.LiteAdminFrame>
      <failing.LiteAdminPage />
    </failing.LiteAdminFrame>
  );
  const { rerender } = render(frame());
  expect(await screen.findByLabelText("Loading gateway settings")).toBeInTheDocument();

  chunk.load = () => Promise.resolve({ default: () => "Aria conversation" });
  auth.userId = "another-admin";
  rerender(frame());
  failChunk(new Error("ChunkLoadError"));

  expect(await screen.findByText("Aria conversation")).toBeInTheDocument();
  expect(screen.queryByRole("alert")).not.toBeInTheDocument();
});

const importDashboard = async () => {
  vi.useFakeTimers({ shouldAdvanceTime: true });
  vi.resetModules();
  vi.doMock("./AriaSession", () => chunk.load());
  const { LiteAdminFrame: Frame, LiteAdminPage: Page } = await import("./LiteAdmin");
  const frame = (onAriaPage: boolean) => <Frame>{onAriaPage && <Page />}</Frame>;
  return frame;
};

const leaveTabOpen = async () => {
  await vi.advanceTimersByTimeAsync(10_000);
  await vi.dynamicImportSettled();
};

it.each([
  ["with idle callbacks", (task: () => void) => window.setTimeout(task)],
  ["without idle callbacks", undefined],
])("opens Aria after the static assets become unreachable in a browser %s", async (_, requestIdleCallback) => {
  vi.spyOn(console, "error").mockImplementation(() => undefined);
  vi.stubGlobal("requestIdleCallback", requestIdleCallback);
  vi.stubGlobal("cancelIdleCallback", (timer: number) => window.clearTimeout(timer));
  chunk.load = () => Promise.resolve({ default: () => "Aria conversation" });
  const frame = await importDashboard();
  const { rerender } = render(frame(false));
  await leaveTabOpen();

  chunk.load = () => Promise.reject(new Error("ChunkLoadError"));
  rerender(frame(true));

  expect(await screen.findByText("Aria conversation")).toBeInTheDocument();
  expect(screen.queryByRole("alert")).not.toBeInTheDocument();
});

it("opens Aria when only the background download failed", async () => {
  const load = vi.fn(() => Promise.reject(new Error("ChunkLoadError")));
  chunk.load = load;
  const frame = await importDashboard();
  const { rerender } = render(frame(false));
  await leaveTabOpen();
  expect(load).toHaveBeenCalledTimes(1);

  chunk.load = () => Promise.resolve({ default: () => "Aria conversation" });
  rerender(frame(true));

  expect(await screen.findByText("Aria conversation")).toBeInTheDocument();
});

it("does not download Aria for a user who cannot open it", async () => {
  const load = vi.fn(() => Promise.resolve({ default: () => "Aria conversation" }));
  chunk.load = load;
  auth.userId = "";
  const frame = await importDashboard();
  render(frame(false));
  await leaveTabOpen();

  expect(load).not.toHaveBeenCalled();
});

it("leaves the network to the dashboard while it loads in a browser without idle callbacks", async () => {
  const load = vi.fn(() => Promise.resolve({ default: () => "Aria conversation" }));
  chunk.load = load;
  vi.stubGlobal("requestIdleCallback", undefined);
  const frame = await importDashboard();
  render(frame(false));
  await vi.advanceTimersByTimeAsync(1_000);
  await vi.dynamicImportSettled();
  expect(load).not.toHaveBeenCalled();

  await leaveTabOpen();
  expect(load).toHaveBeenCalledTimes(1);
});
