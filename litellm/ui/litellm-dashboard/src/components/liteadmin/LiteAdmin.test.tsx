import { render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { LiteAdminFrame, LiteAdminPage } from "./LiteAdmin";

const { chunk } = vi.hoisted(() => ({ chunk: { load: (): Promise<never> => new Promise(() => undefined) } }));

vi.mock("./AriaSession", () => chunk.load());
vi.mock("next/navigation", () => ({ useRouter: () => ({ push: vi.fn() }) }));
vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: () => ({
    isLoading: false,
    isAuthorized: true,
    premiumUser: true,
    isViewOnly: false,
    userRole: "proxy_admin",
    userId: "admin",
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
  vi.resetModules();
  vi.restoreAllMocks();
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
