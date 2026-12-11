import { afterEach, describe, expect, it, vi } from "vitest";
import { renderWithProviders, screen } from "@/../tests/test-utils";
import ConnectPage from "./page";

interface SurfaceProps {
  accessToken: string;
  selectedServers: string[];
  onChange: (servers: string[]) => void;
}

const { mockConnections, mockSurface } = vi.hoisted(() => ({
  mockConnections: vi.fn((_props: { accessToken: string; userId: string }) => <div>My Connections</div>),
  mockSurface: vi.fn((_props: SurfaceProps) => <div data-testid="connect-flow-surface" />),
}));

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: () => ({ accessToken: "<ACCESS_TOKEN>", userId: "user-1" }),
}));
vi.mock("@/components/mcp_tools/MyMCPConnections", () => ({ MyMCPConnections: mockConnections }));
vi.mock("@/components/chat/ConnectFlowSurface", () => ({ default: mockSurface }));

describe("ConnectPage", () => {
  afterEach(() => {
    vi.clearAllMocks();
  });

  it("opens My Connections for the signed-in user on a direct visit", () => {
    renderWithProviders(<ConnectPage />);
    expect(screen.getByText("My Connections")).toBeVisible();
    expect(mockConnections.mock.calls[0][0]).toEqual({ accessToken: "<ACCESS_TOKEN>", userId: "user-1" });
  });

  it("opens the gateway connect flow with an empty selection from a flow link", () => {
    renderWithProviders(<ConnectPage />, { searchParams: { connect_flow: "example-flow" } });
    expect(screen.getByTestId("connect-flow-surface")).toBeInTheDocument();
    expect(mockSurface.mock.calls[0][0]).toMatchObject({ accessToken: "<ACCESS_TOKEN>", selectedServers: [] });
  });
});
