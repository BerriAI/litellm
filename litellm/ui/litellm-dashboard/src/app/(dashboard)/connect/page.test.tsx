import { afterEach, describe, expect, it, vi } from "vitest";
import { render, screen } from "@testing-library/react";
import ConnectPage from "./page";

interface SurfaceProps {
  accessToken: string;
  selectedServers: string[];
  onChange: (servers: string[]) => void;
}

const { mockSurface, mockAuth } = vi.hoisted(() => ({
  mockAuth: vi.fn(() => ({ accessToken: "<ACCESS_TOKEN>", isAuthorized: true, isLoading: false })),
  mockSurface: vi.fn((_props: SurfaceProps) => <div data-testid="connect-flow-surface" />),
}));

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: mockAuth,
}));
vi.mock("@/components/chat/ConnectFlowSurface", () => ({ default: mockSurface }));

describe("ConnectPage", () => {
  afterEach(() => {
    mockSurface.mockClear();
  });

  it("renders the gateway connect surface with the user's access token and an empty selection", () => {
    render(<ConnectPage />);
    expect(screen.getByTestId("connect-flow-surface")).toBeInTheDocument();
    expect(mockSurface.mock.calls[0][0]).toMatchObject({ accessToken: "<ACCESS_TOKEN>", selectedServers: [] });
  });

  it.each([
    { isAuthorized: false, isLoading: false },
    { isAuthorized: true, isLoading: true },
  ])("waits for a confirmed session before showing servers ($isAuthorized, $isLoading)", (auth) => {
    mockAuth.mockReturnValueOnce({ accessToken: "<ACCESS_TOKEN>", ...auth });
    render(<ConnectPage />);
    expect(screen.queryByTestId("connect-flow-surface")).not.toBeInTheDocument();
  });
});
