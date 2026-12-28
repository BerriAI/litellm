import { render, screen } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import { useControlPlane } from "@/contexts/ControlPlaneContext";
import { getPassThroughEndpointsCall } from "../networking";
import PassThroughRoutesSelector from "./PassThroughRoutesSelector";

vi.mock("@/contexts/ControlPlaneContext", () => ({ useControlPlane: vi.fn(() => null) }));
vi.mock("../networking", () => ({ getPassThroughEndpointsCall: vi.fn().mockResolvedValue({ endpoints: [] }) }));

it("shows why pass-through routes are unavailable without fetching configuration", () => {
  vi.mocked(useControlPlane).mockReturnValueOnce({} as NonNullable<ReturnType<typeof useControlPlane>>);
  render(<PassThroughRoutesSelector accessToken="test-token" />);
  expect(screen.getByRole("combobox")).toBeDisabled();
  expect(screen.getByText("This action isn't available through the control plane yet.")).toBeVisible();
  expect(getPassThroughEndpointsCall).not.toHaveBeenCalled();
});
