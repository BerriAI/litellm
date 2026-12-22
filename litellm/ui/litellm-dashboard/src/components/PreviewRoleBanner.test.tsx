import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { renderWithProviders, screen, testQueryClient } from "../../tests/test-utils";
import { PreviewRoleBanner } from "./PreviewRoleBanner";

let mockAuth: { previewRole: string | null; userRoleLabel: string } = { previewRole: null, userRoleLabel: "Admin" };
const mockSetPreviewRole = vi.fn();

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: () => mockAuth,
}));

vi.mock("@/app/(dashboard)/hooks/previewRole", () => ({
  setPreviewRole: (role: string | null) => mockSetPreviewRole(role),
}));

describe("PreviewRoleBanner", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockAuth = { previewRole: null, userRoleLabel: "Admin" };
  });

  it("shows nothing when no role is being previewed", () => {
    renderWithProviders(<PreviewRoleBanner />);

    expect(screen.queryByRole("status")).not.toBeInTheDocument();
  });

  it("names the previewed role and ends the preview from its exit button", async () => {
    mockAuth = { previewRole: "internal_user", userRoleLabel: "Internal User" };
    renderWithProviders(<PreviewRoleBanner />);

    expect(screen.getByRole("status")).toHaveTextContent("Viewing as Internal User, with your data");
    await userEvent.setup().click(screen.getByRole("button", { name: "Exit" }));

    expect(mockSetPreviewRole).toHaveBeenCalledWith(null);
  });

  it("refetches data when the previewed role changes, and not on first render", () => {
    const invalidate = vi.spyOn(testQueryClient, "invalidateQueries");
    mockAuth = { previewRole: "internal_user", userRoleLabel: "Internal User" };
    const { rerender } = renderWithProviders(<PreviewRoleBanner />);
    expect(invalidate).not.toHaveBeenCalled();

    mockAuth = { previewRole: null, userRoleLabel: "Admin" };
    rerender(<PreviewRoleBanner />);

    expect(invalidate).toHaveBeenCalledTimes(1);
  });
});
