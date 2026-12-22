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

  it("refetches page data when the previewed role changes, and leaves the session queries alone", () => {
    testQueryClient.setQueryData(["teams", "list"], []);
    testQueryClient.setQueryData(["currentUser", "detail", "session"], {});
    testQueryClient.setQueryData(["uiConfig", "list"], {});
    const isStale = (...key: string[]) => testQueryClient.getQueryState(key)?.isInvalidated;
    mockAuth = { previewRole: "internal_user", userRoleLabel: "Internal User" };
    const { rerender } = renderWithProviders(<PreviewRoleBanner />);
    expect(isStale("teams", "list")).toBe(false);

    mockAuth = { previewRole: null, userRoleLabel: "Admin" };
    rerender(<PreviewRoleBanner />);

    expect(isStale("teams", "list")).toBe(true);
    expect(isStale("currentUser", "detail", "session")).toBe(false);
    expect(isStale("uiConfig", "list")).toBe(false);
  });
});
