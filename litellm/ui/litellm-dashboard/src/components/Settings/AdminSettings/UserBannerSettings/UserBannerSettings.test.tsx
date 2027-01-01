import { renderWithProviders, screen, waitFor } from "../../../../../tests/test-utils";
import { fireEvent } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import UserBannerSettings from "./UserBannerSettings";
import {
  useUserBanner,
  type UserBanner,
  type UserBannerUpdate,
} from "@/app/(dashboard)/hooks/userBanner/useUserBanner";
import { useUpdateUserBanner } from "@/app/(dashboard)/hooks/userBanner/useUpdateUserBanner";
import { ApiError } from "@/lib/http/client";

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: vi.fn(() => ({ accessToken: "token" })),
}));

vi.mock("@/app/(dashboard)/hooks/userBanner/useUserBanner", () => ({
  useUserBanner: vi.fn(),
}));

vi.mock("@/app/(dashboard)/hooks/userBanner/useUpdateUserBanner", () => ({
  useUpdateUserBanner: vi.fn(),
}));

const publishedBanner: UserBanner = {
  enabled: true,
  message: "**Maintenance** tonight at 10 PM UTC.",
  severity: "warning",
  revision: "rev-a",
};

const mockHooks = (
  banner: UserBanner | undefined,
  mutateAsync = vi.fn(async (draft: UserBannerUpdate) => ({ ...draft, revision: "rev-next" })),
) => {
  vi.mocked(useUserBanner).mockReturnValue({ data: banner, isLoading: false } as ReturnType<typeof useUserBanner>);
  vi.mocked(useUpdateUserBanner).mockReturnValue({
    mutateAsync,
    isPending: false,
  } as unknown as ReturnType<typeof useUpdateUserBanner>);
  return mutateAsync;
};

describe("UserBannerSettings", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("seeds the form from the persisted banner", () => {
    mockHooks(publishedBanner);
    renderWithProviders(<UserBannerSettings />);
    expect(screen.getByLabelText(/Message/)).toHaveValue(publishedBanner.message);
    expect(screen.getByRole("switch", { name: "Publish user banner" })).toHaveAttribute("data-checked");
  });

  it("shows a live markdown preview with the selected severity icon", () => {
    mockHooks(publishedBanner);
    const { container } = renderWithProviders(<UserBannerSettings />);
    expect(screen.getByText("Maintenance")).toBeInTheDocument();
    expect(container.querySelector(".lucide-triangle-alert")).toBeInTheDocument();
  });

  it("saves the edited draft and shows inline Saved feedback", async () => {
    const mutateAsync = mockHooks(publishedBanner);
    renderWithProviders(<UserBannerSettings />);
    fireEvent.change(screen.getByLabelText(/Message/), { target: { value: "New announcement" } });
    fireEvent.click(screen.getByRole("button", { name: "Save banner" }));

    await waitFor(() =>
      expect(mutateAsync).toHaveBeenCalledWith({
        enabled: true,
        message: "New announcement",
        severity: "warning",
      }),
    );
    expect(await screen.findByText("Saved")).toBeInTheDocument();
  });

  it("keeps Save enabled, shows the error on submit, and focuses Message when publishing without a message", async () => {
    const mutateAsync = mockHooks(publishedBanner);
    renderWithProviders(<UserBannerSettings />);
    const messageInput = screen.getByLabelText(/Message/);
    expect(messageInput).toHaveAttribute("aria-required", "true");

    fireEvent.change(messageInput, { target: { value: "   " } });
    expect(screen.queryByText("Add a message before publishing.")).not.toBeInTheDocument();

    const saveButton = screen.getByRole("button", { name: "Save banner" });
    expect(saveButton).toBeEnabled();
    fireEvent.click(saveButton);

    expect(await screen.findByText("Add a message before publishing.")).toBeInTheDocument();
    expect(mutateAsync).not.toHaveBeenCalled();
    expect(messageInput).toHaveFocus();
  });

  it("allows unpublishing without a message", async () => {
    const mutateAsync = mockHooks({ enabled: false, message: "", severity: "info", revision: "" });
    renderWithProviders(<UserBannerSettings />);
    fireEvent.click(screen.getByRole("button", { name: "Save banner" }));

    await waitFor(() =>
      expect(mutateAsync).toHaveBeenCalledWith({ enabled: false, message: "", severity: "info" }),
    );
  });

  it("locks submit while in flight and ignores duplicate clicks", async () => {
    let resolveSave!: (value: UserBanner) => void;
    const mutateAsync = vi.fn(
      () =>
        new Promise<UserBanner>((resolve) => {
          resolveSave = resolve;
        }),
    );
    mockHooks(publishedBanner, mutateAsync);
    renderWithProviders(<UserBannerSettings />);

    const saveButton = screen.getByRole("button", { name: "Save banner" });
    fireEvent.click(saveButton);
    fireEvent.click(saveButton);

    const savingButton = await screen.findByRole("button", { name: "Saving..." });
    expect(savingButton).toBeDisabled();
    expect(savingButton).toHaveAttribute("aria-busy", "true");
    expect(mutateAsync).toHaveBeenCalledTimes(1);

    resolveSave({ ...publishedBanner, revision: "rev-b" });
    expect(await screen.findByText("Saved")).toBeInTheDocument();
  });

  it("maps server field errors to the field and keeps the user input", async () => {
    const mutateAsync = vi.fn().mockRejectedValue(
      new ApiError("Validation error", 422, {
        detail: [{ loc: ["body", "message"], msg: "Banner message is too long" }],
      }),
    );
    mockHooks(publishedBanner, mutateAsync);
    renderWithProviders(<UserBannerSettings />);

    const messageInput = screen.getByLabelText(/Message/);
    fireEvent.change(messageInput, { target: { value: "Edited draft" } });
    fireEvent.click(screen.getByRole("button", { name: "Save banner" }));

    expect(await screen.findByText("Banner message is too long")).toBeInTheDocument();
    expect(messageInput).toHaveValue("Edited draft");
    expect(messageInput).toHaveAttribute("aria-invalid", "true");
    expect(messageInput).toHaveFocus();
  });

  it("shows unmatched server errors in an alert and preserves the draft", async () => {
    const mutateAsync = vi.fn().mockRejectedValue(new ApiError("DB down", 500, { detail: "DB down" }));
    mockHooks(publishedBanner, mutateAsync);
    renderWithProviders(<UserBannerSettings />);

    const messageInput = screen.getByLabelText(/Message/);
    fireEvent.change(messageInput, { target: { value: "Edited draft" } });
    fireEvent.click(screen.getByRole("button", { name: "Save banner" }));

    await waitFor(() => {
      const destructive = screen
        .getAllByRole("alert")
        .find((el) => el.getAttribute("data-variant") === "destructive");
      expect(destructive).toHaveTextContent("DB down");
    });
    expect(messageInput).toHaveValue("Edited draft");
  });

  it.each([
    ["info", "Info"],
    ["warning", "Warning"],
    ["error", "Error"],
  ])("shows the %s severity by its human label", (severity, label) => {
    mockHooks({ ...publishedBanner, severity: severity as UserBanner["severity"] });
    renderWithProviders(<UserBannerSettings />);

    expect(screen.getByRole("combobox", { name: "Banner severity" })).toHaveTextContent(label);
  });
});
