import { registerAuthHeaderNameGetter, registerAuthTokenGetter, registerBaseUrlGetter } from "@/lib/http/runtime";
import { act, fireEvent, renderWithProviders, screen, testQueryClient, waitFor } from "@/../tests/test-utils";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { LensExclusions } from "./LensExclusions";
import { LensPrivacyPreference } from "./LensPrivacyPreference";

const network = vi.fn<typeof fetch>();
const preference = (allowed: boolean, excluded: boolean, optedOut: boolean) =>
  Response.json({ allow_lens_self_opt_out: allowed, excluded, opted_out: optedOut });
const optOutName = "Opt out of Lens collection";
const exclusionLabel = "Excluded by an admin";

beforeEach(() => {
  network.mockReset();
  vi.stubGlobal("fetch", network);
  registerBaseUrlGetter(() => "http://localhost");
});

afterEach(() => {
  testQueryClient.clear();
  registerAuthHeaderNameGetter(() => "Authorization");
  registerAuthTokenGetter(() => null);
  registerBaseUrlGetter(() => "");
  vi.unstubAllGlobals();
});

describe("Lens privacy preference", () => {
  it("shows a load error and lets the user retry their Lens preference", async () => {
    network
      .mockResolvedValueOnce(Response.json({ detail: "Service unavailable" }, { status: 503 }))
      .mockResolvedValueOnce(preference(true, false, true));
    renderWithProviders(<LensPrivacyPreference userId="member" />);

    expect(await screen.findByRole("alert")).toHaveTextContent("Could not load your Lens preference.");
    expect(screen.queryByRole("switch", { name: optOutName })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Retry" }));

    expect(await screen.findByRole("switch", { name: optOutName })).toBeChecked();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("keeps the last privacy status visible when a background refresh fails", async () => {
    network
      .mockResolvedValueOnce(preference(true, true, true))
      .mockResolvedValueOnce(Response.json({ detail: "Service unavailable" }, { status: 503 }));
    renderWithProviders(<LensPrivacyPreference userId="member" />);
    expect(await screen.findByRole("switch", { name: optOutName })).toBeChecked();
    await act(async () => {
      await testQueryClient.refetchQueries();
    });
    expect(await screen.findByRole("alert")).toBeVisible();
    expect(screen.getByRole("switch", { name: optOutName })).toBeChecked();
    expect(screen.getByText(exclusionLabel)).toBeVisible();
  });

  it("shows the admin exclusion without showing a personal switch when self-service is off", async () => {
    network.mockResolvedValueOnce(preference(false, true, false));
    renderWithProviders(<LensPrivacyPreference userId="member" />);
    expect(await screen.findByText(exclusionLabel)).toBeVisible();
    expect(screen.queryByRole("switch", { name: optOutName })).not.toBeInTheDocument();
  });

  it("keeps the saved opt-out when an earlier background refresh finishes late", async () => {
    const stale = Promise.withResolvers<Response>();
    network
      .mockResolvedValueOnce(preference(true, false, false))
      .mockReturnValueOnce(stale.promise)
      .mockResolvedValueOnce(preference(true, false, true));
    renderWithProviders(<LensPrivacyPreference userId="member" />);
    const toggle = await screen.findByRole("switch", { name: optOutName });
    const reload = testQueryClient.refetchQueries();
    await waitFor(() => expect(network).toHaveBeenCalledTimes(2));
    fireEvent.click(toggle);
    await waitFor(() => expect(toggle).toBeChecked());
    await act(async () => {
      stale.resolve(preference(true, false, false));
      await reload;
    });
    expect(testQueryClient.getQueryData(["lens-privacy", "preference", "member"])).toMatchObject({ opted_out: true });
    expect(toggle).toBeChecked();
  });

  it("changes the user's preference independently of an admin exclusion", async () => {
    const session = "dashboard-session";
    registerAuthTokenGetter(() => session);
    registerAuthHeaderNameGetter(() => "X-Dashboard-Key");
    registerBaseUrlGetter(() => "https://proxy.example.test");
    network.mockResolvedValueOnce(preference(true, true, false)).mockResolvedValueOnce(preference(true, true, true));
    renderWithProviders(<LensPrivacyPreference userId="member" />);

    const toggle = await screen.findByRole("switch", { name: optOutName });
    expect(toggle).not.toBeChecked();
    expect(screen.getByText(exclusionLabel)).toBeVisible();
    fireEvent.click(toggle);
    await waitFor(() => expect(toggle).toBeChecked());
    expect(screen.getByText(exclusionLabel)).toBeVisible();

    const [request] = network.mock.calls[1];
    const patch = new Request(request);
    expect(patch.method).toBe("PATCH");
    expect(patch.url).toBe("https://proxy.example.test/lens/privacy/me");
    expect(new Request(network.mock.calls[0][0]).headers.get("X-Dashboard-Key")).toBe(`Bearer ${session}`);
    expect(patch.headers.get("X-Dashboard-Key")).toBe(`Bearer ${session}`);
    expect(patch.credentials).toBe("same-origin");
    expect(await patch.json()).toEqual({ opted_out: true });
  });
});

describe("Lens exclusions", () => {
  it("confirms an exclusion even when it sorts beyond the loaded page", async () => {
    const firstPage = () => Response.json({ user_ids: ["first"], next_cursor: "first" });
    network
      .mockResolvedValueOnce(firstPage())
      .mockResolvedValueOnce(Response.json({ user_id: "last", excluded: true }))
      .mockResolvedValueOnce(firstPage());
    renderWithProviders(<LensExclusions adminId="admin" />);

    expect(await screen.findByRole("cell", { name: "first" })).toBeVisible();
    fireEvent.change(screen.getByRole("textbox", { name: "User ID" }), { target: { value: "last" } });
    fireEvent.click(screen.getByRole("button", { name: "Add exclusion" }));

    expect(await screen.findByText("Excluded last from Lens collection.")).toBeVisible();
    expect(screen.queryByRole("cell", { name: "last" })).not.toBeInTheDocument();
  });

  it("adds a user, refreshes the table, and removes that user's exclusion", async () => {
    const target = "qa@example.test";
    const page = (...userIds: string[]) => Response.json({ user_ids: userIds, next_cursor: null });
    network
      .mockResolvedValueOnce(page("kept-user"))
      .mockResolvedValueOnce(Response.json({ user_id: target, excluded: true }))
      .mockResolvedValueOnce(page("kept-user", target))
      .mockResolvedValueOnce(Response.json({ user_id: target, excluded: false }))
      .mockResolvedValueOnce(page("kept-user"));

    renderWithProviders(<LensExclusions adminId="admin" />);
    expect(await screen.findByRole("cell", { name: "kept-user" })).toBeVisible();
    const add = screen.getByRole("button", { name: "Add exclusion" });
    expect(add).toBeDisabled();
    fireEvent.change(screen.getByRole("textbox", { name: "User ID" }), { target: { value: " qa@example.test " } });
    fireEvent.click(add);
    expect(await screen.findByRole("cell", { name: "qa@example.test" })).toBeVisible();
    fireEvent.click(screen.getByRole("button", { name: "Remove exclusion for qa@example.test" }));
    await waitFor(() => expect(screen.queryByRole("cell", { name: "qa@example.test" })).not.toBeInTheDocument());
    expect(screen.getByRole("cell", { name: "kept-user" })).toBeVisible();
    const path = "/lens/admin/privacy/exclusions";
    const targetPath = path + "/qa%40example.test";
    expect(
      network.mock.calls.map(([input]) => {
        const request = new Request(input);
        return [request.method, new URL(request.url).pathname];
      }),
    ).toEqual([
      ["GET", path],
      ["PUT", targetPath],
      ["GET", path],
      ["DELETE", targetPath],
      ["GET", path],
    ]);
  });

  it("adds an exclusion once when the button is clicked again right after the first click", async () => {
    const page = (...userIds: string[]) => Response.json({ user_ids: userIds, next_cursor: null });
    network.mockImplementation(async (input) =>
      new Request(input).method === "PUT" ? Response.json({ user_id: "qa-user", excluded: true }) : page("kept-user"),
    );
    renderWithProviders(<LensExclusions adminId="admin" />);
    await screen.findByRole("cell", { name: "kept-user" });
    fireEvent.change(screen.getByRole("textbox", { name: "User ID" }), { target: { value: "qa-user" } });

    const add = screen.getByRole("button", { name: "Add exclusion" });
    fireEvent.click(add);
    fireEvent.click(add);

    expect(await screen.findByText("Excluded qa-user from Lens collection.")).toBeVisible();
    expect(network.mock.calls.filter(([input]) => new Request(input).method === "PUT")).toHaveLength(1);
  });

  it("loads the next cursor without dropping exclusions from the first page", async () => {
    network.mockResolvedValueOnce(Response.json({ user_ids: ["first"], next_cursor: "first" }));
    network.mockResolvedValueOnce(Response.json({ user_ids: ["second"], next_cursor: null }));
    renderWithProviders(<LensExclusions adminId="admin" />);

    fireEvent.click(await screen.findByRole("button", { name: "Load more" }));
    expect(await screen.findByRole("cell", { name: "second" })).toBeVisible();
    expect(screen.getByRole("cell", { name: "first" })).toBeVisible();
    expect(screen.queryByRole("button", { name: "Load more" })).not.toBeInTheDocument();
    const [request] = network.mock.calls[1];
    expect(new URL(new Request(request).url).searchParams.get("cursor")).toBe("first");
  });
});
