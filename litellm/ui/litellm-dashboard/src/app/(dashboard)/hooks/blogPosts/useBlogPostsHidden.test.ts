import { getUiSettings } from "@/components/networking";
import { useControlPlane } from "@/contexts/ControlPlaneContext";
import { shouldRetry } from "@/contexts/ReactQueryProvider";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, renderHook, waitFor } from "@testing-library/react";
import React, { type ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { useUISettings } from "../uiSettings/useUISettings";
import { useBlogPosts } from "./useBlogPosts";
import { useBlogPostsHidden } from "./useBlogPostsHidden";

vi.mock("@/components/networking", () => ({
  getProxyBaseUrl: () => "http://localhost",
  getUiSettings: vi.fn(),
}));

vi.mock("@/contexts/ControlPlaneContext", () => ({ useControlPlane: vi.fn(() => null) }));

const BLOG_POSTS_URL = "http://localhost/public/litellm_blog_posts";

describe("useBlogPostsHidden", () => {
  const fetchMock = vi.fn(async () => Response.json({ posts: [] }));
  let queryClient: QueryClient;

  beforeEach(() => {
    queryClient = new QueryClient({ defaultOptions: { queries: { retry: shouldRetry, retryDelay: 0 } } });
    vi.clearAllMocks();
    vi.stubGlobal("fetch", fetchMock);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    vi.mocked(useControlPlane).mockReturnValue(null);
    window.localStorage.clear();
  });

  const renderBlogHooks = () =>
    renderHook(() => ({ hidden: useBlogPostsHidden(), settings: useUISettings(), blog: useBlogPosts() }), {
      wrapper: ({ children }: { children: ReactNode }) =>
        React.createElement(QueryClientProvider, { client: queryClient }, children),
    });

  it("keeps blog posts hidden and never requests them when the UI settings cannot be loaded", async () => {
    vi.mocked(getUiSettings).mockRejectedValue(new Error("Database not connected"));
    const { result } = renderBlogHooks();
    await waitFor(() => expect(result.current.settings.isError).toBe(true));
    expect(result.current.hidden).toBe(true);
    await waitFor(() => expect(queryClient.isFetching()).toBe(0));
    expect(fetchMock).not.toHaveBeenCalledWith(BLOG_POSTS_URL);
  });

  it("shows blog posts and requests them once the UI settings load with the setting off", async () => {
    vi.mocked(getUiSettings).mockResolvedValue({ values: { disable_blog_posts: false } });
    const { result } = renderBlogHooks();
    await waitFor(() => expect(result.current.blog.isSuccess).toBe(true));
    expect(result.current.hidden).toBe(false);
    expect(fetchMock).toHaveBeenCalledWith(BLOG_POSTS_URL);
  });

  it("keeps the last loaded setting when a later settings refetch fails", async () => {
    vi.mocked(getUiSettings).mockResolvedValue({ values: { disable_blog_posts: false } });
    const { result } = renderBlogHooks();
    await waitFor(() => expect(result.current.settings.isSuccess).toBe(true));
    expect(result.current.hidden).toBe(false);
    vi.mocked(getUiSettings).mockRejectedValue(new Error("Database not connected"));
    await act(() => result.current.settings.refetch());
    await waitFor(() => expect(result.current.settings.isError).toBe(true));
    expect(result.current.hidden).toBe(false);
  });

  it("follows only the per-browser switch in control-plane mode, where the UI settings are never requested", async () => {
    vi.mocked(useControlPlane).mockReturnValue({} as NonNullable<ReturnType<typeof useControlPlane>>);
    const { result } = renderBlogHooks();
    await waitFor(() => expect(result.current.blog.isSuccess).toBe(true));
    expect(result.current.hidden).toBe(false);
    expect(fetchMock).toHaveBeenCalledWith(BLOG_POSTS_URL);

    act(() => {
      window.localStorage.setItem("disableBlogPosts", "true");
      window.dispatchEvent(new StorageEvent("storage", { key: "disableBlogPosts" }));
    });
    expect(result.current.hidden).toBe(true);
    expect(getUiSettings).not.toHaveBeenCalled();
  });
});
