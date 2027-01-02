import { describe, it, expect, vi, beforeEach } from "vitest";
import { renderHook, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import React, { ReactNode } from "react";
import { useUpdateProject } from "./useUpdateProject";
import { projectKeys, ProjectResponse } from "./useProjects";

vi.mock("@/components/networking", async () => {
  const { createApiClient } = await import("@/lib/http/client");
  return {
    apiClient: createApiClient({
      getBaseUrl: () => "",
      getAuthHeaderName: () => "Authorization",
      onError: vi.fn(),
    }),
  };
});

const mockUseAuthorized = vi.fn();
vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: () => mockUseAuthorized(),
}));

const mockProject: ProjectResponse = {
  project_id: "proj-1",
  project_alias: "Test Project",
  description: "A test project",
  team_id: "team-1",
  budget_id: null,
  metadata: null,
  models: ["gpt-4"],
  spend: 25.0,
  model_spend: null,
  model_rpm_limit: null,
  model_tpm_limit: null,
  blocked: false,
  object_permission_id: null,
  created_at: "2024-01-01T00:00:00Z",
  created_by: "user-1",
  updated_at: "2024-01-02T00:00:00Z",
  updated_by: "user-1",
  litellm_budget_table: null,
};

function makeWrapper(queryClient: QueryClient) {
  return ({ children }: { children: ReactNode }) =>
    React.createElement(QueryClientProvider, { client: queryClient }, children);
}

describe("useUpdateProject", () => {
  let queryClient: QueryClient;

  beforeEach(() => {
    queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false }, mutations: { retry: false } },
    });
    vi.clearAllMocks();
    global.fetch = vi.fn();
    mockUseAuthorized.mockReturnValue({ accessToken: "test-token", userRole: "Admin" });
  });

  it("should render", () => {
    const { result } = renderHook(() => useUpdateProject(), {
      wrapper: makeWrapper(queryClient),
    });
    expect(result.current.mutate).toBeDefined();
  });

  it("should POST to /project/update and return the updated project", async () => {
    const updated = { ...mockProject, project_alias: "Updated Name" };
    (global.fetch as ReturnType<typeof vi.fn>).mockResolvedValue(
      new Response(JSON.stringify(updated), { status: 200, headers: { "content-type": "application/json" } }),
    );
    const { result } = renderHook(() => useUpdateProject(), {
      wrapper: makeWrapper(queryClient),
    });
    const params = {
      project_alias: "Updated Name",
      model_itpm_limit: { "gpt-4": 150 },
      model_otpm_limit: { "gpt-4": 250 },
    };
    const expectedBody = {
      project_id: "proj-1",
      project_alias: "Updated Name",
      model_itpm_limit: { "gpt-4": 150 },
      model_otpm_limit: { "gpt-4": 250 },
    };
    const data = await result.current.mutateAsync({
      projectId: "proj-1",
      params,
    });
    expect(data).toEqual(updated);
    const [url, init] = (global.fetch as any).mock.calls[0];
    expect(url).toContain("/project/update");
    expect(JSON.parse(init.body)).toMatchObject(expectedBody);
  });

  it("should invalidate project queries on success", async () => {
    (global.fetch as ReturnType<typeof vi.fn>).mockResolvedValue(
      new Response(JSON.stringify(mockProject), { status: 200, headers: { "content-type": "application/json" } }),
    );
    const invalidateSpy = vi.spyOn(queryClient, "invalidateQueries");
    const { result } = renderHook(() => useUpdateProject(), {
      wrapper: makeWrapper(queryClient),
    });
    await result.current.mutateAsync({ projectId: "proj-1", params: {} });
    expect(invalidateSpy).toHaveBeenCalledWith({ queryKey: projectKeys.all });
  });

  it("should set isError when the request fails", async () => {
    (global.fetch as ReturnType<typeof vi.fn>).mockResolvedValue(
      new Response(JSON.stringify({ error: "Server error" }), {
        status: 500,
        headers: { "content-type": "application/json" },
      }),
    );
    const { result } = renderHook(() => useUpdateProject(), {
      wrapper: makeWrapper(queryClient),
    });
    result.current.mutateAsync({ projectId: "proj-1", params: {} }).catch(() => {});
    await waitFor(() => expect(result.current.isError).toBe(true));
  });

  it("should throw when accessToken is missing", async () => {
    mockUseAuthorized.mockReturnValue({ accessToken: null, userRole: "Admin" });
    const { result } = renderHook(() => useUpdateProject(), {
      wrapper: makeWrapper(queryClient),
    });
    await expect(result.current.mutateAsync({ projectId: "proj-1", params: {} })).rejects.toThrow(
      "Access token is required",
    );
    expect(global.fetch).not.toHaveBeenCalled();
  });
});
