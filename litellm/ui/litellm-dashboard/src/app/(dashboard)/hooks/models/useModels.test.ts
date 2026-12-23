import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, renderHook, waitFor } from "@testing-library/react";
import React, { ReactNode } from "react";
import { beforeEach, describe, expect, it, onTestFinished, vi } from "vitest";
import {
  AUTO_ROUTER_LIST_STALE_MS,
  isAutoRouterDeployment,
  selectAutoRouterModelGroups,
  selectModelAccessGroupMembers,
  selectPlainChatModelGroups,
  useAllProxyModels,
  useAutoRouterModelGroups,
  useAutoRouters,
  useShowCreatedAutoRouter,
  useInfiniteModelInfo,
  useModelHub,
  useModelAccessGroupMembers,
  useModelAccessGroupNames,
  useModelsInfo,
  usePlainChatModelGroups,
  useSelectedTeamModels,
  useUserModels,
  type AllProxyModelsResponse,
  type AutoRouterCandidateDeployment,
  type AutoRouterDeployment,
  type PaginatedModelInfoResponse,
  type ProxyModel,
} from "./useModels";

vi.mock("@/components/networking", () => ({
  modelInfoCall: vi.fn(),
  modelHubCall: vi.fn(),
  modelAvailableCall: vi.fn(),
}));

const mockUseAuthorized = vi.fn();
vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: () => mockUseAuthorized(),
}));

import { modelAvailableCall, modelHubCall, modelInfoCall } from "@/components/networking";

const mockProxyModel: ProxyModel = {
  id: "model-1",
  object: "model",
  created: 1234567890,
  owned_by: "openai",
};

const mockPaginatedModelInfoResponse: PaginatedModelInfoResponse = {
  data: [{ id: "model-1", name: "Test Model" }],
  total_count: 1,
  current_page: 1,
  total_pages: 1,
  size: 50,
};

const mockAllProxyModelsResponse: AllProxyModelsResponse = {
  data: [mockProxyModel],
};

describe("useModelsInfo", () => {
  let queryClient: QueryClient;

  beforeEach(() => {
    queryClient = new QueryClient({
      defaultOptions: {
        queries: {
          retry: false,
        },
      },
    });

    vi.clearAllMocks();

    mockUseAuthorized.mockReturnValue({
      accessToken: "test-access-token",
      userId: "test-user-id",
      userRole: "Admin",
      token: "test-token",
      userEmail: "test@example.com",
      premiumUser: false,
      disabledPersonalKeyCreation: null,
      showSSOBanner: false,
    });
  });

  const wrapper = ({ children }: { children: ReactNode }) =>
    React.createElement(QueryClientProvider, { client: queryClient }, children);

  it("should render without crashing", () => {
    (modelInfoCall as any).mockResolvedValue(mockPaginatedModelInfoResponse);

    const { result } = renderHook(() => useModelsInfo(), { wrapper });

    expect(result.current).toBeDefined();
  });

  it("should return models data when query is successful", async () => {
    (modelInfoCall as any).mockResolvedValue(mockPaginatedModelInfoResponse);

    const { result } = renderHook(() => useModelsInfo(), { wrapper });

    expect(result.current.isLoading).toBe(true);
    expect(result.current.data).toBeUndefined();

    await waitFor(() => {
      expect(result.current.isLoading).toBe(false);
      expect(result.current.isSuccess).toBe(true);
    });

    expect(result.current.data).toEqual(mockPaginatedModelInfoResponse);
    expect(result.current.error).toBeNull();
    expect(modelInfoCall).toHaveBeenCalledWith(
      "test-access-token",
      "test-user-id",
      "Admin",
      1,
      50,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      // exclude_auto_routers defaults off: only the Models + Endpoints table opts in, so
      // every other consumer of this hook keeps seeing auto-routers.
      false,
      undefined,
      undefined,
      false,
      undefined,
      {},
    );
    expect(modelInfoCall).toHaveBeenCalledTimes(1);
  });

  it("keeps saved model parameters separate from hydrated parameters in the query cache", async () => {
    vi.mocked(modelInfoCall).mockImplementation(async (...args) => ({
      ...mockPaginatedModelInfoResponse,
      data: [{ litellm_params: args[15]?.useStoredParams ? {} : { litellm_image_enabled: false } }],
    }));
    const { result } = renderHook(
      () => ({
        hydrated: useModelsInfo(1, 50, undefined, "model-1"),
        stored: useModelsInfo(
          1,
          50,
          undefined,
          "model-1",
          undefined,
          undefined,
          undefined,
          false,
          undefined,
          undefined,
          false,
          undefined,
          { useStoredParams: true },
        ),
      }),
      { wrapper },
    );
    await waitFor(() => expect(result.current.stored.isSuccess && result.current.hydrated.isSuccess).toBe(true));
    expect(result.current.stored.data?.data[0].litellm_params).toEqual({});
    expect(result.current.hydrated.data?.data[0].litellm_params).toEqual({ litellm_image_enabled: false });
  });

  it("should use custom page and size parameters", async () => {
    (modelInfoCall as any).mockResolvedValue(mockPaginatedModelInfoResponse);

    const { result } = renderHook(() => useModelsInfo(2, 25), { wrapper });

    await waitFor(() => {
      expect(result.current.isLoading).toBe(false);
    });

    expect(modelInfoCall).toHaveBeenCalledWith(
      "test-access-token",
      "test-user-id",
      "Admin",
      2,
      25,
      undefined,
      undefined,
      undefined,
      undefined,
      undefined,
      // exclude_auto_routers defaults off: only the Models + Endpoints table opts in, so
      // every other consumer of this hook keeps seeing auto-routers.
      false,
      undefined,
      undefined,
      false,
      undefined,
      {},
    );
  });

  it("should handle error when modelInfoCall fails", async () => {
    const errorMessage = "Failed to fetch models";
    const testError = new Error(errorMessage);

    (modelInfoCall as any).mockRejectedValue(testError);

    const { result } = renderHook(() => useModelsInfo(), { wrapper });

    expect(result.current.isLoading).toBe(true);

    await waitFor(() => {
      expect(result.current.isLoading).toBe(false);
      expect(result.current.isError).toBe(true);
    });

    expect(result.current.error).toEqual(testError);
    expect(result.current.data).toBeUndefined();
    expect(modelInfoCall).toHaveBeenCalledTimes(1);
  });

  it("should not execute query when accessToken is missing", () => {
    mockUseAuthorized.mockReturnValue({
      accessToken: null,
      userId: "test-user-id",
      userRole: "Admin",
      token: null,
      userEmail: "test@example.com",
      premiumUser: false,
      disabledPersonalKeyCreation: null,
      showSSOBanner: false,
    });

    const { result } = renderHook(() => useModelsInfo(), { wrapper });

    expect(result.current.isLoading).toBe(false);
    expect(result.current.data).toBeUndefined();
    expect(result.current.isFetched).toBe(false);
    expect(modelInfoCall).not.toHaveBeenCalled();
  });

  it("should not execute query when userId is missing", () => {
    mockUseAuthorized.mockReturnValue({
      accessToken: "test-access-token",
      userId: null,
      userRole: "Admin",
      token: "test-token",
      userEmail: "test@example.com",
      premiumUser: false,
      disabledPersonalKeyCreation: null,
      showSSOBanner: false,
    });

    const { result } = renderHook(() => useModelsInfo(), { wrapper });

    expect(result.current.isLoading).toBe(false);
    expect(result.current.data).toBeUndefined();
    expect(result.current.isFetched).toBe(false);
    expect(modelInfoCall).not.toHaveBeenCalled();
  });

  it("should not execute query when userRole is missing", () => {
    mockUseAuthorized.mockReturnValue({
      accessToken: "test-access-token",
      userId: "test-user-id",
      userRole: null,
      token: "test-token",
      userEmail: "test@example.com",
      premiumUser: false,
      disabledPersonalKeyCreation: null,
      showSSOBanner: false,
    });

    const { result } = renderHook(() => useModelsInfo(), { wrapper });

    expect(result.current.isLoading).toBe(false);
    expect(result.current.data).toBeUndefined();
    expect(result.current.isFetched).toBe(false);
    expect(modelInfoCall).not.toHaveBeenCalled();
  });

  it("should not execute query when all required auth values are missing", () => {
    mockUseAuthorized.mockReturnValue({
      accessToken: null,
      userId: null,
      userRole: null,
      token: null,
      userEmail: "test@example.com",
      premiumUser: false,
      disabledPersonalKeyCreation: null,
      showSSOBanner: false,
    });

    const { result } = renderHook(() => useModelsInfo(), { wrapper });

    expect(result.current.isLoading).toBe(false);
    expect(result.current.data).toBeUndefined();
    expect(result.current.isFetched).toBe(false);
    expect(modelInfoCall).not.toHaveBeenCalled();
  });
});

describe("useModelHub", () => {
  let queryClient: QueryClient;

  beforeEach(() => {
    queryClient = new QueryClient({
      defaultOptions: {
        queries: {
          retry: false,
        },
      },
    });

    vi.clearAllMocks();

    mockUseAuthorized.mockReturnValue({
      accessToken: "test-access-token",
      userId: "test-user-id",
      userRole: "Admin",
      token: "test-token",
      userEmail: "test@example.com",
      premiumUser: false,
      disabledPersonalKeyCreation: null,
      showSSOBanner: false,
    });
  });

  const wrapper = ({ children }: { children: ReactNode }) =>
    React.createElement(QueryClientProvider, { client: queryClient }, children);

  it("should render without crashing", () => {
    (modelHubCall as any).mockResolvedValue({ data: [] });

    const { result } = renderHook(() => useModelHub(), { wrapper });

    expect(result.current).toBeDefined();
  });

  it("should return model hub data when query is successful", async () => {
    const mockHubData = { data: [{ id: "hub-1", name: "Test Hub" }] };
    (modelHubCall as any).mockResolvedValue(mockHubData);

    const { result } = renderHook(() => useModelHub(), { wrapper });

    expect(result.current.isLoading).toBe(true);
    expect(result.current.data).toBeUndefined();

    await waitFor(() => {
      expect(result.current.isLoading).toBe(false);
      expect(result.current.isSuccess).toBe(true);
    });

    expect(result.current.data).toEqual(mockHubData);
    expect(result.current.error).toBeNull();
    expect(modelHubCall).toHaveBeenCalledWith("test-access-token");
    expect(modelHubCall).toHaveBeenCalledTimes(1);
  });

  it("should handle error when modelHubCall fails", async () => {
    const errorMessage = "Failed to fetch model hub";
    const testError = new Error(errorMessage);

    (modelHubCall as any).mockRejectedValue(testError);

    const { result } = renderHook(() => useModelHub(), { wrapper });

    expect(result.current.isLoading).toBe(true);

    await waitFor(() => {
      expect(result.current.isLoading).toBe(false);
      expect(result.current.isError).toBe(true);
    });

    expect(result.current.error).toEqual(testError);
    expect(result.current.data).toBeUndefined();
    expect(modelHubCall).toHaveBeenCalledTimes(1);
  });

  it("should not execute query when accessToken is missing", () => {
    mockUseAuthorized.mockReturnValue({
      accessToken: null,
      userId: "test-user-id",
      userRole: "Admin",
      token: null,
      userEmail: "test@example.com",
      premiumUser: false,
      disabledPersonalKeyCreation: null,
      showSSOBanner: false,
    });

    const { result } = renderHook(() => useModelHub(), { wrapper });

    expect(result.current.isLoading).toBe(false);
    expect(result.current.data).toBeUndefined();
    expect(result.current.isFetched).toBe(false);
    expect(modelHubCall).not.toHaveBeenCalled();
  });
});

describe("useAllProxyModels", () => {
  let queryClient: QueryClient;

  beforeEach(() => {
    queryClient = new QueryClient({
      defaultOptions: {
        queries: {
          retry: false,
        },
      },
    });

    vi.clearAllMocks();

    mockUseAuthorized.mockReturnValue({
      accessToken: "test-access-token",
      userId: "test-user-id",
      userRole: "Admin",
      token: "test-token",
      userEmail: "test@example.com",
      premiumUser: false,
      disabledPersonalKeyCreation: null,
      showSSOBanner: false,
    });
  });

  const wrapper = ({ children }: { children: ReactNode }) =>
    React.createElement(QueryClientProvider, { client: queryClient }, children);

  it("should render without crashing", () => {
    (modelAvailableCall as any).mockResolvedValue(mockAllProxyModelsResponse);

    const { result } = renderHook(() => useAllProxyModels(), { wrapper });

    expect(result.current).toBeDefined();
  });

  it("should return all proxy models data when query is successful", async () => {
    (modelAvailableCall as any).mockResolvedValue(mockAllProxyModelsResponse);

    const { result } = renderHook(() => useAllProxyModels(), { wrapper });

    expect(result.current.isLoading).toBe(true);
    expect(result.current.data).toBeUndefined();

    await waitFor(() => {
      expect(result.current.isLoading).toBe(false);
      expect(result.current.isSuccess).toBe(true);
    });

    expect(result.current.data).toEqual(mockAllProxyModelsResponse);
    expect(result.current.error).toBeNull();
    expect(modelAvailableCall).toHaveBeenCalledWith(
      "test-access-token",
      "test-user-id",
      "Admin",
      true,
      null,
      true,
      false,
      "expand",
    );
    expect(modelAvailableCall).toHaveBeenCalledTimes(1);
  });

  it("should handle error when modelAvailableCall fails", async () => {
    const errorMessage = "Failed to fetch proxy models";
    const testError = new Error(errorMessage);

    (modelAvailableCall as any).mockRejectedValue(testError);

    const { result } = renderHook(() => useAllProxyModels(), { wrapper });

    expect(result.current.isLoading).toBe(true);

    await waitFor(() => {
      expect(result.current.isLoading).toBe(false);
      expect(result.current.isError).toBe(true);
    });

    expect(result.current.error).toEqual(testError);
    expect(result.current.data).toBeUndefined();
    expect(modelAvailableCall).toHaveBeenCalledTimes(1);
  });

  it("should not execute query when accessToken is missing", () => {
    mockUseAuthorized.mockReturnValue({
      accessToken: null,
      userId: "test-user-id",
      userRole: "Admin",
      token: null,
      userEmail: "test@example.com",
      premiumUser: false,
      disabledPersonalKeyCreation: null,
      showSSOBanner: false,
    });

    const { result } = renderHook(() => useAllProxyModels(), { wrapper });

    expect(result.current.isLoading).toBe(false);
    expect(result.current.data).toBeUndefined();
    expect(result.current.isFetched).toBe(false);
    expect(modelAvailableCall).not.toHaveBeenCalled();
  });

  it("should not execute query when userId is missing", () => {
    mockUseAuthorized.mockReturnValue({
      accessToken: "test-access-token",
      userId: null,
      userRole: "Admin",
      token: "test-token",
      userEmail: "test@example.com",
      premiumUser: false,
      disabledPersonalKeyCreation: null,
      showSSOBanner: false,
    });

    const { result } = renderHook(() => useAllProxyModels(), { wrapper });

    expect(result.current.isLoading).toBe(false);
    expect(result.current.data).toBeUndefined();
    expect(result.current.isFetched).toBe(false);
    expect(modelAvailableCall).not.toHaveBeenCalled();
  });

  it("should not execute query when userRole is missing", () => {
    mockUseAuthorized.mockReturnValue({
      accessToken: "test-access-token",
      userId: "test-user-id",
      userRole: null,
      token: "test-token",
      userEmail: "test@example.com",
      premiumUser: false,
      disabledPersonalKeyCreation: null,
      showSSOBanner: false,
    });

    const { result } = renderHook(() => useAllProxyModels(), { wrapper });

    expect(result.current.isLoading).toBe(false);
    expect(result.current.data).toBeUndefined();
    expect(result.current.isFetched).toBe(false);
    expect(modelAvailableCall).not.toHaveBeenCalled();
  });
});

describe("useUserModels", () => {
  let queryClient: QueryClient;

  beforeEach(() => {
    queryClient = new QueryClient({
      defaultOptions: {
        queries: {
          retry: false,
        },
      },
    });

    vi.clearAllMocks();

    mockUseAuthorized.mockReturnValue({
      accessToken: "test-access-token",
      userId: "test-user-id",
      userRole: "Admin",
      token: "test-token",
      userEmail: "test@example.com",
      premiumUser: false,
      disabledPersonalKeyCreation: null,
      showSSOBanner: false,
    });
  });

  const wrapper = ({ children }: { children: ReactNode }) =>
    React.createElement(QueryClientProvider, { client: queryClient }, children);

  it("maps the available-models response to a list of model ids", async () => {
    (modelAvailableCall as any).mockResolvedValue({
      data: [{ id: "gpt-4" }, { id: "claude-3-opus" }],
    });

    const { result } = renderHook(() => useUserModels(), { wrapper });

    await waitFor(() => {
      expect(result.current.isSuccess).toBe(true);
    });

    expect(result.current.data).toEqual(["gpt-4", "claude-3-opus"]);
    expect(modelAvailableCall).toHaveBeenCalledWith("test-access-token", "test-user-id", "Admin");
    expect(modelAvailableCall).toHaveBeenCalledTimes(1);
  });

  it("should not execute query when accessToken is missing", () => {
    mockUseAuthorized.mockReturnValue({
      accessToken: null,
      userId: "test-user-id",
      userRole: "Admin",
      token: null,
      userEmail: "test@example.com",
      premiumUser: false,
      disabledPersonalKeyCreation: null,
      showSSOBanner: false,
    });

    const { result } = renderHook(() => useUserModels(), { wrapper });

    expect(result.current.isFetched).toBe(false);
    expect(modelAvailableCall).not.toHaveBeenCalled();
  });
});

describe("useModelAccessGroupNames", () => {
  let queryClient: QueryClient;

  beforeEach(() => {
    queryClient = new QueryClient({
      defaultOptions: {
        queries: {
          retry: false,
        },
      },
    });

    vi.clearAllMocks();
    mockUseAuthorized.mockReturnValue({
      accessToken: "test-access-token",
      userId: "test-user-id",
      userRole: "Admin",
      token: "test-token",
      userEmail: "test@example.com",
      premiumUser: false,
      disabledPersonalKeyCreation: null,
      showSSOBanner: false,
    });
  });

  const wrapper = ({ children }: { children: ReactNode }) =>
    React.createElement(QueryClientProvider, { client: queryClient }, children);

  it("fetches and returns the caller's model access group names", async () => {
    vi.mocked(modelAvailableCall).mockResolvedValue({
      data: [
        { id: "repro-access-group", object: "model", created: 0, owned_by: "litellm" },
        { id: "another-access-group", object: "model", created: 0, owned_by: "litellm" },
      ],
    });

    const { result } = renderHook(() => useModelAccessGroupNames(), { wrapper });

    await waitFor(() => {
      expect(result.current).toEqual(new Set(["repro-access-group", "another-access-group"]));
    });

    expect(modelAvailableCall).toHaveBeenCalledWith(
      "test-access-token",
      "test-user-id",
      "Admin",
      false,
      null,
      true,
      true,
    );
  });

  it("returns undefined while the access-group lookup is pending", () => {
    vi.mocked(modelAvailableCall).mockReturnValue(new Promise<AllProxyModelsResponse>(() => undefined));

    const { result } = renderHook(() => useModelAccessGroupNames(), { wrapper });

    expect(result.current).toBeUndefined();
  });

  it("returns undefined until authorization is ready", () => {
    const unauthorizedContext = {
      accessToken: null,
      userId: null,
      userRole: null,
      token: null,
      userEmail: "test@example.com",
      premiumUser: false,
      disabledPersonalKeyCreation: null,
      showSSOBanner: false,
    };
    mockUseAuthorized.mockReturnValue(unauthorizedContext);

    const { result } = renderHook(() => useModelAccessGroupNames(), { wrapper });

    expect(result.current).toBeUndefined();
    expect(modelAvailableCall).not.toHaveBeenCalled();
  });

  it("returns an empty set when the access-group lookup fails", async () => {
    vi.mocked(modelAvailableCall).mockRejectedValue(new Error("lookup failed"));

    const { result } = renderHook(() => useModelAccessGroupNames(), { wrapper });

    await waitFor(() => expect(result.current).toBeDefined());
    expect(result.current?.size).toBe(0);
  });

  it("keeps cached access-group names after a failed refetch", async () => {
    vi.mocked(modelAvailableCall).mockResolvedValueOnce({
      data: [{ id: "repro-access-group", object: "model", created: 0, owned_by: "litellm" }],
    });

    const { result } = renderHook(() => useModelAccessGroupNames(), { wrapper });

    await waitFor(() => {
      expect(result.current?.has("repro-access-group")).toBe(true);
    });

    const queryKey = queryClient
      .getQueryCache()
      .getAll()
      .find((query) => {
        return query.queryKey[0] === "modelAccessGroupNames";
      })?.queryKey;
    expect(queryKey).toBeDefined();
    if (!queryKey) throw new Error("The access-group query was not created");

    vi.mocked(modelAvailableCall).mockRejectedValueOnce(new Error("refetch failed"));
    await act(async () => {
      await queryClient.refetchQueries({ queryKey });
    });

    await waitFor(() => {
      expect(queryClient.getQueryCache().find({ queryKey })?.state.status).toBe("error");
    });
    expect(result.current).toEqual(new Set(["repro-access-group"]));
  });
});

describe("useSelectedTeamModels", () => {
  let queryClient: QueryClient;

  beforeEach(() => {
    queryClient = new QueryClient({
      defaultOptions: {
        queries: {
          retry: false,
        },
      },
    });

    vi.clearAllMocks();

    mockUseAuthorized.mockReturnValue({
      accessToken: "test-access-token",
      userId: "test-user-id",
      userRole: "Admin",
      token: "test-token",
      userEmail: "test@example.com",
      premiumUser: false,
      disabledPersonalKeyCreation: null,
      showSSOBanner: false,
    });
  });

  const wrapper = ({ children }: { children: ReactNode }) =>
    React.createElement(QueryClientProvider, { client: queryClient }, children);

  it("should render without crashing", () => {
    (modelAvailableCall as any).mockResolvedValue(mockAllProxyModelsResponse);

    const { result } = renderHook(() => useSelectedTeamModels("team-1"), { wrapper });

    expect(result.current).toBeDefined();
  });

  it("should return team models data when query is successful", async () => {
    (modelAvailableCall as any).mockResolvedValue(mockAllProxyModelsResponse);

    const { result } = renderHook(() => useSelectedTeamModels("team-1"), { wrapper });

    expect(result.current.isLoading).toBe(true);
    expect(result.current.data).toBeUndefined();

    await waitFor(() => {
      expect(result.current.isLoading).toBe(false);
      expect(result.current.isSuccess).toBe(true);
    });

    expect(result.current.data).toEqual(mockAllProxyModelsResponse);
    expect(result.current.error).toBeNull();
    expect(modelAvailableCall).toHaveBeenCalledWith("test-access-token", "test-user-id", "Admin", true, "team-1");
    expect(modelAvailableCall).toHaveBeenCalledTimes(1);
  });

  it("should handle error when modelAvailableCall fails", async () => {
    const errorMessage = "Failed to fetch team models";
    const testError = new Error(errorMessage);

    (modelAvailableCall as any).mockRejectedValue(testError);

    const { result } = renderHook(() => useSelectedTeamModels("team-1"), { wrapper });

    expect(result.current.isLoading).toBe(true);

    await waitFor(() => {
      expect(result.current.isLoading).toBe(false);
      expect(result.current.isError).toBe(true);
    });

    expect(result.current.error).toEqual(testError);
    expect(result.current.data).toBeUndefined();
    expect(modelAvailableCall).toHaveBeenCalledTimes(1);
  });

  it("should not execute query when teamID is null", () => {
    const { result } = renderHook(() => useSelectedTeamModels(null), { wrapper });

    expect(result.current.isLoading).toBe(false);
    expect(result.current.data).toBeUndefined();
    expect(result.current.isFetched).toBe(false);
    expect(modelAvailableCall).not.toHaveBeenCalled();
  });

  it("should not execute query when accessToken is missing", () => {
    mockUseAuthorized.mockReturnValue({
      accessToken: null,
      userId: "test-user-id",
      userRole: "Admin",
      token: null,
      userEmail: "test@example.com",
      premiumUser: false,
      disabledPersonalKeyCreation: null,
      showSSOBanner: false,
    });

    const { result } = renderHook(() => useSelectedTeamModels("team-1"), { wrapper });

    expect(result.current.isLoading).toBe(false);
    expect(result.current.data).toBeUndefined();
    expect(result.current.isFetched).toBe(false);
    expect(modelAvailableCall).not.toHaveBeenCalled();
  });

  it("should not execute query when userId is missing", () => {
    mockUseAuthorized.mockReturnValue({
      accessToken: "test-access-token",
      userId: null,
      userRole: "Admin",
      token: "test-token",
      userEmail: "test@example.com",
      premiumUser: false,
      disabledPersonalKeyCreation: null,
      showSSOBanner: false,
    });

    const { result } = renderHook(() => useSelectedTeamModels("team-1"), { wrapper });

    expect(result.current.isLoading).toBe(false);
    expect(result.current.data).toBeUndefined();
    expect(result.current.isFetched).toBe(false);
    expect(modelAvailableCall).not.toHaveBeenCalled();
  });

  it("should not execute query when userRole is missing", () => {
    mockUseAuthorized.mockReturnValue({
      accessToken: "test-access-token",
      userId: "test-user-id",
      userRole: null,
      token: "test-token",
      userEmail: "test@example.com",
      premiumUser: false,
      disabledPersonalKeyCreation: null,
      showSSOBanner: false,
    });

    const { result } = renderHook(() => useSelectedTeamModels("team-1"), { wrapper });

    expect(result.current.isLoading).toBe(false);
    expect(result.current.data).toBeUndefined();
    expect(result.current.isFetched).toBe(false);
    expect(modelAvailableCall).not.toHaveBeenCalled();
  });

  it("should not execute query when teamID is missing and other auth values are present", () => {
    const { result } = renderHook(() => useSelectedTeamModels(null), { wrapper });

    expect(result.current.isLoading).toBe(false);
    expect(result.current.data).toBeUndefined();
    expect(result.current.isFetched).toBe(false);
    expect(modelAvailableCall).not.toHaveBeenCalled();
  });
});

describe("useInfiniteModelInfo", () => {
  let queryClient: QueryClient;

  const mockPageOneResponse: PaginatedModelInfoResponse = {
    data: [{ model_name: "gpt-4", model_info: { id: "model-1" } }],
    total_count: 2,
    current_page: 1,
    total_pages: 2,
    size: 50,
  };

  const mockPageTwoResponse: PaginatedModelInfoResponse = {
    data: [{ model_name: "claude-3", model_info: { id: "model-2" } }],
    total_count: 2,
    current_page: 2,
    total_pages: 2,
    size: 50,
  };

  beforeEach(() => {
    queryClient = new QueryClient({
      defaultOptions: {
        queries: {
          retry: false,
        },
      },
    });

    vi.clearAllMocks();

    mockUseAuthorized.mockReturnValue({
      accessToken: "test-access-token",
      userId: "test-user-id",
      userRole: "Admin",
      token: "test-token",
      userEmail: "test@example.com",
      premiumUser: false,
      disabledPersonalKeyCreation: null,
      showSSOBanner: false,
    });
  });

  const wrapper = ({ children }: { children: ReactNode }) =>
    React.createElement(QueryClientProvider, { client: queryClient }, children);

  it("should return defined result", () => {
    (modelInfoCall as any).mockResolvedValue(mockPageOneResponse);

    const { result } = renderHook(() => useInfiniteModelInfo(), { wrapper });

    expect(result.current).toBeDefined();
    expect(result.current).toHaveProperty("data");
    expect(result.current).toHaveProperty("fetchNextPage");
    expect(result.current).toHaveProperty("hasNextPage");
    expect(result.current).toHaveProperty("isFetchingNextPage");
    expect(result.current).toHaveProperty("isLoading");
  });

  it("should return paginated data and call modelInfoCall with page 1 initially", async () => {
    (modelInfoCall as any).mockResolvedValue(mockPageOneResponse);

    const { result } = renderHook(() => useInfiniteModelInfo(), { wrapper });

    expect(result.current.isLoading).toBe(true);

    await waitFor(() => {
      expect(result.current.isLoading).toBe(false);
      expect(result.current.isSuccess).toBe(true);
    });

    expect(result.current.data?.pages).toHaveLength(1);
    expect(result.current.data?.pages[0]).toEqual(mockPageOneResponse);
    expect(result.current.hasNextPage).toBe(true);
    expect(modelInfoCall).toHaveBeenCalledWith("test-access-token", "test-user-id", "Admin", 1, 50, undefined);
    expect(modelInfoCall).toHaveBeenCalledTimes(1);
  });

  it("should use custom size parameter", async () => {
    (modelInfoCall as any).mockResolvedValue(mockPageOneResponse);

    const { result } = renderHook(() => useInfiniteModelInfo(25), { wrapper });

    await waitFor(() => {
      expect(result.current.isLoading).toBe(false);
    });

    expect(modelInfoCall).toHaveBeenCalledWith("test-access-token", "test-user-id", "Admin", 1, 25, undefined);
  });

  it("should pass search parameter to modelInfoCall", async () => {
    (modelInfoCall as any).mockResolvedValue(mockPageOneResponse);

    const { result } = renderHook(() => useInfiniteModelInfo(50, "gpt"), { wrapper });

    await waitFor(() => {
      expect(result.current.isLoading).toBe(false);
    });

    expect(modelInfoCall).toHaveBeenCalledWith("test-access-token", "test-user-id", "Admin", 1, 50, "gpt");
  });

  it("should fetch next page when fetchNextPage is called", async () => {
    (modelInfoCall as any).mockResolvedValueOnce(mockPageOneResponse).mockResolvedValueOnce(mockPageTwoResponse);

    const { result } = renderHook(() => useInfiniteModelInfo(), { wrapper });

    await waitFor(() => {
      expect(result.current.isSuccess).toBe(true);
      expect(result.current.hasNextPage).toBe(true);
    });

    await result.current.fetchNextPage();

    await waitFor(() => {
      expect(result.current.data?.pages).toHaveLength(2);
      expect(result.current.data?.pages[1]).toEqual(mockPageTwoResponse);
      expect(result.current.hasNextPage).toBe(false);
    });

    expect(modelInfoCall).toHaveBeenNthCalledWith(2, "test-access-token", "test-user-id", "Admin", 2, 50, undefined);
  });

  it("should return undefined for hasNextPage when on last page", async () => {
    const lastPageResponse: PaginatedModelInfoResponse = {
      ...mockPageOneResponse,
      current_page: 1,
      total_pages: 1,
    };
    (modelInfoCall as any).mockResolvedValue(lastPageResponse);

    const { result } = renderHook(() => useInfiniteModelInfo(), { wrapper });

    await waitFor(() => {
      expect(result.current.isSuccess).toBe(true);
    });

    expect(result.current.hasNextPage).toBe(false);
  });

  it("should handle error when modelInfoCall fails", async () => {
    const errorMessage = "Failed to fetch models";
    const testError = new Error(errorMessage);
    (modelInfoCall as any).mockRejectedValue(testError);

    const { result } = renderHook(() => useInfiniteModelInfo(), { wrapper });

    expect(result.current.isLoading).toBe(true);

    await waitFor(() => {
      expect(result.current.isLoading).toBe(false);
      expect(result.current.isError).toBe(true);
    });

    expect(result.current.error).toEqual(testError);
    expect(result.current.data).toBeUndefined();
    expect(modelInfoCall).toHaveBeenCalledTimes(1);
  });

  it("should not execute query when accessToken is missing", () => {
    mockUseAuthorized.mockReturnValue({
      accessToken: null,
      userId: "test-user-id",
      userRole: "Admin",
      token: null,
      userEmail: "test@example.com",
      premiumUser: false,
      disabledPersonalKeyCreation: null,
      showSSOBanner: false,
    });

    const { result } = renderHook(() => useInfiniteModelInfo(), { wrapper });

    expect(result.current.isLoading).toBe(false);
    expect(result.current.data).toBeUndefined();
    expect(result.current.isFetched).toBe(false);
    expect(modelInfoCall).not.toHaveBeenCalled();
  });

  it("should not execute query when userId is missing", () => {
    mockUseAuthorized.mockReturnValue({
      accessToken: "test-access-token",
      userId: null,
      userRole: "Admin",
      token: "test-token",
      userEmail: "test@example.com",
      premiumUser: false,
      disabledPersonalKeyCreation: null,
      showSSOBanner: false,
    });

    const { result } = renderHook(() => useInfiniteModelInfo(), { wrapper });

    expect(result.current.isLoading).toBe(false);
    expect(result.current.data).toBeUndefined();
    expect(result.current.isFetched).toBe(false);
    expect(modelInfoCall).not.toHaveBeenCalled();
  });

  it("should not execute query when userRole is missing", () => {
    mockUseAuthorized.mockReturnValue({
      accessToken: "test-access-token",
      userId: "test-user-id",
      userRole: null,
      token: "test-token",
      userEmail: "test@example.com",
      premiumUser: false,
      disabledPersonalKeyCreation: null,
      showSSOBanner: false,
    });

    const { result } = renderHook(() => useInfiniteModelInfo(), { wrapper });

    expect(result.current.isLoading).toBe(false);
    expect(result.current.data).toBeUndefined();
    expect(result.current.isFetched).toBe(false);
    expect(modelInfoCall).not.toHaveBeenCalled();
  });
});

describe("isAutoRouterDeployment", () => {
  const cases: [string, string | null | undefined, boolean][] = [
    ["base semantic auto-router", "auto_router/my_router", true],
    ["complexity router", "auto_router/complexity_router", true],
    ["adaptive router", "auto_router/adaptive_router", true],
    ["quality router", "auto_router/quality_router", true],
    ["plain provider alias", "anthropic/claude-haiku-4-5", false],
    ["wildcard deployment", "openai/*", false],
    ["name merely containing the prefix", "openai/auto_router/nope", false],
    ["missing model", undefined, false],
    ["null model", null, false],
  ];

  it.each(cases)("returns %s -> %s", (_label, litellmParamsModel, expected) => {
    expect(isAutoRouterDeployment({ model_name: "some-group", litellm_params: { model: litellmParamsModel } })).toBe(
      expected,
    );
  });

  it("returns false when litellm_params is absent", () => {
    expect(isAutoRouterDeployment({ model_name: "some-group" })).toBe(false);
  });
});

describe("selectAutoRouterModelGroups", () => {
  it("keeps only the public model_name of auto-router deployments", () => {
    const deployments: AutoRouterCandidateDeployment[] = [
      { model_name: "smart-router", litellm_params: { model: "auto_router/complexity_router" } },
      { model_name: "claude-haiku", litellm_params: { model: "anthropic/claude-haiku-4-5" } },
      { model_name: "claude-sonnet", litellm_params: { model: "anthropic/claude-sonnet-4-5" } },
      { model_name: "cheap-router", litellm_params: { model: "auto_router/adaptive_router" } },
    ];

    expect(selectAutoRouterModelGroups(deployments)).toEqual(new Set(["smart-router", "cheap-router"]));
  });

  it("drops auto-router deployments that have no public model_name", () => {
    expect(
      selectAutoRouterModelGroups([{ model_name: "", litellm_params: { model: "auto_router/complexity_router" } }]),
    ).toEqual(new Set());
  });

  it("returns an empty set for an empty model list", () => {
    expect(selectAutoRouterModelGroups([])).toEqual(new Set());
  });
});

describe("selectPlainChatModelGroups", () => {
  it("keeps chat-capable groups when mode metadata is absent or any sibling is compatible", () => {
    const deployments: AutoRouterDeployment[] = [
      { model_name: "no-info" },
      { model_name: "null-info", model_info: null },
      { model_name: "empty-info", model_info: {} },
      { model_name: "missing-mode", model_info: { db_model: false } },
      { model_name: "null-mode", model_info: { mode: null } },
      { model_name: "empty-mode", model_info: { mode: "" } },
      { model_name: "chat", model_info: { mode: "chat", db_model: true } },
      { model_name: "completion", model_info: { mode: "completion" } },
      { model_name: "chat-and-missing", model_info: { mode: "chat" } },
      { model_name: "chat-and-missing" },
      { model_name: "chat-then-embedding", model_info: { mode: "chat" } },
      { model_name: "chat-then-embedding", model_info: { mode: "embedding" } },
      { model_name: "embedding-then-chat", model_info: { mode: "embedding" } },
      { model_name: "embedding-then-chat", model_info: { mode: "chat" } },
      { model_name: "embedding-only", model_info: { mode: "embedding" } },
      { model_name: "speech-only", model_info: { mode: "speech" } },
      { model_name: "shared-router", litellm_params: { model: "openai/gpt-4o" } },
      { model_name: "shared-router", litellm_params: { model: "auto_router/complexity_router" } },
      { model_name: "", model_info: { mode: "chat" } },
    ];

    expect(selectPlainChatModelGroups(deployments)).toEqual(
      new Set([
        "no-info",
        "null-info",
        "empty-info",
        "missing-mode",
        "null-mode",
        "empty-mode",
        "chat",
        "completion",
        "chat-and-missing",
        "chat-then-embedding",
        "embedding-then-chat",
      ]),
    );
  });
});

describe("useAutoRouterModelGroups", () => {
  let queryClient: QueryClient;

  beforeEach(() => {
    queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    vi.clearAllMocks();
    mockUseAuthorized.mockReturnValue({
      accessToken: "test-access-token",
      userId: "test-user-id",
      userRole: "Admin",
      token: "test-token",
      userEmail: "test@example.com",
      premiumUser: false,
      disabledPersonalKeyCreation: null,
      showSSOBanner: false,
    });
  });

  const wrapper = ({ children }: { children: ReactNode }) =>
    React.createElement(QueryClientProvider, { client: queryClient }, children);

  it("resolves the set of auto-router model groups from the deployment list", async () => {
    (modelInfoCall as any).mockResolvedValue({
      data: [
        { model_name: "smart-router", litellm_params: { model: "auto_router/complexity_router" } },
        { model_name: "claude-haiku", litellm_params: { model: "anthropic/claude-haiku-4-5" } },
      ],
      total_count: 2,
      current_page: 1,
      total_pages: 1,
      size: 1000,
    });

    const { result } = renderHook(() => useAutoRouterModelGroups(), { wrapper });

    await waitFor(() => expect(result.current.size).toBe(1));
    expect(result.current.has("smart-router")).toBe(true);
    expect(result.current.has("claude-haiku")).toBe(false);
  });

  it("asks the proxy for auto-router deployments only, in a single large page when there is one page", async () => {
    (modelInfoCall as any).mockResolvedValue({
      data: [],
      total_count: 0,
      current_page: 1,
      total_pages: 1,
      size: 1000,
    });

    renderHook(() => useAutoRouterModelGroups(), { wrapper });

    await waitFor(() => expect(modelInfoCall).toHaveBeenCalled());
    expect(modelInfoCall).toHaveBeenCalledWith(
      "test-access-token",
      "test-user-id",
      "Admin",
      1,
      1000,
      ...Array.from({ length: 10 }, () => undefined),
      { autoRoutersOnly: true },
    );
    expect(modelInfoCall).toHaveBeenCalledTimes(1);
  });

  it("follows total_pages so an auto-router past the first page is still found", async () => {
    (modelInfoCall as any).mockImplementation((_t: string, _u: string, _r: string, page: number) => {
      if (page === 1) {
        return Promise.resolve({
          data: [{ model_name: "claude-haiku", litellm_params: { model: "anthropic/claude-haiku-4-5" } }],
          total_count: 3,
          current_page: 1,
          total_pages: 3,
          size: 1000,
        });
      }
      if (page === 2) {
        return Promise.resolve({
          data: [{ model_name: "claude-sonnet", litellm_params: { model: "anthropic/claude-sonnet-4-5" } }],
          total_count: 3,
          current_page: 2,
          total_pages: 3,
          size: 1000,
        });
      }
      return Promise.resolve({
        data: [{ model_name: "late-router", litellm_params: { model: "auto_router/complexity_router" } }],
        total_count: 3,
        current_page: 3,
        total_pages: 3,
        size: 1000,
      });
    });

    const { result } = renderHook(() => useAutoRouterModelGroups(), { wrapper });

    await waitFor(() => expect(result.current.size).toBe(1));
    expect(result.current.has("late-router")).toBe(true);
    expect(modelInfoCall).toHaveBeenCalledTimes(3);
    expect(modelInfoCall).toHaveBeenCalledWith(
      "test-access-token",
      "test-user-id",
      "Admin",
      3,
      1000,
      ...Array.from({ length: 10 }, () => undefined),
      { autoRoutersOnly: true },
    );
  });

  it("uses every page for configured chat groups and keeps custom deployments without mode metadata", async () => {
    (modelInfoCall as any).mockImplementation((_t: string, _u: string, _r: string, page: number) =>
      Promise.resolve(
        page === 1
          ? {
              data: [
                { model_name: "configured-chat", model_info: { mode: "chat" } },
                { model_name: "embedding-only", model_info: { mode: "embedding" } },
              ],
              total_pages: 2,
            }
          : {
              data: [
                { model_name: "custom-no-mode", model_info: { db_model: true } },
                { model_name: "speech-only", model_info: { mode: "speech" } },
              ],
              total_pages: 2,
            },
      ),
    );

    const { result } = renderHook(() => usePlainChatModelGroups(), { wrapper });

    await waitFor(() => expect(result.current.size).toBe(2));
    expect(result.current).toEqual(new Set(["configured-chat", "custom-no-mode"]));
    expect(modelInfoCall).toHaveBeenCalledTimes(2);
  });

  it("returns an empty chat group set while loading and after failure", async () => {
    (modelInfoCall as any).mockReturnValueOnce(new Promise(() => {}));
    const loading = renderHook(() => usePlainChatModelGroups(), { wrapper });
    expect(loading.result.current).toEqual(new Set());
    loading.unmount();

    queryClient.clear();
    (modelInfoCall as any).mockRejectedValueOnce(new Error("boom"));
    const failed = renderHook(() => usePlainChatModelGroups(), { wrapper });
    await waitFor(() => expect(modelInfoCall).toHaveBeenCalledTimes(2));
    expect(failed.result.current).toEqual(new Set());
  });

  it("returns an empty set before the model list resolves", () => {
    (modelInfoCall as any).mockReturnValue(new Promise(() => {}));

    const { result } = renderHook(() => useAutoRouterModelGroups(), { wrapper });

    expect(result.current.size).toBe(0);
  });

  it("returns an empty set when the model list request fails", async () => {
    (modelInfoCall as any).mockRejectedValue(new Error("boom"));

    const { result } = renderHook(() => useAutoRouterModelGroups(), { wrapper });

    await waitFor(() => expect(modelInfoCall).toHaveBeenCalled());
    expect(result.current.size).toBe(0);
  });

  it("refetches the whole auto-router list after a create when the list never loaded", async () => {
    const existing: AutoRouterDeployment = {
      model_name: "existing-router",
      litellm_params: { model: "auto_router/complexity_router" },
      model_info: { id: "existing-1", db_model: true },
    };
    const created: AutoRouterDeployment = {
      model_name: "created-router",
      litellm_params: { model: "auto_router/complexity_router" },
      model_info: { id: "created-1", db_model: true },
    };
    vi.mocked(modelInfoCall).mockRejectedValueOnce(new Error("list unavailable"));
    const { result } = renderHook(() => ({ list: useAutoRouters(), showCreated: useShowCreatedAutoRouter() }), {
      wrapper,
    });
    await waitFor(() => expect(result.current.list.isError).toBe(true));

    vi.mocked(modelInfoCall).mockResolvedValueOnce({
      data: [existing, created],
      total_count: 2,
      current_page: 1,
      total_pages: 1,
      size: 1000,
    });
    await act(() => result.current.showCreated(created));

    await waitFor(() => expect(result.current.list.data).toEqual([existing, created]));
    expect(modelInfoCall).toHaveBeenCalledTimes(2);
  });

  it("serves a remount from the cached auto-router list until it is a minute old", async () => {
    vi.mocked(modelInfoCall).mockResolvedValue(mockPaginatedModelInfoResponse);
    const loadedAt = Date.parse("2026-08-02T00:00:00Z");
    const now = vi.spyOn(Date, "now").mockReturnValue(loadedAt);
    onTestFinished(() => now.mockRestore());
    const first = renderHook(() => useAutoRouters(), { wrapper });
    await waitFor(() => expect(first.result.current.isSuccess).toBe(true));
    first.unmount();

    now.mockReturnValue(loadedAt + AUTO_ROUTER_LIST_STALE_MS - 1);
    renderHook(() => useAutoRouters(), { wrapper }).unmount();
    expect(modelInfoCall).toHaveBeenCalledTimes(1);

    now.mockReturnValue(loadedAt + AUTO_ROUTER_LIST_STALE_MS + 1);
    renderHook(() => useAutoRouters(), { wrapper });
    await waitFor(() => expect(modelInfoCall).toHaveBeenCalledTimes(2));
  });

  // The Auto-Routers tab and the models table read the same /v2/model/info data. Six call
  // sites across the app invalidate ["models","list"] after a write; if the auto-router query
  // sits in its own namespace, an edit through ModelInfoView leaves the tab stale until a full
  // reload, and every future writer has to remember a second key.
  describe("auto-router cache namespace", () => {
    it("keys the auto-router list under models/list so existing invalidations reach it", async () => {
      (modelInfoCall as any).mockResolvedValue(mockPaginatedModelInfoResponse);
      const { result } = renderHook(() => useAutoRouters(), { wrapper });

      await waitFor(() => expect(result.current.isSuccess).toBe(true));

      const keys = queryClient
        .getQueryCache()
        .findAll({ queryKey: ["models", "list"] })
        .map((query) => query.queryKey);

      expect(keys.some((key) => JSON.stringify(key).includes("autoRouters"))).toBe(true);
    });
  });

  describe("selectModelAccessGroupMembers and useModelAccessGroupMembers", () => {
    it("maps each access group to its unique member model names", () => {
      const deployments: AutoRouterDeployment[] = [
        { model_name: "model-A", model_info: { access_groups: ["group-X", "group-shared"] } },
        { model_name: "model-B", model_info: { access_groups: ["group-X"] } },
        { model_name: "model-A", model_info: { access_groups: ["group-X"] } },
        { model_name: "model-outside", model_info: { access_groups: null } },
      ];

      const result = selectModelAccessGroupMembers(deployments);

      expect(result.membersByGroup.get("group-X")).toEqual(new Set(["model-A", "model-B"]));
      expect(result.membersByGroup.get("group-shared")).toEqual(new Set(["model-A"]));
      expect(result.membersByGroup.has("model-outside")).toBe(false);
      expect(result.deployedModelNames).toEqual(new Set(["model-A", "model-B", "model-outside"]));
    });

    it("fetches deployments with includeTeamModels disabled and suppresses error toasts", async () => {
      const deploymentsResponse: PaginatedModelInfoResponse = {
        data: [
          { model_name: "model-A", model_info: { access_groups: ["group-X"] } },
          { model_name: "model-B", model_info: { access_groups: ["group-X"] } },
        ],
        total_count: 2,
        current_page: 1,
        total_pages: 1,
        size: 1000,
      };
      (modelInfoCall as any).mockResolvedValue(deploymentsResponse);

      const { result } = renderHook(() => useModelAccessGroupMembers({ enabled: true }), { wrapper });

      await waitFor(() => expect(result.current.isSuccess).toBe(true));

      expect(result.current.data?.membersByGroup.get("group-X")).toEqual(new Set(["model-A", "model-B"]));
      expect(result.current.data?.deployedModelNames).toEqual(new Set(["model-A", "model-B"]));
      expect(modelInfoCall).toHaveBeenCalledWith(
        "test-access-token",
        "test-user-id",
        "Admin",
        1,
        1000,
        undefined,
        undefined,
        undefined,
        undefined,
        undefined,
        undefined,
        undefined,
        undefined,
        undefined,
        undefined,
        { includeTeamModels: false, suppressToast: true },
      );
    });

    it("does not fetch when enabled is false", () => {
      renderHook(() => useModelAccessGroupMembers({ enabled: false }), { wrapper });
      expect(modelInfoCall).not.toHaveBeenCalled();
    });
  });
});
