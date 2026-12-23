import {
  hashKey,
  useQuery,
  useInfiniteQuery,
  useQueryClient,
  type UseQueryOptions,
  UseQueryResult,
} from "@tanstack/react-query";
import { useMemo } from "react";
import { createQueryKeys } from "../common/queryKeysFactory";
import { modelInfoCall, modelHubCall, modelAvailableCall } from "@/components/networking";
import useAuthorized from "../useAuthorized";
import { EndpointType, isModeCompatibleWithEndpoint } from "@/components/chat_ui/mode_endpoint_mapping";

export interface ProxyModel {
  id: string;
  object: string;
  created: number;
  owned_by: string;
}

export interface AllProxyModelsResponse {
  data: ProxyModel[];
}

export interface PaginatedModelInfoResponse {
  data: any[];
  total_count: number;
  current_page: number;
  total_pages: number;
  size: number;
}

export const modelKeys = createQueryKeys("models");
const modelHubKeys = createQueryKeys("modelHub");
const allProxyModelsKeys = createQueryKeys("allProxyModels");
const selectedTeamModelsKeys = createQueryKeys("selectedTeamModels");
const infiniteModelKeys = createQueryKeys("infiniteModels");
const userModelsKeys = createQueryKeys("userModels");
const modelAccessGroupNameKeys = createQueryKeys("modelAccessGroupNames");

export const useModelsInfo = (
  page: number = 1,
  size: number = 50,
  search?: string,
  modelId?: string,
  teamId?: string,
  sortBy?: string,
  sortOrder?: string,
  excludeAutoRouters: boolean = false,
  modelName?: string,
  accessGroup?: string,
  wildcardOnly: boolean = false,
  blocked?: boolean,
  options: { useStoredParams?: boolean } = {},
) => {
  const { accessToken, userId, userRole } = useAuthorized();
  return useQuery<PaginatedModelInfoResponse>({
    queryKey: modelKeys.list({
      filters: {
        ...(userId && { userId }),
        ...(userRole && { userRole }),
        page,
        size,
        ...(search && { search }),
        ...(modelName && { modelName }),
        ...(modelId && { modelId }),
        useStoredParams: Boolean(options.useStoredParams),
        ...(teamId && { teamId }),
        ...(sortBy && { sortBy }),
        ...(sortOrder && { sortOrder }),
        // Part of the key: callers that exclude auto-routers must not share a cache entry
        // with callers that keep them.
        ...(excludeAutoRouters && { excludeAutoRouters: "true" }),
        ...(accessGroup && { accessGroup }),
        ...(wildcardOnly && { wildcardOnly: "true" }),
        // `blocked !== undefined` (not truthiness): false is a meaningful filter value.
        ...(blocked !== undefined && { blocked }),
      },
    }),
    queryFn: async () =>
      await modelInfoCall(
        accessToken!,
        userId!,
        userRole!,
        page,
        size,
        search,
        modelId,
        teamId,
        sortBy,
        sortOrder,
        excludeAutoRouters,
        modelName,
        accessGroup,
        wildcardOnly,
        blocked,
        options,
      ),
    enabled: Boolean(accessToken && userId && userRole),
  });
};

const AUTO_ROUTER_MODEL_PREFIX = "auto_router/";
const AUTO_ROUTER_LOOKUP_PAGE_SIZE = 1000;
const NO_AUTO_ROUTERS: ReadonlySet<string> = new Set<string>();
const NO_DEPLOYMENTS: AutoRouterDeployment[] = [];

export interface AutoRouterCandidateDeployment {
  model_name?: string | null;
  litellm_params?: { model?: string | null } | null;
}

export interface AutoRouterDeployment extends AutoRouterCandidateDeployment {
  litellm_params?: {
    model?: string | null;
    base_model?: string | null;
    custom_llm_provider?: string | null;
    switchyard_router_config?: unknown;
    complexity_router_config?: unknown;
    complexity_router_default_model?: string | null;
    auto_router_config?: unknown;
    auto_router_default_model?: string | null;
    auto_router_embedding_model?: string | null;
    adaptive_router_config?: unknown;
    adaptive_router_default_model?: string | null;
    quality_router_config?: unknown;
    quality_router_default_model?: string | null;
  } | null;
  model_info?: {
    id?: string | null;
    /** False for config.yaml-defined deployments, which the update and delete routes refuse. */
    db_model?: boolean | null;
    base_model?: string | null;
    blocked?: boolean | null;
    mode?: string | null;
    created_at?: string | null;
    updated_at?: string | null;
    team_id?: string | null;
    created_by?: string | null;
    access_groups?: string[] | null;
  } | null;
}

export const isAutoRouterDeployment = (deployment: AutoRouterCandidateDeployment): boolean =>
  Boolean(deployment?.litellm_params?.model?.startsWith(AUTO_ROUTER_MODEL_PREFIX));

export const selectAutoRouterModelGroups = (deployments: AutoRouterCandidateDeployment[]): ReadonlySet<string> =>
  new Set(
    deployments
      .filter(isAutoRouterDeployment)
      .map((deployment) => deployment.model_name)
      .filter((modelName): modelName is string => Boolean(modelName)),
  );

export const selectAutoRouterDeployments = (deployments: AutoRouterDeployment[]): AutoRouterDeployment[] =>
  deployments.filter(isAutoRouterDeployment);

export const selectPlainModelGroups = (deployments: AutoRouterCandidateDeployment[]): ReadonlySet<string> => {
  const autoRouterGroups = selectAutoRouterModelGroups(deployments);
  return new Set(
    deployments
      .map((deployment) => deployment.model_name)
      .filter((modelName): modelName is string => Boolean(modelName))
      .filter((modelName) => !autoRouterGroups.has(modelName)),
  );
};

export const selectPlainChatModelDeployments = (deployments: AutoRouterDeployment[]): AutoRouterDeployment[] => {
  const plainGroups = selectPlainModelGroups(deployments);
  return deployments.filter(
    (deployment) =>
      plainGroups.has(deployment.model_name ?? "") &&
      isModeCompatibleWithEndpoint(deployment.model_info?.mode, EndpointType.CHAT),
  );
};

export const selectPlainChatModelGroups = (deployments: AutoRouterDeployment[]): ReadonlySet<string> =>
  new Set(
    selectPlainChatModelDeployments(deployments)
      .map((deployment) => deployment.model_name)
      .filter((name): name is string => Boolean(name)),
  );

export interface ModelAccessGroupMembers {
  membersByGroup: ReadonlyMap<string, ReadonlySet<string>>;
  deployedModelNames: ReadonlySet<string>;
}

export const selectModelAccessGroupMembers = (deployments: AutoRouterDeployment[]): ModelAccessGroupMembers => {
  const membersByGroup = new Map<string, Set<string>>();
  const deployedModelNames = new Set<string>();
  for (const deployment of deployments) {
    const modelName = deployment.model_name;
    if (!modelName) continue;
    deployedModelNames.add(modelName);
    const accessGroups = deployment.model_info?.access_groups;
    if (!accessGroups) continue;
    for (const group of accessGroups) {
      if (!group) continue;
      let members = membersByGroup.get(group);
      if (!members) {
        members = new Set<string>();
        membersByGroup.set(group, members);
      }
      members.add(modelName);
    }
  }
  return { membersByGroup, deployedModelNames };
};

export const fetchAllModelDeployments = async (
  accessToken: string,
  userId: string,
  userRole: string,
  options?: { includeTeamModels?: boolean; suppressToast?: boolean; autoRoutersOnly?: boolean },
): Promise<AutoRouterDeployment[]> => {
  const fetchPage = (page: number): Promise<PaginatedModelInfoResponse> =>
    options === undefined
      ? modelInfoCall(accessToken, userId, userRole, page, AUTO_ROUTER_LOOKUP_PAGE_SIZE)
      : modelInfoCall(
          accessToken,
          userId,
          userRole,
          page,
          AUTO_ROUTER_LOOKUP_PAGE_SIZE,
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
          options,
        );

  const firstPage = await fetchPage(1);
  const totalPages = firstPage?.total_pages ?? 1;
  const remainingPages = await Promise.all(
    Array.from({ length: Math.max(0, totalPages - 1) }, (_unused, index) => fetchPage(index + 2)),
  );
  return [firstPage, ...remainingPages].flatMap(
    (page: PaginatedModelInfoResponse) => page?.data ?? [],
  ) as AutoRouterDeployment[];
};

/**
 * Deliberately under the same `models/list` namespace as useModelsInfo: it is the same
 * /v2/model/info data, and every writer in the app already invalidates ["models","list"].
 * A private namespace meant an edit through ModelInfoView left this list stale, and every
 * future writer would have had to remember a second key.
 */
export const autoRouterListKey = (userId: string | null, userRole: string | null) =>
  modelKeys.list({
    filters: {
      scope: "autoRouters",
      ...(userId && { userId }),
      ...(userRole && { userRole }),
    },
  });

export const AUTO_ROUTER_LIST_STALE_MS = 60_000;

const useDeployments = <TSelected>(
  select: (deployments: AutoRouterDeployment[]) => TSelected,
): UseQueryResult<TSelected, Error> => {
  const { accessToken, userId, userRole } = useAuthorized();
  const options: UseQueryOptions<AutoRouterDeployment[], Error, TSelected> = {
    queryKey: autoRouterListKey(userId, userRole),
    queryFn: async () => await fetchAllModelDeployments(accessToken!, userId!, userRole!),
    enabled: Boolean(accessToken && userId && userRole),
    select,
    staleTime: AUTO_ROUTER_LIST_STALE_MS,
  };
  return useQuery(options);
};

const selectModelFilterOptions = (deployments: AutoRouterDeployment[]) => {
  const listedDeployments = deployments.filter((deployment) => !isAutoRouterDeployment(deployment));
  return {
    availableModelGroups: Array.from(
      new Set(listedDeployments.flatMap(({ model_name }) => (model_name ? [model_name] : []))),
    ).sort(),
    availableModelAccessGroups: Array.from(
      new Set(listedDeployments.flatMap(({ model_info }) => model_info?.access_groups ?? [])),
    ),
  };
};

export const useModelFilterOptions = () => {
  const query = useDeployments(selectModelFilterOptions);
  return query.isError ? undefined : query.data;
};

const useAutoRouterDeployments = <TSelected>(
  select: (deployments: AutoRouterDeployment[]) => TSelected,
): UseQueryResult<TSelected, Error> => {
  const { accessToken, userId, userRole } = useAuthorized();
  const options: UseQueryOptions<AutoRouterDeployment[], Error, TSelected> = {
    queryKey: modelKeys.list({
      filters: {
        scope: "autoRoutersOnly",
        ...(userId && { userId }),
        ...(userRole && { userRole }),
      },
    }),
    queryFn: async () => await fetchAllModelDeployments(accessToken!, userId!, userRole!, { autoRoutersOnly: true }),
    enabled: Boolean(accessToken && userId && userRole),
    select,
    staleTime: AUTO_ROUTER_LIST_STALE_MS,
  };
  return useQuery(options);
};

export const useAutoRouterModelGroups = (): ReadonlySet<string> =>
  useAutoRouterDeployments(selectAutoRouterModelGroups).data ?? NO_AUTO_ROUTERS;

export const usePlainModelGroups = (): ReadonlySet<string> =>
  useDeployments(selectPlainModelGroups).data ?? NO_AUTO_ROUTERS;

export const usePlainChatModelGroups = (): ReadonlySet<string> =>
  useDeployments(selectPlainChatModelGroups).data ?? NO_AUTO_ROUTERS;

export const usePlainChatModelDeployments = (): AutoRouterDeployment[] =>
  useDeployments(selectPlainChatModelDeployments).data ?? NO_DEPLOYMENTS;

export const useAutoRouters = (): UseQueryResult<AutoRouterDeployment[], Error> =>
  useDeployments(selectAutoRouterDeployments);

export const useModelAccessGroupMembers = ({ enabled = true }: { enabled?: boolean } = {}): UseQueryResult<
  ModelAccessGroupMembers,
  Error
> => {
  const { accessToken, userId, userRole } = useAuthorized();
  const options: UseQueryOptions<AutoRouterDeployment[], Error, ModelAccessGroupMembers> = {
    queryKey: modelKeys.list({
      filters: {
        scope: "accessGroupMembers",
        ...(userId && { userId }),
        ...(userRole && { userRole }),
      },
    }),
    queryFn: async () =>
      await fetchAllModelDeployments(accessToken!, userId!, userRole!, {
        includeTeamModels: false,
        suppressToast: true,
      }),
    enabled: enabled && Boolean(accessToken && userId && userRole),
    select: selectModelAccessGroupMembers,
    staleTime: AUTO_ROUTER_LIST_STALE_MS,
  };
  return useQuery(options);
};

export const useInvalidateAutoRouters = (): (() => Promise<void>) => {
  const queryClient = useQueryClient();
  return async () => {
    await queryClient.invalidateQueries({ queryKey: modelKeys.lists() });
  };
};

export const useShowCreatedAutoRouter = (): ((created: AutoRouterDeployment) => Promise<void>) => {
  const queryClient = useQueryClient();
  const { userId, userRole } = useAuthorized();
  return async (created) => {
    const listKey = autoRouterListKey(userId, userRole);
    if (queryClient.getQueryData(listKey) === undefined) {
      await queryClient.invalidateQueries({ queryKey: modelKeys.lists() });
      return;
    }
    await queryClient.cancelQueries({ queryKey: listKey, exact: true });
    queryClient.setQueryData<AutoRouterDeployment[]>(listKey, (previous) => [
      ...(previous ?? []).filter((row) => row.model_info?.id !== created.model_info?.id),
      created,
    ]);
    const listHash = hashKey(listKey);
    await queryClient.invalidateQueries({
      queryKey: modelKeys.lists(),
      predicate: (query) => query.queryHash !== listHash,
    });
  };
};

export const useModelHub = () => {
  const { accessToken } = useAuthorized();
  return useQuery({
    queryKey: modelHubKeys.list({}),
    queryFn: async () => await modelHubCall(accessToken!),
    enabled: Boolean(accessToken),
  });
};

export const useAllProxyModels = ({ enabled = true }: { enabled?: boolean } = {}) => {
  const { accessToken, userId, userRole } = useAuthorized();
  return useQuery<AllProxyModelsResponse>({
    queryKey: allProxyModelsKeys.list({}),
    queryFn: async () => await modelAvailableCall(accessToken!, userId!, userRole!, true, null, true, false, "expand"),
    enabled: enabled && Boolean(accessToken && userId && userRole),
  });
};

export const useUserModels = (): UseQueryResult<string[]> => {
  const { accessToken, userId, userRole } = useAuthorized();
  return useQuery<string[]>({
    queryKey: userModelsKeys.list({}),
    queryFn: async () => {
      const response = await modelAvailableCall(accessToken!, userId!, userRole!);
      return response["data"].map((model: { id: string }) => model.id);
    },
    enabled: Boolean(accessToken && userId && userRole),
  });
};

export const useModelAccessGroupNames = (): ReadonlySet<string> | undefined => {
  const { accessToken, userId, userRole } = useAuthorized();
  const { data, isError } = useQuery<string[]>({
    queryKey: modelAccessGroupNameKeys.list({}),
    queryFn: async () => {
      const response: AllProxyModelsResponse = await modelAvailableCall(
        accessToken!,
        userId!,
        userRole!,
        false,
        null,
        true,
        true,
      );
      return response.data.map((model) => model.id);
    },
    enabled: Boolean(accessToken && userId && userRole),
  });
  return useMemo(() => {
    if (data !== undefined) return new Set(data);
    if (isError) return new Set<string>();
    return undefined;
  }, [data, isError]);
};

export const useSelectedTeamModels = (teamID: string | null) => {
  const { accessToken, userId, userRole } = useAuthorized();
  return useQuery<AllProxyModelsResponse>({
    queryKey: selectedTeamModelsKeys.list({}),
    queryFn: async () => await modelAvailableCall(accessToken!, userId!, userRole!, true, teamID!),
    enabled: Boolean(accessToken && userId && userRole && teamID),
  });
};

export const useInfiniteModelInfo = (size: number = 50, search?: string) => {
  const { accessToken, userId, userRole } = useAuthorized();
  return useInfiniteQuery<PaginatedModelInfoResponse>({
    queryKey: infiniteModelKeys.list({
      filters: {
        ...(userId && { userId }),
        ...(userRole && { userRole }),
        size,
        ...(search && { search }),
      },
    }),
    queryFn: async ({ pageParam }) => {
      return await modelInfoCall(accessToken!, userId!, userRole!, pageParam as number, size, search);
    },
    initialPageParam: 1,
    getNextPageParam: (lastPage) => {
      if (lastPage.current_page < lastPage.total_pages) {
        return lastPage.current_page + 1;
      }
      return undefined;
    },
    enabled: Boolean(accessToken && userId && userRole),
  });
};
