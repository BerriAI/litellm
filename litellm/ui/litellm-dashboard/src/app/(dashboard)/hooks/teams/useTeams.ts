import {
  keepPreviousData,
  QueryClient,
  useInfiniteQuery,
  useQuery,
  useQueryClient,
  UseQueryResult,
} from "@tanstack/react-query";
import { Team } from "@/components/key_team_helpers/key_list";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { fetchTeams } from "@/app/(dashboard)/networking";
import { createQueryKeys } from "@/app/(dashboard)/hooks/common/queryKeysFactory";
import { apiClient, teamInfoCall, teamListCall as legacyTeamListCall } from "@/components/networking";
import type { components } from "@/lib/http/schema";
import { getProxyBaseUrl, getGlobalLitellmHeaderName, deriveErrorMessage, handleError } from "@/components/networking";
import { teamListScopeUserId } from "@/utils/roles";
import { proxyFetch as fetch } from "@/lib/http/controlPlaneProxy";

export interface TeamsResponse {
  teams: Team[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
}

export interface DeletedTeam extends Team {
  deleted_at: string;
  deleted_by: string;
}

export interface DeletedTeamsResponse {
  teams: DeletedTeam[];
  total: number;
}

export interface TeamListCallOptions {
  organizationID?: string | null;
  teamID?: string | null;
  team_alias?: string | null;
  search?: string | null;
  searchTeamIdMatch?: "exact" | "prefix" | null;
  userID?: string | null;
  sortBy?: string | null;
  sortOrder?: string | null;
  status?: string | null;
}

export const teamListCall = async (
  accessToken: string,
  page: number,
  pageSize: number,
  options: TeamListCallOptions = {},
) => {
  /**
   * Get all available teams on proxy
   */
  try {
    const baseUrl = getProxyBaseUrl();

    const params = new URLSearchParams(
      Object.entries({
        team_id: options.teamID,
        organization_id: options.organizationID,
        team_alias: options.team_alias,
        search: options.search,
        search_team_id_match: options.searchTeamIdMatch,
        user_id: options.userID,
        page,
        page_size: pageSize,
        sort_by: options.sortBy,
        sort_order: options.sortOrder,
        status: options.status,
      })
        .filter(([, value]) => value !== undefined && value !== null)
        .map(([key, value]) => [key, String(value)]),
    );

    const url = `${baseUrl ? `${baseUrl}/v2/team/list` : "/v2/team/list"}?${params}`;

    const response = await fetch(url, {
      method: "GET",
      headers: {
        [getGlobalLitellmHeaderName()]: `Bearer ${accessToken}`,
        "Content-Type": "application/json",
      },
    });

    if (!response.ok) {
      const errorData = await response.json();
      const errorMessage = deriveErrorMessage(errorData);
      handleError(errorMessage);
      throw new Error(errorMessage);
    }

    const data = await response.json();
    return data;
  } catch (error) {
    console.error("Failed to list teams:", error);
    throw error;
  }
};

export const teamsTableKeys = createQueryKeys("teamsTable");

export const useTeamsTable = (
  page: number,
  pageSize: number,
  options: TeamListCallOptions = {},
): UseQueryResult<TeamsResponse> => {
  const { accessToken } = useAuthorized();

  return useQuery<TeamsResponse>({
    queryKey: teamsTableKeys.list({ page, limit: pageSize, ...options }),
    queryFn: async () => await teamListCall(accessToken!, page, pageSize, options),
    enabled: Boolean(accessToken),
    staleTime: 30000,
    placeholderData: keepPreviousData,
  });
};

export const teamKeys = createQueryKeys("teams");
export const useTeams = (queryOptions: { enabled?: boolean } = {}): UseQueryResult<Team[]> => {
  const { accessToken, userId, userRole } = useAuthorized();
  const teamsQueryOptions = {
    queryKey: teamKeys.list({}),
    queryFn: async () => await fetchTeams(accessToken!, userId, userRole, null),
    enabled: Boolean(accessToken) && queryOptions.enabled !== false,
  };
  return useQuery<Team[]>(teamsQueryOptions);
};

export const useMyTeams = (queryOptions: { enabled?: boolean } = {}): UseQueryResult<Team[]> => {
  const { accessToken, userId } = useAuthorized();
  return useQuery<Team[]>({
    queryKey: teamKeys.list({ filters: { scope: "mine", userID: userId ?? "" } }),
    queryFn: async () => await legacyTeamListCall(accessToken!, null, userId),
    enabled: Boolean(accessToken && userId) && queryOptions.enabled !== false,
  });
};

const ALL_TEAMS_PAGE_SIZE = 100;

const fetchAllTeamsPaged = async (accessToken: string, userID: string | null): Promise<Team[]> => {
  const firstPage: TeamsResponse = await teamListCall(accessToken, 1, ALL_TEAMS_PAGE_SIZE, { userID });
  const totalPages = firstPage.total_pages ?? 1;
  if (totalPages <= 1) return firstPage.teams;

  const remainingPages: TeamsResponse[] = await Promise.all(
    Array.from({ length: totalPages - 1 }, (_, i) => teamListCall(accessToken, i + 2, ALL_TEAMS_PAGE_SIZE, { userID })),
  );
  return [firstPage, ...remainingPages].flatMap((page) => page.teams);
};

export const useAllTeams = (): UseQueryResult<Team[]> => {
  const { accessToken, userId, userRole } = useAuthorized();
  const scopedUserID = teamListScopeUserId(userRole, userId);
  return useQuery<Team[]>({
    queryKey: teamKeys.list({
      filters: {
        scope: "all",
        pageSize: ALL_TEAMS_PAGE_SIZE,
        accessToken: accessToken ?? "",
        userID: scopedUserID ?? "",
      },
    }),
    queryFn: async () => await fetchAllTeamsPaged(accessToken!, scopedUserID),
    enabled: Boolean(accessToken),
    staleTime: 30000,
  });
};

export const useTeam = (teamId?: string) => {
  const { accessToken } = useAuthorized();
  const queryClient = useQueryClient();
  return useQuery<Team>({
    queryKey: teamKeys.detail(teamId!),
    enabled: Boolean(accessToken && teamId),

    queryFn: async () => {
      if (!accessToken || !teamId) {
        throw new Error("Missing auth or teamId");
      }

      const { team_info } = (await teamInfoCall(accessToken, teamId, { includeMembers: false, keyLimit: 1 })) as {
        team_info: Team;
      };
      return team_info;
    },

    initialData: () => {
      if (!teamId) return undefined;

      const teams = queryClient.getQueryData<Team[]>(teamKeys.list({}));

      return teams?.find((team) => team.team_id === teamId);
    },
  });
};

export type TeamMemberListItem = components["schemas"]["TeamMemberListItem"];
type TeamMemberListResponse = components["schemas"]["ListResponse_TeamMemberListItem_"];

const TEAM_MEMBER_FILTER_BATCH = 100;

const fetchTeamMemberPage = (accessToken: string, teamId: string, query: Record<string, string | number>) =>
  apiClient.get<TeamMemberListResponse>(`/management/v1/teams/${encodeURIComponent(teamId)}/members`, {
    accessToken,
    query,
  });

export const fetchTeamMembersByUserId = async (
  accessToken: string,
  teamId: string,
  userIds: readonly string[],
): Promise<TeamMemberListItem[]> => {
  const batchable = userIds.filter((userId) => !userId.includes(","));
  const batches = Array.from({ length: Math.ceil(batchable.length / TEAM_MEMBER_FILTER_BATCH) }, (_, index) =>
    batchable.slice(index * TEAM_MEMBER_FILTER_BATCH, (index + 1) * TEAM_MEMBER_FILTER_BATCH),
  );
  const pages = await Promise.all([
    ...batches.map((batch) =>
      fetchTeamMemberPage(accessToken, teamId, {
        "filter[user_id][in]": batch.join(","),
        page_size: TEAM_MEMBER_FILTER_BATCH,
      }),
    ),
    ...userIds
      .filter((userId) => userId.includes(","))
      .map((userId) => fetchTeamMemberPage(accessToken, teamId, { "filter[user_id][eq]": userId, page_size: 1 })),
  ]);
  return pages.flatMap((page) => page.data);
};

export const useTeamMemberCount = (teamId?: string): UseQueryResult<number> => {
  const { accessToken } = useAuthorized();
  return useQuery<number>({
    queryKey: [...teamKeys.detail(teamId!), "memberCount"],
    enabled: Boolean(accessToken && teamId),
    queryFn: async () => (await fetchTeamMemberPage(accessToken!, teamId!, { page_size: 1 })).meta.total_count,
  });
};

export const useTeamMembersByUserId = (
  teamId: string | undefined,
  userIds: readonly string[],
): UseQueryResult<TeamMemberListItem[]> => {
  const { accessToken } = useAuthorized();
  return useQuery<TeamMemberListItem[]>({
    queryKey: [...teamKeys.detail(teamId!), "members", userIds],
    enabled: Boolean(accessToken && teamId && userIds.length > 0),
    queryFn: () => fetchTeamMembersByUserId(accessToken!, teamId!, userIds),
  });
};

const infiniteTeamKeys = createQueryKeys("infiniteTeams");

export const invalidateTeamQueries = (queryClient: QueryClient) =>
  Promise.all(
    [teamsTableKeys, teamKeys, infiniteTeamKeys].map((keys) => queryClient.invalidateQueries({ queryKey: keys.all })),
  );

export const useInfiniteTeams = (pageSize: number = 50, search?: string, organizationId?: string | null) => {
  const { accessToken, userId, userRole } = useAuthorized();
  const isAdmin = userRole === "Admin" || userRole === "Admin Viewer";

  return useInfiniteQuery<TeamsResponse>({
    queryKey: infiniteTeamKeys.list({
      filters: {
        pageSize,
        ...(search && { search }),
        ...(organizationId && { organizationId }),
        ...(userId && { userId }),
      },
    }),
    queryFn: async ({ pageParam }) => {
      return await teamListCall(accessToken!, pageParam as number, pageSize, {
        team_alias: search || undefined,
        organizationID: organizationId,
        userID: !isAdmin ? userId : undefined,
      });
    },
    initialPageParam: 1,
    getNextPageParam: (lastPage) => {
      if (lastPage.page < lastPage.total_pages) {
        return lastPage.page + 1;
      }
      return undefined;
    },
    enabled: Boolean(accessToken),
  });
};

const deletedTeamListCall = async (
  accessToken: string,
  page: number,
  pageSize: number,
  options: TeamListCallOptions = {},
): Promise<DeletedTeamsResponse> => {
  /**
   * Get deleted teams from proxy
   */
  try {
    const baseUrl = getProxyBaseUrl();

    const params = new URLSearchParams(
      Object.entries({
        team_id: options.teamID,
        organization_id: options.organizationID,
        team_alias: options.team_alias,
        search: options.search,
        search_team_id_match: options.searchTeamIdMatch,
        user_id: options.userID,
        page,
        page_size: pageSize,
        sort_by: options.sortBy,
        sort_order: options.sortOrder,
        status: "deleted",
      })
        .filter(([, value]) => value !== undefined && value !== null)
        .map(([key, value]) => [key, String(value)]),
    );

    const url = `${baseUrl ? `${baseUrl}/v2/team/list` : "/v2/team/list"}?${params}`;

    const response = await fetch(url, {
      method: "GET",
      headers: {
        [getGlobalLitellmHeaderName()]: `Bearer ${accessToken}`,
        "Content-Type": "application/json",
      },
    });

    if (!response.ok) {
      const errorData = await response.json();
      const errorMessage = deriveErrorMessage(errorData);
      handleError(errorMessage);
      throw new Error(errorMessage);
    }

    const data: DeletedTeam[] | (Partial<DeletedTeamsResponse> & { teams: DeletedTeam[] }) = await response.json();

    if (Array.isArray(data)) {
      return { teams: data, total: data.length };
    }
    return { teams: data.teams, total: data.total ?? data.teams.length };
  } catch (error) {
    console.error("Failed to list deleted teams:", error);
    throw error;
  }
};

export const deletedTeamKeys = createQueryKeys("deletedTeams");
export const useDeletedTeams = (
  page: number,
  pageSize: number,
  options: TeamListCallOptions = {},
): UseQueryResult<DeletedTeamsResponse> => {
  const { accessToken } = useAuthorized();

  return useQuery<DeletedTeamsResponse>({
    queryKey: deletedTeamKeys.list({ page, limit: pageSize, ...options }),
    queryFn: async () => await deletedTeamListCall(accessToken!, page, pageSize, options),
    enabled: Boolean(accessToken),
    staleTime: 30000, // 30 seconds
    placeholderData: keepPreviousData,
  });
};
