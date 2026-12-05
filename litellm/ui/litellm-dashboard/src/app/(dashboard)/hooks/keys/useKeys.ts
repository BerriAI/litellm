import {
  keepPreviousData,
  type QueryClient,
  useInfiniteQuery,
  useQuery,
  UseQueryResult,
  type InfiniteData,
  type QueryKey,
} from "@tanstack/react-query";
import { createQueryKeys } from "../common/queryKeysFactory";
import { getProxyBaseUrl, getGlobalLitellmHeaderName, deriveErrorMessage, handleError } from "@/components/networking";
import { KeyResponse } from "@/components/key_team_helpers/key_list";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";

export const keyKeys = createQueryKeys("keys");

export interface KeysResponse {
  keys: KeyResponse[];
  total_count: number;
  current_page: number;
  total_pages: number;
}

export interface DeletedKeyResponse extends KeyResponse {
  deleted_at: string;
  deleted_by: string;
}

export interface DeletedKeysResponse {
  keys: DeletedKeyResponse[];
  total_count: number;
  current_page: number;
  total_pages: number;
}

export interface KeyListCallOptions {
  organizationID?: string | null;
  teamID?: string | null;
  projectID?: string | null;
  agentID?: string | null;
  selectedKeyAlias?: string | null;
  userID?: string | null;
  ownerUserID?: string;
  keyHash?: string | null;
  search?: string | null;
  sortBy?: string | null;
  sortOrder?: string | null;
  expand?: string | null;
  status?: string | null;
}

const keyListCall = async (accessToken: string, page: number, pageSize: number, options: KeyListCallOptions = {}) => {
  /**
   * Get all available keys on proxy
   */
  try {
    const baseUrl = getProxyBaseUrl();

    const params = new URLSearchParams(
      Object.entries({
        team_id: options.teamID,
        project_id: options.projectID,
        agent_id: options.agentID,
        organization_id: options.organizationID,
        key_alias: options.selectedKeyAlias,
        key_hash: options.keyHash,
        search: options.search,
        user_id: options.ownerUserID ?? options.userID,
        page,
        size: pageSize,
        sort_by: options.sortBy,
        sort_order: options.sortOrder,
        expand: options.expand,
        status: options.status,
        return_full_object: "true",
        include_team_keys: String(!options.ownerUserID),
        include_created_by_keys: String(!options.ownerUserID),
        // Opt into substring matching so the admin key-list search box keeps
        // matching partial user_id/key_alias. /key/list is exact by default.
        substring_matching: String(!options.ownerUserID),
      })
        .filter(([, value]) => value !== undefined && value !== null)
        .map(([key, value]) => [key, String(value)]),
    );

    const url = `${baseUrl ? `${baseUrl}/key/list` : "/key/list"}?${params}`;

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
    console.error("Failed to list keys:", error);
    throw error;
  }
};

export const useKeys = (
  page: number,
  pageSize: number,
  options: KeyListCallOptions = {},
  queryOptions: { enabled?: boolean } = {},
): UseQueryResult<KeysResponse> => {
  const { accessToken } = useAuthorized();

  return useQuery<KeysResponse>({
    queryKey: keyKeys.list({ page, limit: pageSize, ...options }),
    queryFn: async () => await keyListCall(accessToken!, page, pageSize, options),
    enabled: Boolean(accessToken) && (queryOptions.enabled ?? true),
    staleTime: 30000, // 30 seconds
    placeholderData: keepPreviousData,
  });
};

export interface OwnerRollupKeysResponse {
  keys: KeyResponse[];
  totalCount: number;
  isTruncated: boolean;
}

const OWNER_ROLLUP_PAGE_SIZE = 100;
const OWNER_ROLLUP_MAX_PAGES = 10;

const ownerRollupKeyKeys = createQueryKeys("ownerRollupKeys");

export const useKeysForOwnerRollup = (
  options: KeyListCallOptions = {},
  queryOptions: { enabled?: boolean } = {},
): UseQueryResult<OwnerRollupKeysResponse> => {
  const { accessToken } = useAuthorized();
  const rollupOptions: KeyListCallOptions = {
    ...options,
    sortBy: "spend",
    sortOrder: "desc",
    expand: options.expand ?? "user",
  };

  const queryConfig = {
    queryKey: ownerRollupKeyKeys.list({ page: 1, limit: OWNER_ROLLUP_PAGE_SIZE, ...rollupOptions }),
    queryFn: async (): Promise<OwnerRollupKeysResponse> => {
      const firstPage: KeysResponse = await keyListCall(accessToken!, 1, OWNER_ROLLUP_PAGE_SIZE, rollupOptions);
      const totalPages = Math.max(1, firstPage.total_pages ?? 1);
      const pagesToFetch = Math.min(totalPages, OWNER_ROLLUP_MAX_PAGES);

      if (pagesToFetch <= 1) {
        return {
          keys: firstPage.keys ?? [],
          totalCount: firstPage.total_count ?? firstPage.keys?.length ?? 0,
          isTruncated: false,
        };
      }

      const restPages = await Promise.all(
        Array.from({ length: pagesToFetch - 1 }, (_, index) =>
          keyListCall(accessToken!, index + 2, OWNER_ROLLUP_PAGE_SIZE, rollupOptions),
        ),
      );

      const allKeys = [firstPage, ...restPages].flatMap((page) => page.keys ?? []);
      const totalCount = firstPage.total_count ?? allKeys.length;
      return {
        keys: allKeys,
        totalCount,
        isTruncated: totalPages > OWNER_ROLLUP_MAX_PAGES,
      };
    },
    enabled: Boolean(accessToken) && (queryOptions.enabled ?? true),
    staleTime: 30000,
    placeholderData: keepPreviousData,
  };

  return useQuery<OwnerRollupKeysResponse>(queryConfig);
};

const infiniteKeyKeys = createQueryKeys("infiniteKeys");

export const useInfiniteKeys = (pageSize: number, options: KeyListCallOptions = {}) => {
  const { accessToken } = useAuthorized();

  const infiniteKeyListOptions = {
    queryKey: infiniteKeyKeys.list({ limit: pageSize, ...options }),
    queryFn: async ({ pageParam }: { pageParam: number }) => {
      if (!accessToken) throw new Error("Access token required");
      return await keyListCall(accessToken, pageParam, pageSize, options);
    },
    initialPageParam: 1,
    getNextPageParam: (lastPage: KeysResponse) =>
      lastPage.current_page < lastPage.total_pages ? lastPage.current_page + 1 : undefined,
    enabled: Boolean(accessToken),
    staleTime: 30_000,
  };

  return useInfiniteQuery<KeysResponse, Error, InfiniteData<KeysResponse>, QueryKey, number>(infiniteKeyListOptions);
};

export const deletedKeyKeys = createQueryKeys("deletedKeys");

export const invalidateKeyQueries = (queryClient: QueryClient) =>
  Promise.allSettled(
    [keyKeys, deletedKeyKeys, infiniteKeyKeys, ownerRollupKeyKeys].map((keys) =>
      queryClient.invalidateQueries({ queryKey: keys.all }),
    ),
  );

export const useDeletedKeys = (
  page: number,
  pageSize: number,
  options: KeyListCallOptions = {},
): UseQueryResult<DeletedKeysResponse> => {
  const { accessToken } = useAuthorized();

  return useQuery<DeletedKeysResponse>({
    queryKey: deletedKeyKeys.list({ page, limit: pageSize, ...options }),
    queryFn: async () => await keyListCall(accessToken!, page, pageSize, { ...options, status: "deleted" }),
    enabled: Boolean(accessToken),
    staleTime: 30000, // 30 seconds
    placeholderData: keepPreviousData,
  });
};
