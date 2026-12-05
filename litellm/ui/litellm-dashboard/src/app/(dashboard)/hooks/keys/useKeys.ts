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

export const ROLLUP_PAGE_SIZE = 100;
export const ROLLUP_MAX_PAGES = 20;
const ROLLUP_CONCURRENCY = 4;

export interface AllKeysRollupResult {
  keys: KeyResponse[];
  totalCount: number;
  isTruncated: boolean;
}

const keysRollupKeys = createQueryKeys("keysRollup");

const fetchAllKeysForRollup = async (
  accessToken: string,
  options: KeyListCallOptions,
): Promise<AllKeysRollupResult> => {
  const queryOptions: KeyListCallOptions = {
    ...options,
    sortBy: "spend",
    sortOrder: "desc",
    expand: "user",
  };

  const firstPage: KeysResponse = await keyListCall(accessToken, 1, ROLLUP_PAGE_SIZE, queryOptions);
  const totalPages = Math.max(1, firstPage.total_pages ?? 1);
  const pagesToFetch = Math.min(totalPages, ROLLUP_MAX_PAGES);
  const seen = new Set<string>();
  const collected: KeyResponse[] = [];

  const appendUnique = (pageKeys: KeyResponse[] | undefined) => {
    for (const key of pageKeys ?? []) {
      const id = key.token || key.token_id;
      if (id && seen.has(id)) continue;
      if (id) seen.add(id);
      collected.push(key);
    }
  };

  appendUnique(firstPage.keys);

  for (let start = 2; start <= pagesToFetch; start += ROLLUP_CONCURRENCY) {
    const batchPages: number[] = [];
    for (let page = start; page < start + ROLLUP_CONCURRENCY && page <= pagesToFetch; page += 1) {
      batchPages.push(page);
    }
    const batchResults: KeysResponse[] = await Promise.all(
      batchPages.map((page) => keyListCall(accessToken, page, ROLLUP_PAGE_SIZE, queryOptions)),
    );
    for (const result of batchResults) {
      appendUnique(result.keys);
    }
  }

  return {
    keys: collected,
    totalCount: firstPage.total_count ?? collected.length,
    isTruncated: totalPages > ROLLUP_MAX_PAGES,
  };
};

export const useAllKeysForRollup = (
  options: KeyListCallOptions = {},
  queryOptions: { enabled?: boolean } = {},
): UseQueryResult<AllKeysRollupResult> => {
  const { accessToken } = useAuthorized();

  const rollupQueryOptions = {
    queryKey: keysRollupKeys.list({ page: 1, limit: ROLLUP_PAGE_SIZE, ...options }),
    queryFn: async () => await fetchAllKeysForRollup(accessToken!, options),
    enabled: Boolean(accessToken) && (queryOptions.enabled ?? true),
    staleTime: 30000,
    placeholderData: keepPreviousData,
  };

  return useQuery<AllKeysRollupResult>(rollupQueryOptions);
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
    [keyKeys, deletedKeyKeys, infiniteKeyKeys, keysRollupKeys].map((keys) =>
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
