import moment from "moment";
import { useEffect } from "react";
import type { ParseKeys } from "i18next";
import { keepPreviousData, useQuery, useQueryClient, type UseQueryOptions } from "@tanstack/react-query";
import type { ColumnFiltersState, PaginationState, SortingState } from "@tanstack/react-table";
import { uiSpendLogsCall } from "../../networking";
import { Team } from "../../key_team_helpers/key_list";
import { fetchAllTeams } from "../../key_team_helpers/filter_helpers";
import { teamListScopeUserId } from "../../../utils/roles";
import { defaultPageSize } from "../../constants";
import { LOGS_SORT_FIELD_MAP, type LogEntry, type LogsSortField } from "../types";
import { isResolvedModelSelection } from "./modelFilterSelection";

export interface PaginatedResponse {
  data: LogEntry[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
  total_is_capped?: boolean;
  next_session_cursor?: string | null;
  has_more?: boolean;
}

export const LOG_FILTER_IDS = {
  TEAM_ID: "team_id",
  SPAN_TYPE: "span_type",
  STATUS: "status",
  CACHE_STATUS: "cache_hit",
  CREDENTIAL: "used_client_oauth_token",
  KEY_ALIAS: "key_alias",
  END_USER: "end_user",
  ERROR_CODE: "error_code",
  ERROR_MESSAGE: "error_message",
  KEY_HASH: "key_hash",
  SESSION_ID: "session_id",
  MODEL_ID: "model_id",
  PUBLIC_MODEL_OR_SEARCH_TOOL: "model",
  REQUEST_ID: "request_id",
  USER_ID: "user_id",
  SEARCH: "search",
} as const;

export const LOG_FILTER_LABELS: Record<string, ParseKeys> = {
  [LOG_FILTER_IDS.TEAM_ID]: "logs.request.filters.teamId",
  [LOG_FILTER_IDS.SPAN_TYPE]: "logs.request.filters.spanType",
  [LOG_FILTER_IDS.STATUS]: "logs.request.filters.status",
  [LOG_FILTER_IDS.CACHE_STATUS]: "logs.request.filters.cache",
  [LOG_FILTER_IDS.CREDENTIAL]: "logs.request.filters.credential",
  [LOG_FILTER_IDS.KEY_ALIAS]: "logs.request.filters.keyAlias",
  [LOG_FILTER_IDS.USER_ID]: "logs.request.filters.userId",
  [LOG_FILTER_IDS.END_USER]: "logs.request.filters.endUser",
  [LOG_FILTER_IDS.ERROR_CODE]: "logs.request.filters.errorCode",
  [LOG_FILTER_IDS.ERROR_MESSAGE]: "logs.request.filters.errorMessage",
  [LOG_FILTER_IDS.KEY_HASH]: "logs.request.filters.keyHash",
  [LOG_FILTER_IDS.SESSION_ID]: "logs.request.filters.sessionId",
  [LOG_FILTER_IDS.MODEL_ID]: "logs.request.filters.model",
  [LOG_FILTER_IDS.PUBLIC_MODEL_OR_SEARCH_TOOL]: "logs.request.filters.publicModelOrSearchTool",
  [LOG_FILTER_IDS.SEARCH]: "logs.request.filters.search",
};

export interface LogsWindow {
  start_date: string;
  end_date: string;
}

export const formatLogsWindow = (
  startTime: string,
  endTime: string,
  isCustomDate: boolean,
  presetEndMs: number = Date.now(),
): LogsWindow => ({
  start_date: moment(startTime).utc().format("YYYY-MM-DD HH:mm:ss"),
  end_date: isCustomDate
    ? moment(endTime).utc().format("YYYY-MM-DD HH:mm:ss")
    : moment(presetEndMs).utc().format("YYYY-MM-DD HH:mm:ss"),
});

export const LOGS_WINDOW_TICK_MS = 60000;

/**
 * Stable end bound for anything that memoizes a preset (non-custom) window.
 *
 * The logs query re-reads "now" on every fetch, so a live-tail refresh keeps moving
 * its end bound. A memoized window needs to follow, or it pins a bound the table has
 * already passed and stops offering end users the table is showing. Rounding the
 * last-fetch time UP to the next bucket keeps the value stable between ticks (so the
 * query key does not churn per render) while never trailing behind the table.
 */
export const getLogsWindowEndBound = (lastFetchedAtMs: number): number =>
  (Math.floor(lastFetchedAtMs / LOGS_WINDOW_TICK_MS) + 1) * LOGS_WINDOW_TICK_MS;

export const LIVE_TAIL_INTERVAL_MS = 15000;

export const getLiveTailRefetchInterval = (isLiveTail: boolean, pageIndex: number): number | false =>
  isLiveTail && pageIndex === 0 ? LIVE_TAIL_INTERVAL_MS : false;

export const DEFAULT_LOGS_SORTING: SortingState = [{ id: "startTime", desc: true }];

const isSortField = (id: string): id is LogsSortField => Object.hasOwn(LOGS_SORT_FIELD_MAP, id);

export const getFilterValue = (columnFilters: ColumnFiltersState, columnId: string): string | undefined => {
  const entry = columnFilters.find((filter) => filter.id === columnId);
  if (typeof entry?.value !== "string") return undefined;
  const trimmed = entry.value.trim();
  return trimmed === "" ? undefined : trimmed;
};

export function useLogFilterLogic({
  accessToken,
  token,
  userRole,
  userID,
  columnFilters,
  activeTab,
  isLiveTail,
  excludeInternalHealthChecks,
  startTime,
  endTime,
  pagination,
  isCustomDate,
  sorting,
  sessionCursors = {},
}: {
  accessToken: string | null;
  token: string | null;
  userRole: string | null;
  userID: string | null;
  columnFilters: ColumnFiltersState;
  activeTab: string;
  isLiveTail: boolean;
  excludeInternalHealthChecks: boolean;
  startTime: string;
  endTime: string;
  pagination: PaginationState;
  isCustomDate: boolean;
  sorting: SortingState;
  sessionCursors?: Record<number, string>;
}) {
  const pageSize = pagination.pageSize || defaultPageSize;
  const activeSort = sorting[0] ?? DEFAULT_LOGS_SORTING[0];
  const sortBy: LogsSortField = isSortField(activeSort.id) ? activeSort.id : "startTime";
  const sortOrder: "asc" | "desc" = activeSort.desc ? "desc" : "asc";
  const usesSessionCursor = sortBy === "startTime";
  const sessionCursor = usesSessionCursor ? sessionCursors[pagination.pageIndex] : undefined;

  const getRequestOptions = () => {
    const window = formatLogsWindow(startTime, endTime, isCustomDate);

    const userIdFilter = getFilterValue(columnFilters, LOG_FILTER_IDS.USER_ID);
    const modelFilter = columnFilters.find((filter) => filter.id === LOG_FILTER_IDS.MODEL_ID)?.value;
    const resolvedModel = isResolvedModelSelection(modelFilter) ? modelFilter : undefined;

    return {
      accessToken: accessToken ?? "",
      start_date: window.start_date,
      end_date: window.end_date,
      page: pagination.pageIndex + 1,
      page_size: pageSize,
      params: {
        api_key: getFilterValue(columnFilters, LOG_FILTER_IDS.KEY_HASH),
        team_id: getFilterValue(columnFilters, LOG_FILTER_IDS.TEAM_ID),
        request_id: getFilterValue(columnFilters, LOG_FILTER_IDS.REQUEST_ID),
        search: getFilterValue(columnFilters, LOG_FILTER_IDS.SEARCH),
        session_id: getFilterValue(columnFilters, LOG_FILTER_IDS.SESSION_ID),
        user_id: userIdFilter,
        end_user: getFilterValue(columnFilters, LOG_FILTER_IDS.END_USER),
        status_filter: getFilterValue(columnFilters, LOG_FILTER_IDS.STATUS),
        cache_hit_filter: getFilterValue(columnFilters, LOG_FILTER_IDS.CACHE_STATUS),
        used_client_oauth_token: getFilterValue(columnFilters, LOG_FILTER_IDS.CREDENTIAL),
        span_type: getFilterValue(columnFilters, LOG_FILTER_IDS.SPAN_TYPE),
        model_id: resolvedModel?.deploymentId ?? getFilterValue(columnFilters, LOG_FILTER_IDS.MODEL_ID),
        model: resolvedModel?.model,
        model_group: getFilterValue(columnFilters, LOG_FILTER_IDS.PUBLIC_MODEL_OR_SEARCH_TOOL),
        key_alias: getFilterValue(columnFilters, LOG_FILTER_IDS.KEY_ALIAS),
        error_code: getFilterValue(columnFilters, LOG_FILTER_IDS.ERROR_CODE),
        error_message: getFilterValue(columnFilters, LOG_FILTER_IDS.ERROR_MESSAGE),
        sort_by: sortBy,
        sort_order: sortOrder,
        exclude_internal_health_checks: excludeInternalHealthChecks,
        group_by_session: true,
        session_cursor: sessionCursor,
      },
    };
  };

  const logsQueryOptions: UseQueryOptions<PaginatedResponse> = {
    queryKey: [
      "logs",
      "table",
      pagination.pageIndex,
      pageSize,
      startTime,
      endTime,
      isCustomDate,
      columnFilters,
      sortBy,
      sortOrder,
      excludeInternalHealthChecks,
      sessionCursor,
    ],
    queryFn: async ({ signal }) => {
      if (!accessToken || !token || !userRole || !userID) {
        return {
          data: [],
          total: 0,
          page: 1,
          page_size: pageSize,
          total_pages: 0,
        };
      }

      return await uiSpendLogsCall({ ...getRequestOptions(), signal });
    },
    enabled: !!accessToken && !!token && !!userRole && !!userID && activeTab === "request logs",
    refetchInterval: getLiveTailRefetchInterval(isLiveTail, pagination.pageIndex),
    placeholderData: keepPreviousData,
    refetchIntervalInBackground: false,
  };

  const logsQuery = useQuery(logsQueryOptions);

  const queryClient = useQueryClient();
  useEffect(() => {
    if (activeTab !== "request logs") void queryClient.cancelQueries({ queryKey: ["logs", "table"] });
  }, [activeTab, queryClient]);

  const filteredLogs: PaginatedResponse = logsQuery.data ?? {
    data: [],
    total: 0,
    page: 1,
    page_size: pageSize,
    total_pages: 0,
  };

  const teamListUserID = teamListScopeUserId(userRole, userID);

  const allTeamsQueryOptions: UseQueryOptions<Team[], Error> = {
    queryKey: ["allTeamsForLogFilters", accessToken, teamListUserID],
    queryFn: async () => {
      if (!accessToken) return [];
      const teamsData = await fetchAllTeams(accessToken, null, teamListUserID);
      return teamsData || [];
    },
    enabled: !!accessToken,
  };

  const { data: allTeams } = useQuery(allTeamsQueryOptions);

  return {
    getRequestOptions,
    logsQuery,
    filteredLogs,
    allTeams,
    usesSessionCursor,
  };
}
