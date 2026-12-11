"use client";

import { useQuery } from "@tanstack/react-query";
import type { ColumnFiltersState, SortingState } from "@tanstack/react-table";
import { useCallback } from "react";

import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { apiClient } from "@/components/networking";
import type { components } from "@/lib/http/schema";

import { createQueryKeys } from "../common/queryKeysFactory";
import { useResourceList, type ResourceListQuery, type ResourceListResult } from "../common/useResourceList";

export type AppliedBudget = components["schemas"]["AppliedBudgetItem"];
export type AppliedBudgetEntityType = AppliedBudget["entity_type"];
type AppliedBudgetListResponse = components["schemas"]["ListResponse_AppliedBudgetItem_"];
type AppliedBudgetCounts = components["schemas"]["AppliedBudgetCounts"];

const APPLIED_BUDGETS_PATH = "/management/v1/applied-budgets";
export const ENTITY_TYPE_FILTER_ID = "entity_type";

const appliedBudgetKeys = createQueryKeys("appliedBudgets");

const DEFAULT_SORTING: SortingState = [];

export const serializeAppliedBudgetFilters = (filters: ColumnFiltersState): Readonly<Record<string, string>> => {
  const type = filters.find((filter) => filter.id === ENTITY_TYPE_FILTER_ID)?.value;
  return typeof type === "string" ? { "filter[entity_type][in]": type } : {};
};

export const useAppliedBudgetList = (): ResourceListResult<AppliedBudget> => {
  const { accessToken } = useAuthorized();

  const fetchPage = useCallback(
    (query: ResourceListQuery, signal: AbortSignal): Promise<AppliedBudgetListResponse> =>
      apiClient.get<AppliedBudgetListResponse>(APPLIED_BUDGETS_PATH, { accessToken, query, signal }),
    [accessToken],
  );

  const options = {
    queryKey: appliedBudgetKeys.lists(),
    fetchPage,
    serializeFilters: serializeAppliedBudgetFilters,
    defaultSorting: DEFAULT_SORTING,
    defaultPageSize: 50,
    enabled: Boolean(accessToken),
  };
  return useResourceList<AppliedBudget>(options);
};

export const useAppliedBudgetCounts = () => {
  const { accessToken } = useAuthorized();
  const options = {
    queryKey: [...appliedBudgetKeys.all, "counts"],
    queryFn: ({ signal }: { signal: AbortSignal }) =>
      apiClient.get<AppliedBudgetCounts>(`${APPLIED_BUDGETS_PATH}/counts`, { accessToken, signal }),
    enabled: Boolean(accessToken),
    select: (data: AppliedBudgetCounts) => data.counts,
  };
  return useQuery(options);
};
