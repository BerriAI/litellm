"use client";

import { useMutation, useQuery, useQueryClient, type UseQueryResult } from "@tanstack/react-query";

import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import {
  isMigrating,
  type AppliedBudgetsMigration,
  type AppliedBudgetsMode,
} from "@/app/(dashboard)/budgets/_components/appliedBudgetsMigration";
import { apiClient } from "@/components/networking";

import { budgetKeys } from "./useBudgets";

const MIGRATION_PATH = "/budget/applied/migration";
const MIGRATING_REFETCH_MS = 5_000;

const migrationKey = [...budgetKeys.all, "applied-migration"];

export const useAppliedBudgetsMigration = (enabled: boolean): UseQueryResult<AppliedBudgetsMigration> => {
  const { accessToken } = useAuthorized();
  const queryOptions = {
    queryKey: migrationKey,
    queryFn: () => apiClient.get<AppliedBudgetsMigration>(MIGRATION_PATH, { accessToken }),
    enabled: Boolean(accessToken) && enabled,
    refetchInterval: (query: { state: { data?: AppliedBudgetsMigration } }) =>
      query.state.data && isMigrating(query.state.data) ? MIGRATING_REFETCH_MS : false,
  };
  return useQuery(queryOptions);
};

export const useSetAppliedBudgetsMode = () => {
  const { accessToken } = useAuthorized();
  const queryClient = useQueryClient();
  return useMutation<AppliedBudgetsMigration, Error, AppliedBudgetsMode>({
    mutationFn: (mode) =>
      apiClient.post<AppliedBudgetsMigration>(MIGRATION_PATH, { accessToken, body: { use_applied_budgets: mode } }),
    onSuccess: (migration) => {
      queryClient.setQueryData(migrationKey, migration);
    },
  });
};
