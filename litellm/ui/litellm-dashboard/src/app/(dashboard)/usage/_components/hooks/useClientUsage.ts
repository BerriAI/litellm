import { useCallback, useEffect, useState } from "react";
import { uiSpendLogsCall } from "@/components/networking";
import i18n from "@/i18n/i18n";
import {
  CLIENT_REQUEST_LIMIT,
  clientUsageFromLogs,
  emptyClientUsage,
  type ClientUsageResult,
  type ClientUsageScope,
} from "./clientUsageData";

interface ClientUsageOptions {
  accessToken: string | null;
  startTime: Date | null;
  endTime: Date | null;
  userId: string | null;
  teamId?: string | null;
  client: ClientUsageScope["client"] | null;
  fromToolBudget?: boolean;
}

const utcSecond = (time: number) => new Date(time).toISOString().slice(0, 19).replace("T", " ");

export function useClientUsage({
  accessToken,
  startTime,
  endTime,
  userId,
  teamId = null,
  client,
  fromToolBudget = false,
}: ClientUsageOptions) {
  const start = startTime?.getTime() ?? Number.NaN;
  const end = endTime?.getTime() ?? Number.NaN;
  const scopeError = (() => {
    if (client === null) return null;
    if (!userId && !teamId) return i18n.t("usage.clientUsage.errors.selectUserOrTeam");
    if (!Number.isFinite(start) || !Number.isFinite(end) || start > end)
      return i18n.t("usage.clientUsage.errors.invalidRange");
    if (!accessToken) return i18n.t("usage.clientUsage.errors.signIn");
    return null;
  })();
  const enabled = client !== null && scopeError === null;
  const [attempt, setAttempt] = useState(0);
  const reload = useCallback(() => setAttempt((current) => current + 1), []);
  const key = JSON.stringify([attempt, accessToken, start, end, userId, teamId, client, fromToolBudget]);
  const [settled, setSettled] = useState<{ key: string; result: ClientUsageResult } | null>(null);

  useEffect(() => {
    if (!enabled) return;
    if (!accessToken || !client) return;
    if (!userId && !teamId) return;
    let cancelled = false;
    const scope = { userId, teamId, client, fromToolBudget, startTime: new Date(start), endTime: new Date(end) };
    const request = {
      accessToken,
      start_date: utcSecond(Math.floor(start / 1000) * 1000),
      end_date: utcSecond(Math.ceil(end / 1000) * 1000),
      page: 1,
      page_size: CLIENT_REQUEST_LIMIT,
      params: {
        ...(userId ? { user_id: userId } : {}),
        ...(teamId ? { team_id: teamId } : {}),
        sort_by: "startTime",
        sort_order: "desc" as const,
        group_by_session: false,
      },
    };
    uiSpendLogsCall(request)
      .then((response: unknown) => {
        if (!cancelled) setSettled({ key, result: clientUsageFromLogs(response, scope) });
      })
      .catch((error: unknown) => {
        if (!cancelled) {
          setSettled({
            key,
            result: emptyClientUsage(
              error instanceof Error ? error.message : i18n.t("usage.clientUsage.errors.loadFailed"),
            ),
          });
        }
      });
    return () => {
      cancelled = true;
    };
  }, [enabled, accessToken, start, end, userId, teamId, client, fromToolBudget, key]);

  const current = enabled && settled?.key === key ? settled.result : emptyClientUsage(scopeError);
  return { ...current, loading: enabled && settled?.key !== key, reload };
}
