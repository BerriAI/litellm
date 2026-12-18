import type { TFunction } from "i18next";
import { parseAsString, useQueryStates } from "nuqs";
import { useCallback } from "react";

import type { LogEntry } from "../types";

export const LOG_ID_QUERY_PARAM = "log_id";
const DETAIL_PARAMS = {
  log_id: parseAsString,
  session_id: parseAsString,
  log_source_region: parseAsString,
  log_start_time: parseAsString,
};
const LOCAL_LOG_PARAMS = { log_source_region: null, log_start_time: null };

function logParams(log: LogEntry) {
  return {
    log_id: log.request_id,
    log_source_region: log.source_region ?? null,
    log_start_time: log.source_region ? log.startTime : null,
  };
}

export function isMultiRequestSession(log: LogEntry): boolean {
  return Boolean(log.session_id) && (log.session_total_count || 1) > 1;
}

export function requestLogRowLabel(log: LogEntry, t: TFunction): string {
  if (isMultiRequestSession(log)) {
    return t("logs.request.table.openSessionRowLabel", { id: log.session_id });
  }
  return log.request_id
    ? t("logs.request.table.openRequestRowLabel", { id: log.request_id })
    : t("logs.request.table.openRequestRowLabelNoId");
}

export interface LogDetailRouting {
  logId: string | null;
  sessionId: string | null;
  logSourceRegion: string | null;
  logStartTime: string | null;
  openLog: (log: LogEntry) => void;
  openSession: (sessionId: string, requestId: string | null) => void;
  selectLog: (log: LogEntry, sessionId?: string | null) => void;
  close: () => void;
}

export function useLogDetailRouting(): LogDetailRouting {
  const [{ log_id, session_id, log_source_region, log_start_time }, setParams] = useQueryStates(DETAIL_PARAMS, {
    history: "push",
  });

  const openLog = useCallback(
    (log: LogEntry) => {
      void setParams({ ...logParams(log), session_id: null });
    },
    [setParams],
  );

  const openSession = useCallback(
    (sessionId: string, requestId: string | null) => {
      void setParams({ session_id: sessionId, log_id: requestId, ...LOCAL_LOG_PARAMS });
    },
    [setParams],
  );

  const selectLog = useCallback(
    (log: LogEntry, sessionId?: string | null) => {
      void setParams(
        {
          ...logParams(log),
          ...(sessionId ? { session_id: sessionId } : {}),
        },
        { history: "replace" },
      );
    },
    [setParams],
  );

  const close = useCallback(() => {
    void setParams({ log_id: null, session_id: null, ...LOCAL_LOG_PARAMS });
  }, [setParams]);

  return {
    logId: log_id,
    sessionId: session_id,
    logSourceRegion: log_source_region,
    logStartTime: log_start_time,
    openLog,
    openSession,
    selectLog,
    close,
  };
}
