"use client";

import { useState, useCallback } from "react";
import { switchToWorkerUrl, WorkerInfo } from "@/components/networking";
import { useUIConfig } from "@/app/(dashboard)/hooks/uiConfig/useUIConfig";
import { isLogoutInFlight } from "@/app/(dashboard)/hooks/useLogout";
import i18n from "@/i18n/i18n";
import { toast } from "@/lib/toast";
import { clearTokenCookies } from "@/utils/cookieUtils";
import { clearStoredReturnUrl } from "@/utils/returnUrlUtils";
import { navigateToUiDocument, uiHref, workerLoginHref } from "@/utils/uiHref";
import {
  getActiveWorkerToken,
  isWorkerNavigationPending,
  isWorkerRouteInvalidated,
  readWorkerSessions,
  readWorkerStorage,
  SELECTED_WORKER_KEY,
  setOutgoingWorker,
  type WorkerSession,
  workerSessionRequest,
  WORKER_URL_KEY,
  writeWorkerSessions,
  writeWorkerStorage,
} from "@/utils/workerSessions";

let latestSwitchRequest = 0;

function canSwitchWorker(): boolean {
  return !isLogoutInFlight() && !isWorkerNavigationPending() && !isWorkerRouteInvalidated();
}

interface UseWorkerReturn {
  isControlPlane: boolean;
  workers: WorkerInfo[];
  selectedWorkerId: string | null;
  selectedWorker: WorkerInfo | null;
  selectWorker: (workerId: string) => void;
  disconnectFromWorker: () => void;
  switchWorker: (workerId: string) => Promise<void>;
}

export const useWorker = (): UseWorkerReturn => {
  const { data: uiConfig, refetch } = useUIConfig();
  const isControlPlane = uiConfig?.is_control_plane ?? false;
  const workers: WorkerInfo[] = uiConfig?.workers ?? [];

  const [selectedWorkerId, setSelectedWorkerId] = useState<string | null>(() => {
    return readWorkerStorage(SELECTED_WORKER_KEY);
  });

  const selectedWorker = workers.find((w) => w.worker_id === selectedWorkerId) ?? null;

  const selectWorker = useCallback(
    (workerId: string) => {
      const worker = workers.find((w) => w.worker_id === workerId);
      if (!worker) return;
      setSelectedWorkerId(workerId);
      writeWorkerStorage(SELECTED_WORKER_KEY, workerId);
      switchToWorkerUrl(worker.url);
    },
    [workers],
  );

  const disconnectFromWorker = useCallback(() => {
    setSelectedWorkerId(null);
    writeWorkerStorage(SELECTED_WORKER_KEY, null);
    switchToWorkerUrl(null);
  }, []);

  const getRegisteredUrl = async (workerId: string) => {
    const registry = await refetch();
    if (!registry.isSuccess) return undefined;
    if (!registry.data.is_control_plane) return null;
    return registry.data.workers?.find((worker) => worker.worker_id === workerId)?.url ?? null;
  };

  const validateDestination = async (workerId: string, saved: WorkerSession | undefined) => {
    if (!saved) return "rejected";
    const registeredUrl = await getRegisteredUrl(workerId);
    if (registeredUrl === undefined || isWorkerRouteInvalidated()) return "unavailable";
    if (saved.url !== registeredUrl) return "rejected";
    return workerSessionRequest(saved, "validate");
  };

  const refreshCurrentWorker = async (workerId: string, request: number) => {
    const registeredUrl = await getRegisteredUrl(workerId);
    if (request === latestSwitchRequest && registeredUrl === undefined) {
      toast.error(i18n.t("toast.titles.serviceUnavailable"));
    }
  };

  const switchWorker = async (workerId: string) => {
    if (!canSwitchWorker()) return;
    const destination = workers.find((w) => w.worker_id === workerId);
    const sourceId = readWorkerStorage(SELECTED_WORKER_KEY);
    if (!destination) return;
    const request = ++latestSwitchRequest;
    if (workerId === sourceId) return refreshCurrentWorker(workerId, request);
    const sourceUrl = readWorkerStorage(WORKER_URL_KEY);
    const sourceToken = getActiveWorkerToken();
    const saved = readWorkerSessions().get(workerId);
    const result = await validateDestination(workerId, saved);
    if (request !== latestSwitchRequest || !canSwitchWorker()) return;
    if (sourceId !== readWorkerStorage(SELECTED_WORKER_KEY)) return;
    if (sourceUrl !== readWorkerStorage(WORKER_URL_KEY) || sourceToken !== getActiveWorkerToken()) return;
    const sessions = readWorkerSessions();
    const current = sessions.get(workerId);
    if (current?.token !== saved?.token || current?.url !== saved?.url) return;
    if (result === "unavailable") {
      toast.error(i18n.t("toast.titles.serviceUnavailable"));
      return;
    }
    clearTokenCookies(true);
    clearStoredReturnUrl();
    setOutgoingWorker({ token: sourceToken });
    if (result === "valid" && saved) {
      writeWorkerStorage(SELECTED_WORKER_KEY, workerId);
      writeWorkerStorage(WORKER_URL_KEY, saved.url);
      navigateToUiDocument(uiHref(""));
      return;
    }
    if (result === "rejected") {
      sessions.delete(workerId);
      writeWorkerSessions(sessions);
    }
    writeWorkerStorage(SELECTED_WORKER_KEY, null);
    writeWorkerStorage(WORKER_URL_KEY, null);
    navigateToUiDocument(workerLoginHref(workerId));
  };

  return {
    isControlPlane,
    workers,
    selectedWorkerId,
    selectedWorker,
    selectWorker,
    disconnectFromWorker,
    switchWorker,
  };
};
