import { useCallback, useSyncExternalStore } from "react";
import {
  LOCAL_STORAGE_EVENT,
  emitLocalStorageChange,
  getLocalStorageItem,
  removeLocalStorageItem,
  setLocalStorageItem,
} from "@/utils/localStorageUtils";

export const EXPAND_TOOL_CALLS_KEY = "litellm_chat_expand_tool_calls";

function subscribe(callback: () => void) {
  const onStorage = (e: StorageEvent) => {
    if (e.key === EXPAND_TOOL_CALLS_KEY) callback();
  };
  const onCustom = (e: Event) => {
    if ((e as CustomEvent<{ key: string }>).detail.key === EXPAND_TOOL_CALLS_KEY) callback();
  };
  window.addEventListener("storage", onStorage);
  window.addEventListener(LOCAL_STORAGE_EVENT, onCustom);
  return () => {
    window.removeEventListener("storage", onStorage);
    window.removeEventListener(LOCAL_STORAGE_EVENT, onCustom);
  };
}

const getSnapshot = () => getLocalStorageItem(EXPAND_TOOL_CALLS_KEY) === "true";

export function useExpandToolCalls(): [boolean, (expand: boolean) => void] {
  const expandToolCalls = useSyncExternalStore(subscribe, getSnapshot, () => false);
  const setExpandToolCalls = useCallback((expand: boolean) => {
    if (expand) {
      setLocalStorageItem(EXPAND_TOOL_CALLS_KEY, "true");
    } else {
      removeLocalStorageItem(EXPAND_TOOL_CALLS_KEY);
    }
    emitLocalStorageChange(EXPAND_TOOL_CALLS_KEY);
  }, []);
  return [expandToolCalls, setExpandToolCalls];
}
