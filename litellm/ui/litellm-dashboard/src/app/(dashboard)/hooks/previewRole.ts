"use client";

import { useSyncExternalStore } from "react";

const STORAGE_KEY = "litellm.previewRole";

export const PREVIEW_ROLES = ["internal_user", "internal_user_viewer", "proxy_admin_viewer"] as const;
export type PreviewRole = (typeof PREVIEW_ROLES)[number];

const listeners = new Set<() => void>();

const isPreviewRole = (value: string | null): value is PreviewRole =>
  value !== null && (PREVIEW_ROLES as readonly string[]).includes(value);

const read = (): PreviewRole | null => {
  if (typeof window === "undefined") return null;
  const stored = window.sessionStorage.getItem(STORAGE_KEY);
  return isPreviewRole(stored) ? stored : null;
};

const subscribe = (listener: () => void) => {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
};

export const setPreviewRole = (role: PreviewRole | null) => {
  if (role === null) {
    window.sessionStorage.removeItem(STORAGE_KEY);
  } else {
    window.sessionStorage.setItem(STORAGE_KEY, role);
  }
  listeners.forEach((listener) => listener());
};

export const usePreviewRole = (): PreviewRole | null => useSyncExternalStore(subscribe, read, () => null);
