"use client";

import { z } from "zod";
import { clearStorage, storageKey, useStoredValue, writeStorage } from "@/lib/storage";

export const PREVIEW_ROLES = ["internal_user", "internal_user_viewer", "proxy_admin_viewer"] as const;
export type PreviewRole = (typeof PREVIEW_ROLES)[number];

const previewRoleKey = storageKey<PreviewRole | null>(
  "session",
  "litellm.previewRole",
  z.enum(PREVIEW_ROLES).nullable(),
  null,
);

export const setPreviewRole = (role: PreviewRole | null) => {
  if (role === null) {
    clearStorage(previewRoleKey);
  } else {
    writeStorage(previewRoleKey, role);
  }
};

export const usePreviewRole = (): PreviewRole | null => useStoredValue(previewRoleKey)[0];
