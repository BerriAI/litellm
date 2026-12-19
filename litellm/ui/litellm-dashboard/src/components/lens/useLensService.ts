"use client";

import { $api } from "@/lib/http/api";

export function useLensService(enabled = true) {
  return $api.useQuery("get", "/lens/service", undefined, { enabled, staleTime: 30_000 });
}
