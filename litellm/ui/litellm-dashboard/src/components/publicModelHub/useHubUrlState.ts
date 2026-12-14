"use client";

import { createSerializer, parseAsString, parseAsStringLiteral, useQueryStates } from "nuqs";
import { usePathname, useSearchParams } from "next/navigation";
import { useCallback, useEffect } from "react";

import { recordUiEvent } from "@/lib/telemetry/uiEvents";
import { routeSegmentForPathname } from "@/utils/uiHref";

export const DEFAULT_HUB_TABS = ["models", "skills"] as const;
export const HUB_TABS = [...DEFAULT_HUB_TABS, "agents", "mcp"] as const;
export type HubTab = (typeof HUB_TABS)[number];

const OPEN_PARAM = { open: parseAsString };
const HUB_PARAMS = {
  tab: parseAsStringLiteral(HUB_TABS).withDefault("models"),
  ...OPEN_PARAM,
};
const serializeOpen = createSerializer(OPEN_PARAM);

export function useHubUrlState(showAgentsAndMcp: boolean | undefined) {
  const [state, setState] = useQueryStates(HUB_PARAMS);
  const page = routeSegmentForPathname(usePathname() ?? "") || "home";
  const tabs: readonly HubTab[] = showAgentsAndMcp ? HUB_TABS : DEFAULT_HUB_TABS;
  const hidden = !tabs.includes(state.tab);
  const tab: HubTab = hidden ? "models" : state.tab;
  useEffect(() => {
    if (hidden && showAgentsAndMcp === false) void setState({ tab: null, open: null });
  }, [hidden, showAgentsAndMcp, setState]);
  const setOpen = useCallback((key: string | null) => void setState({ open: key }), [setState]);
  const setTab = useCallback(
    (next: HubTab) => {
      void recordUiEvent({ page, action: "click", target: `tab=${next}` });
      void setState({ tab: next, open: null });
    },
    [page, setState],
  );
  return { tabs, tab, setTab, open: hidden ? null : state.open || null, setOpen };
}

export function useOpenHref() {
  const params = useSearchParams();
  return useCallback((key: string) => serializeOpen(params ?? new URLSearchParams(), { open: key }), [params]);
}
