"use client";

import { createSerializer, parseAsString, parseAsStringLiteral, useQueryStates } from "nuqs";
import { usePathname, useSearchParams } from "next/navigation";
import { type MouseEvent, useCallback, useEffect } from "react";

import { recordUiEvent } from "@/lib/telemetry/uiEvents";
import { routeSegmentForPathname } from "@/utils/uiHref";

export const DEFAULT_HUB_TABS = ["models", "skills"] as const;
export const HUB_TABS = ["models", "agents", "mcp", "skills"] as const;
export type HubTab = (typeof HUB_TABS)[number];

const OPEN_PARAM = { open: parseAsString, openId: parseAsString };
const HUB_PARAMS = { tab: parseAsStringLiteral(HUB_TABS).withDefault("models"), ...OPEN_PARAM };
const serializeOpen = createSerializer(OPEN_PARAM);

export function useHubUrlState(showAgentsAndMcp: boolean | undefined) {
  const [state, setState] = useQueryStates(HUB_PARAMS);
  const page = routeSegmentForPathname(usePathname() ?? "") || "home";
  const tabs: readonly HubTab[] = showAgentsAndMcp ? HUB_TABS : DEFAULT_HUB_TABS;
  const optionalTab = state.tab === "agents" || state.tab === "mcp" ? state.tab : null;
  const pendingTab = showAgentsAndMcp === undefined ? optionalTab : null;
  const retired = optionalTab !== null && showAgentsAndMcp === false;
  const tab: HubTab = retired ? "models" : state.tab;
  useEffect(() => {
    if (retired) void setState({ tab: null, open: null, openId: null });
  }, [retired, setState]);
  const setOpen = useCallback(
    (open: string | null, openId: string | null = null) => void setState({ open, openId }),
    [setState],
  );
  const setTab = useCallback(
    (next: HubTab) => {
      void recordUiEvent({ page, action: "click", target: `tab=${next}` });
      void setState({ tab: next, open: null, openId: null });
    },
    [page, setState],
  );
  const open = pendingTab || retired ? null : state.open || null;
  return { tabs, tab, setTab, pendingTab, open, openId: open ? state.openId : null, setOpen };
}

export function useOpenLink(open: string, onSelect: (name: string, id?: string) => void, openId?: string) {
  const params = useSearchParams();
  const href = serializeOpen(params ?? new URLSearchParams(), { open, openId: openId ?? null });
  const onClick = (event: MouseEvent<HTMLAnchorElement>) => {
    if (event.button !== 0 || event.defaultPrevented) return;
    if (event.metaKey || event.ctrlKey) return;
    if (event.shiftKey || event.altKey) return;
    event.preventDefault();
    onSelect(open, openId);
  };
  return { href, onClick };
}
