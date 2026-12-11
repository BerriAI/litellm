"use client";

import { useQuery } from "@tanstack/react-query";
import { useTheme } from "next-themes";
import { useEffect, useRef, useState } from "react";
import { requestWorkspacesEntry, type WorkspacesView } from "@/lib/http/workspacesService";

export const WORKSPACES_THEME_MESSAGE = "litellm-workspaces-theme";

export function useWorkspacesEntry(view: WorkspacesView) {
  const { resolvedTheme } = useTheme();
  const [initialTheme] = useState(resolvedTheme);
  const options = {
    queryKey: ["workspaces", "entry", view],
    queryFn: () => requestWorkspacesEntry(view, initialTheme === "dark" ? "dark" : "light"),
    staleTime: Infinity,
    gcTime: 0,
    retry: false,
    refetchOnWindowFocus: false,
    refetchOnReconnect: false,
  } as const;
  return useQuery(options);
}

export function WorkspaceEmbed({ src, title, className }: { src: string; title: string; className?: string }) {
  const { resolvedTheme } = useTheme();
  const frame = useRef<HTMLIFrameElement>(null);
  const theme = resolvedTheme === "dark" ? "dark" : "light";
  const origin = new URL(src).origin;

  useEffect(() => {
    frame.current?.contentWindow?.postMessage({ type: WORKSPACES_THEME_MESSAGE, theme }, origin);
  }, [theme, origin]);

  return (
    <iframe
      ref={frame}
      src={src}
      title={title}
      className={className}
      allow="clipboard-read; clipboard-write"
      referrerPolicy="no-referrer"
    />
  );
}
