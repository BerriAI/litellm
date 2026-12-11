"use client";

import { productNames } from "@/i18n/untranslated/productNames";
import { useWorkspacesEntry, WorkspaceEmbed } from "./WorkspaceEmbed";

export function WorkspaceSidebar({ collapsed }: { collapsed: boolean }) {
  const entry = useWorkspacesEntry("sidebar");
  if (collapsed || !entry.data) return null;
  return <WorkspaceEmbed src={entry.data} title={productNames.liteLLMWorkspaces} className="h-[70vh] w-full border-0" />;
}
