"use client";

import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import WorkspacesView from "./WorkspacesView";

export default function WorkspacesPage() {
  const { isLoading, isAuthorized } = useAuthorized();
  if (isLoading || !isAuthorized) return null;
  return <WorkspacesView />;
}
