"use client";

import ClaudeCodePluginsPanel from "./_components/ClaudeCodePluginsPanel";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";

export default function Skills() {
  const { accessToken, userId, userRole, isViewOnly } = useAuthorized();
  return (
    <ClaudeCodePluginsPanel accessToken={accessToken} userId={userId} userRole={userRole} isViewOnly={isViewOnly} />
  );
}
