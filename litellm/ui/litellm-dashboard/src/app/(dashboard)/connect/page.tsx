"use client";

import { useState } from "react";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import ConnectFlowSurface from "@/components/chat/ConnectFlowSurface";

export default function ConnectPage() {
  const { accessToken, isAuthorized, isLoading } = useAuthorized();
  const [selectedServers, setSelectedServers] = useState<string[]>([]);

  if (isLoading || !isAuthorized || !accessToken) return null;

  return (
    <ConnectFlowSurface accessToken={accessToken} selectedServers={selectedServers} onChange={setSelectedServers} />
  );
}
