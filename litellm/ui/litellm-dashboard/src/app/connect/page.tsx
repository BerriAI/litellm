"use client";

import { MyMCPConnections } from "@/components/mcp_tools/MyMCPConnections";
import { parseAsString, useQueryState } from "nuqs";
import { Suspense, useState } from "react";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import ConnectFlowSurface from "@/components/chat/ConnectFlowSurface";

function ConnectPageContent() {
  const { accessToken, userId } = useAuthorized();
  const [flow] = useQueryState("connect_flow", parseAsString);
  const [selectedServers, setSelectedServers] = useState<string[]>([]);

  return (
    <div className="mx-auto w-full max-w-5xl px-8 py-8">
      {flow === null ? (
        <MyMCPConnections accessToken={accessToken ?? ""} userId={userId ?? ""} />
      ) : (
        <ConnectFlowSurface
          accessToken={accessToken ?? ""}
          selectedServers={selectedServers}
          onChange={setSelectedServers}
        />
      )}
    </div>
  );
}

export default function ConnectPage() {
  return (
    <Suspense>
      <ConnectPageContent />
    </Suspense>
  );
}
