import React from "react";
import type { MCPServer } from "@/components/mcp_tools/types";
import { serversMissingClient } from "./saveVendorClient";
import { useGitHubAppReturn } from "./useGitHubAppReturn";
import { VendorClientDialog } from "./VendorClientDialog";

interface VendorClientSetupProps {
  accessToken: string;
  servers: MCPServer[];
  vendor: string | null;
  onSaved: () => Promise<unknown>;
  onClose: () => void;
}

export const VendorClientSetup: React.FC<VendorClientSetupProps> = ({
  accessToken,
  servers,
  vendor,
  onSaved,
  onClose,
}) => {
  const [isReturnClosed, setIsReturnClosed] = React.useState(false);
  const returnedApp = useGitHubAppReturn();
  const openVendor = vendor ?? (returnedApp && !isReturnClosed ? "github" : null);
  if (!openVendor) return null;
  const createdApp = openVendor === "github" ? returnedApp : null;
  return (
    <VendorClientDialog
      key={`${openVendor} ${createdApp?.client_id ?? ""}`}
      accessToken={accessToken}
      vendor={openVendor}
      servers={serversMissingClient(servers, openVendor)}
      createdApp={createdApp}
      onSaved={onSaved}
      onClose={() => {
        setIsReturnClosed(true);
        onClose();
      }}
    />
  );
};
