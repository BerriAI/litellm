import React from "react";
import type { MCPServer } from "@/components/mcp_tools/types";
import { serversMissingClient } from "./saveVendorClient";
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
  if (!vendor) return null;
  return (
    <VendorClientDialog
      key={vendor}
      accessToken={accessToken}
      vendor={vendor}
      servers={serversMissingClient(servers, vendor)}
      onSaved={onSaved}
      onClose={onClose}
    />
  );
};
