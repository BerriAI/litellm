import type { ParseKeys } from "i18next";
import { type FC } from "react";
import { useTranslation } from "react-i18next";
import { TriangleAlert } from "lucide-react";
import { Alert, AlertDescription, AlertTitle } from "@/components/shared/Alert";
import { SelectItem } from "@/components/ui/select";
import { SimpleTooltip } from "@/components/ui/tooltip";
import { TRANSPORT, TRANSPORT_ITEMS } from "@/components/mcp_tools/types";
import { $api } from "@/lib/http/api";
import { useControlPlane } from "@/contexts/ControlPlaneContext";
import en from "@/i18n/locales/en.json";

import { useCanEdit } from "./LockableSection";
import { PROXY_ADMIN_TRANSPORTS } from "./mcpAccess";

export const STDIO_DISABLED_MESSAGE_KEY: ParseKeys = "mcpServers.stdioAvailability.disabledMessage";

export const STDIO_DISABLED_MESSAGE = en.mcpServers.stdioAvailability.disabledMessage;

export const useMcpStdioEnabled = (): boolean => {
  const controlPlane = useControlPlane();
  const { data } = $api.useQuery("get", "/.well-known/litellm-ui-config", undefined, { enabled: !controlPlane });
  return !controlPlane && data?.mcp_stdio_enabled !== false;
};

export const TransportSelectItems: FC<{ stdioEnabled: boolean }> = ({ stdioEnabled }) => {
  const { t } = useTranslation();
  const managesGateway = useCanEdit("proxy_admin");
  return (
    <>
      {TRANSPORT_ITEMS.map((item) => {
        const stdioOff = item.value === TRANSPORT.STDIO && !stdioEnabled;
        const disabled = stdioOff || (!managesGateway && PROXY_ADMIN_TRANSPORTS.has(item.value));
        return (
          <SelectItem key={item.value} value={item.value} disabled={disabled}>
            {t(item.label)}
            {stdioOff && <SimpleTooltip content={t(STDIO_DISABLED_MESSAGE_KEY)} className="pointer-events-auto" />}
          </SelectItem>
        );
      })}
    </>
  );
};

export const StdioDisabledBanner: FC = () => {
  const { t } = useTranslation();
  return (
    <Alert variant="warning" className="mb-4 rounded-lg">
      <TriangleAlert />
      <AlertTitle>{t("mcpServers.stdioAvailability.banner.title")}</AlertTitle>
      <AlertDescription>
        {t("mcpServers.stdioAvailability.banner.description", { disabledMessage: t(STDIO_DISABLED_MESSAGE_KEY) })}
      </AlertDescription>
    </Alert>
  );
};
