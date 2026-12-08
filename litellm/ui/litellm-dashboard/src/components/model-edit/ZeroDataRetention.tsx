import { useQuery } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";

import { apiClient, proxyBaseUrl } from "@/components/networking";
import { Badge } from "@/components/ui/badge";
import { Switch } from "@/components/ui/switch";

function useGatewayZdr() {
  return useQuery({
    queryKey: ["gateway-zdr", proxyBaseUrl],
    queryFn: async () => {
      const settings = await apiClient.get<{ enabled: boolean }>("/zdr/status");
      return settings.enabled;
    },
  });
}

export function ZeroDataRetentionBadge({ enabled }: { enabled: boolean }) {
  const { data } = useGatewayZdr();
  const { t } = useTranslation();
  return enabled || data === true ? <Badge variant="outline">{t("zeroDataRetention.badge")}</Badge> : null;
}

export function ZeroDataRetentionSwitch({
  id,
  checked,
  onChange,
  onBlur,
}: {
  id: string;
  checked: boolean;
  onChange: (checked: boolean) => void;
  onBlur?: () => void;
}) {
  const { data: inherited } = useGatewayZdr();
  const { t } = useTranslation();
  return (
    <div className="flex flex-col gap-2">
      <div className="flex items-center gap-2">
        <Switch
          id={id}
          checked={Boolean(inherited || checked)}
          disabled={inherited}
          onCheckedChange={onChange}
          onBlur={onBlur}
        />
        {inherited && <span className="text-sm text-muted-foreground">{t("zeroDataRetention.inherited")}</span>}
      </div>
      {inherited && (
        <label className="flex items-center gap-2 text-sm">
          <input type="checkbox" checked={checked} onChange={(event) => onChange(event.target.checked)} />
          {t("zeroDataRetention.attest")}
        </label>
      )}
    </div>
  );
}
