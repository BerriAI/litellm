import { createSerializer, parseAsString } from "nuqs/server";
import Link from "next/link";
import { useTranslation } from "react-i18next";
import { useQueryClient } from "@tanstack/react-query";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import { Switch } from "@/components/ui/switch";
import { $api } from "@/lib/http/api";
import { toast } from "@/lib/toast";
import { isProxyAdminRole } from "@/utils/roles";
import { uiHref } from "@/utils/uiHref";
import { rulePath } from "./CollectionRules";
import { useLensScopeMode } from "./LensControls";

const scopeHref = createSerializer({ kind: parseAsString, id: parseAsString });
export function CollectionScopeLink({ kind, id }: { kind: "key" | "team"; id?: string | null }) {
  const { t } = useTranslation();
  const cache = useQueryClient();
  const { userRole, isViewOnly } = useAuthorized();
  const admin = isProxyAdminRole(userRole ?? "") && !isViewOnly;
  const mode = useLensScopeMode(admin);
  const safe = Boolean(id && (kind === "team" || /^[a-f0-9]{64}$/i.test(id)));
  const row = $api.useQuery(
    "get",
    rulePath,
    { params: { query: { kind, entity_id: safe ? id : undefined, rules_only: false } } },
    { enabled: admin && !!mode && safe },
  );
  const save = $api.useMutation("put", "/lens/collection/rules/{kind}/{entity_id}", {
    onError: (e) => toast.fromError(e),
    onSuccess: () => void cache.invalidateQueries({ queryKey: ["get", rulePath] }),
  });
  const rule = row.data?.[0];
  const change = (enabled: boolean | null) => {
    if (id) save.mutate({ params: { path: { kind, entity_id: id } }, body: { enabled } });
  };
  const explicitRule = rule != null && rule.setting !== null;
  return (
    <div className="max-w-xl space-y-3">
      {rule && (
        <div className="flex items-center justify-between gap-4">
          <div>
            <Label htmlFor="entity-lens-collection">{t("lensCollection.collectionTab")}</Label>
            <p className="mt-1 text-sm text-muted-foreground">{t(`lensCollection.reasons.${rule.effective.source}`)}</p>
          </div>
          <Switch
            id="entity-lens-collection"
            checked={rule.effective.enabled}
            disabled={mode !== "selected" || save.isPending || ["optedOut", "excluded"].includes(rule.effective.source)}
            onCheckedChange={change}
          />
        </div>
      )}
      <div className="flex items-center gap-3">
        {mode === "selected" && explicitRule && (
          <Button size="sm" variant="outline" disabled={save.isPending} onClick={() => change(null)}>
            {t("lensCollection.inheritRule")}
          </Button>
        )}
        <Link
          className="text-sm font-medium underline underline-offset-4"
          href={scopeHref(uiHref("lens-settings"), admin && safe ? { kind, id } : {})}
        >
          {t("lensCollection.manage")}
        </Link>
      </div>
    </div>
  );
}
