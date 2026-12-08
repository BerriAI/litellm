"use client";

import Link from "next/link";
import { useTranslation } from "react-i18next";
import { $api } from "@/lib/http/api";
import { uiHref } from "@/utils/uiHref";
import { productNames } from "@/i18n/untranslated/productNames";

export function useLensService(enabled = true) {
  return $api.useQuery("get", "/lens/service", undefined, { enabled, staleTime: 30_000 });
}

export function LensProductLink() {
  const { t } = useTranslation();
  const { data, isError } = useLensService();
  if (data?.connected)
    return (
      <Link className="px-2 text-sm font-medium hover:underline" href={uiHref("lens")}>
        {productNames.lens}
      </Link>
    );
  return (
    <div className="flex items-center gap-2 px-2 text-sm">
      <span aria-disabled="true" className="text-muted-foreground">
        {productNames.lens}
      </span>
      {(data || isError) && (
        <Link className="underline underline-offset-4" href={uiHref("lens-settings")}>
          {data?.configured === false ? t("lensCollection.setupLink") : t("lensCollection.connection")}
        </Link>
      )}
    </div>
  );
}
