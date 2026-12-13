"use client";

import { useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import { useFactoryEntry, FactoryEmbed } from "@/components/factory/FactoryEmbed";
import { codeSamples } from "@/i18n/untranslated/codeSamples";
import { productNames } from "@/i18n/untranslated/productNames";
import { isFactoryUnconfigured } from "@/lib/http/factoryService";

function Notice({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="flex flex-1 items-center justify-center px-6 py-16">
      <section className="w-full max-w-lg">
        <h1 className="text-2xl font-semibold tracking-tight sm:text-3xl">{title}</h1>
        <div className="mt-4 flex flex-col gap-4 text-sm leading-6 text-muted-foreground">{children}</div>
      </section>
    </div>
  );
}

export default function FactoryView() {
  const { t } = useTranslation();
  const entry = useFactoryEntry("app");

  if (entry.isPending)
    return (
      <p role="status" className="p-8 text-sm text-muted-foreground">
        {t("factory.loading")}
      </p>
    );

  if (isFactoryUnconfigured(entry.error))
    return (
      <Notice title={productNames.liteLLMFactory}>
        <p>{t("factory.unconfigured.body")}</p>
        <p>
          {t("factory.unconfigured.setup")} <code>{codeSamples.factoryUrlEnv}</code>{" "}
          <code>{codeSamples.factorySigningKeyEnv}</code>
        </p>
        <p className="text-xs">{t("factory.disclaimer")}</p>
      </Notice>
    );

  if (entry.isError)
    return (
      <Notice title={t("factory.unreachable.title")}>
        <p role="alert">{t("factory.unreachable.body")}</p>
        <Button variant="outline" className="self-start" onClick={() => void entry.refetch()}>
          {t("factory.retry")}
        </Button>
      </Notice>
    );

  return (
    <div className="flex h-full min-h-0 flex-col">
      <FactoryEmbed src={entry.data} title={productNames.liteLLMFactory} className="min-h-0 w-full flex-1 border-0" />
    </div>
  );
}
