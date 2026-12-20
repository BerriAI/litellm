"use client";

import { Settings2 } from "lucide-react";
import { useTranslation } from "react-i18next";

import { productNames } from "@/i18n/untranslated/productNames";
import { useQuery } from "@tanstack/react-query";
import { backgroundFetchClient } from "@/lib/http/api";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog";

const memorySettingsQuery = {
  queryKey: ["memory", "settings"],
  queryFn: async () => (await backgroundFetchClient.GET("/memory/settings")).data ?? null,
  retry: false,
  gcTime: 0,
};

export function MemorySettings() {
  const { t } = useTranslation();
  const { data: settings } = useQuery(memorySettingsQuery);
  if (!settings) return null;
  if (!settings.enabled) {
    return (
      <aside className="rounded-md border bg-muted/30 px-4 py-3 text-sm">
        <p className="font-medium">{t("memory.settings.beta")}</p>
        <p className="mt-1 text-muted-foreground">
          {t("memory.settings.enable")}{" "}
          <a
            className="underline"
            href="https://github.com/BerriAI/litellm/discussions/new?category=ideas&title=Feedback+on+beta+memory+features"
            target="_blank"
            rel="noreferrer"
          >
            {t("memory.settings.feedback")}
          </a>
        </p>
      </aside>
    );
  }
  const { embedding_model: model, s3_vector_index: index } = settings;
  return (
    <Dialog>
      <DialogTrigger render={<Button variant="outline" />}>
        <Settings2 aria-hidden="true" />
        {t("memory.settings.title")}
      </DialogTrigger>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>{t("memory.settings.title")}</DialogTitle>
          <DialogDescription>{t("memory.settings.demo")}</DialogDescription>
        </DialogHeader>
        <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-3 text-sm">
          <dt className="text-muted-foreground">{t("memory.settings.facts")}</dt>
          <dd>{productNames.postgreSQL}</dd>
          <dt className="text-muted-foreground">{t("memory.settings.search")}</dt>
          <dd>{model ? t("memory.settings.semantic") : t("memory.settings.keyword")}</dd>
          {model && (
            <>
              <dt className="text-muted-foreground">{t("memory.settings.model")}</dt>
              <dd className="break-all font-mono">{model}</dd>
            </>
          )}
          {(model || index) && (
            <>
              <dt className="text-muted-foreground">{t("memory.settings.vectors")}</dt>
              <dd className="break-all">
                {index ? (
                  <code>
                    {productNames.s3Vectors} · {index}
                  </code>
                ) : (
                  productNames.postgreSQL
                )}
              </dd>
            </>
          )}
        </dl>
        {!model && <p className="text-sm">{index ? t("memory.settings.incomplete") : t("memory.settings.default")}</p>}
        {!model && <p className="text-sm text-muted-foreground">{t("memory.settings.guidance")}</p>}
      </DialogContent>
    </Dialog>
  );
}
