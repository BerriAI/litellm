"use client";

import { useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import { useWorkspacesEntry, WorkspaceEmbed } from "@/components/workspaces/WorkspaceEmbed";
import { codeSamples } from "@/i18n/untranslated/codeSamples";
import { productNames } from "@/i18n/untranslated/productNames";
import { isWorkspacesUnconfigured } from "@/lib/http/workspacesService";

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

export default function WorkspacesView() {
  const { t } = useTranslation();
  const entry = useWorkspacesEntry("app");

  if (entry.isPending)
    return (
      <p role="status" className="p-8 text-sm text-muted-foreground">
        {t("workspaces.loading")}
      </p>
    );

  if (isWorkspacesUnconfigured(entry.error))
    return (
      <Notice title={productNames.liteLLMWorkspaces}>
        <p>{t("workspaces.unconfigured.body")}</p>
        <p>
          {t("workspaces.unconfigured.setup")} <code>{codeSamples.workspacesUrlEnv}</code>{" "}
          <code>{codeSamples.workspacesSigningKeyEnv}</code>
        </p>
        <p className="text-xs">{t("workspaces.disclaimer")}</p>
      </Notice>
    );

  if (entry.isError)
    return (
      <Notice title={t("workspaces.unreachable.title")}>
        <p role="alert">{t("workspaces.unreachable.body")}</p>
        <Button variant="outline" className="self-start" onClick={() => void entry.refetch()}>
          {t("workspaces.retry")}
        </Button>
      </Notice>
    );

  return (
    <div className="flex h-full min-h-0 flex-col">
      <WorkspaceEmbed src={entry.data} title={productNames.liteLLMWorkspaces} className="min-h-0 w-full flex-1 border-0" />
    </div>
  );
}
