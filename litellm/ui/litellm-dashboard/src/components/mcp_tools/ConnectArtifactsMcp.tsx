"use client";

import { Plug } from "lucide-react";
import { useTranslation } from "react-i18next";

import { getGatewayBaseUrl } from "@/components/networking";
import CopyButton from "@/components/shared/CopyButton";
import { $api } from "@/lib/http/api";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog";

export function ConnectArtifactsMcp() {
  const { t } = useTranslation();
  const config = $api.useQuery("get", "/.well-known/litellm-ui-config");
  if (!config.data?.artifacts_enabled) return null;
  const url = `${getGatewayBaseUrl().replace(/\/+$/, "")}/mcp?tools=artifacts`;

  return (
    <Dialog>
      <DialogTrigger render={<Button variant="outline" />}>
        <Plug />
        {t("artifacts.view.connect.title")}
      </DialogTrigger>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>{t("artifacts.view.connect.title")}</DialogTitle>
          <DialogDescription>{t("artifacts.view.connect.instructions")}</DialogDescription>
        </DialogHeader>
        <div>
          <div className="mb-1 text-sm font-medium">{t("artifacts.view.connect.serverUrl")}</div>
          <div className="flex items-center justify-between gap-2 rounded-md border bg-muted px-3 py-2">
            <code className="min-w-0 break-all text-sm">{url}</code>
            <CopyButton value={url} label={t("artifacts.view.connect.copy")} />
          </div>
        </div>
        <ul className="list-inside list-disc text-sm">
          {["litellm_publish_artifact", "litellm_list_artifacts", "litellm_delete_artifact"].map((tool) => (
            <li key={tool}>
              <code>{tool}</code>
            </li>
          ))}
        </ul>
        <p className="text-sm text-muted-foreground">{t("artifacts.view.connect.firstArtifact")}</p>
      </DialogContent>
    </Dialog>
  );
}
