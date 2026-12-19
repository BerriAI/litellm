import React from "react";
import { useTranslation } from "react-i18next";
import { buttonVariants } from "@/components/ui/button";
import { Dialog, DialogContent, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import type { CreatedGitHubApp } from "./github";

/** A GitHub App reaches no repository until its owner installs it. */
export const GitHubInstallDialog: React.FC<{ app: CreatedGitHubApp; onClose: () => void }> = ({ app, onClose }) => {
  const { t } = useTranslation();
  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent className="sm:max-w-xl">
        <DialogHeader>
          <DialogTitle>{t("mcpServers.vendorClient.github.install")}</DialogTitle>
        </DialogHeader>
        <p className="text-sm text-muted-foreground">{t("mcpServers.vendorClient.github.installDescription")}</p>
        <a className={buttonVariants()} href={app.installUrl} target="_blank" rel="noreferrer">
          {t("mcpServers.vendorClient.github.install")}
        </a>
      </DialogContent>
    </Dialog>
  );
};
