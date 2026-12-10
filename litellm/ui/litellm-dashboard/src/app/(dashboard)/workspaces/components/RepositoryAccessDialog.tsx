"use client";

import { useState } from "react";
import { useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import type { GitCredential, WorkspacesService } from "@/lib/http/workspacesService";
import { productNames } from "@/i18n/untranslated/productNames";

const GITHUB_HOST = "github.com";

interface RepositoryAccessDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  credentials: readonly GitCredential[];
  githubEnabled: boolean;
  service: WorkspacesService;
  saving: boolean;
  onSave: (input: { host: string; token: string }) => Promise<unknown>;
  onRemove: (host: string) => void;
  onConnected: () => void;
}

export function RepositoryAccessDialog({
  open,
  onOpenChange,
  credentials,
  githubEnabled,
  service,
  saving,
  onSave,
  onRemove,
  onConnected,
}: RepositoryAccessDialogProps) {
  const { t } = useTranslation();
  const [host, setHost] = useState(GITHUB_HOST);
  const [token, setToken] = useState("");
  const [failed, setFailed] = useState(false);
  const [device, setDevice] = useState<{ code: string; url: string } | null>(null);

  const save = async (event: React.FormEvent) => {
    event.preventDefault();
    setFailed(false);
    try {
      await onSave({ host, token });
      setToken("");
    } catch {
      setFailed(true);
    }
  };

  const connectGithub = async () => {
    setFailed(false);
    try {
      const flow = await service.githubStart();
      setDevice({ code: flow.user_code, url: flow.verification_uri });
      const deadline = Date.now() + flow.expires_in * 1000;
      const poll = async () => {
        const result = await service.githubPoll(flow.device_code);
        if (result.status === "connected") {
          setDevice(null);
          onConnected();
        } else if (result.status === "pending" && Date.now() < deadline) {
          setTimeout(() => void poll().catch(() => setFailed(true)), (flow.interval + 1) * 1000);
        } else {
          setDevice(null);
          setFailed(true);
        }
      };
      await poll();
    } catch {
      setDevice(null);
      setFailed(true);
    }
  };

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-h-[calc(100dvh-2rem)] overflow-y-auto sm:max-w-lg">
        <DialogHeader>
          <DialogTitle>{t("workspaces.repositories.title")}</DialogTitle>
          <DialogDescription>{t("workspaces.repositories.body")}</DialogDescription>
        </DialogHeader>
        {credentials.length > 0 && (
          <ul className="flex flex-col gap-2" aria-label={t("workspaces.repositories.connected")}>
            {credentials.map((credential) => (
              <li
                key={credential.host}
                className="flex items-center justify-between rounded-md border border-border px-3 py-2 text-sm"
              >
                <span className="font-medium">{credential.host}</span>
                <Button
                  variant="ghost"
                  size="sm"
                  aria-label={t("workspaces.repositories.removeHost", { host: credential.host })}
                  onClick={() => onRemove(credential.host)}
                >
                  {t("workspaces.repositories.remove")}
                </Button>
              </li>
            ))}
          </ul>
        )}
        {githubEnabled && (
          <div className="flex flex-col gap-2">
            <Button variant="outline" onClick={() => void connectGithub()} disabled={device !== null}>
              {t("workspaces.repositories.connectGithub", { github: productNames.github })}
            </Button>
            {device && (
              <p role="status" className="text-sm leading-6">
                {t("workspaces.repositories.deviceCode", { code: device.code })}{" "}
                <a className="underline underline-offset-4" href={device.url} target="_blank" rel="noreferrer">
                  {device.url}
                </a>
              </p>
            )}
          </div>
        )}
        <form className="flex flex-col gap-3" onSubmit={(event) => void save(event)}>
          <label className="flex flex-col gap-1 text-sm font-medium">
            {t("workspaces.repositories.host")}
            <Input value={host} onChange={(event) => setHost(event.target.value)} autoComplete="off" />
          </label>
          <label className="flex flex-col gap-1 text-sm font-medium">
            {t("workspaces.repositories.token")}
            <Input
              type="password"
              value={token}
              onChange={(event) => setToken(event.target.value)}
              autoComplete="off"
            />
          </label>
          {failed && (
            <p role="alert" className="text-sm text-destructive">
              {t("workspaces.repositories.failed")}
            </p>
          )}
          <Button type="submit" disabled={saving || !host.trim() || !token.trim()} className="self-start">
            {t("workspaces.repositories.save")}
          </Button>
        </form>
      </DialogContent>
    </Dialog>
  );
}
