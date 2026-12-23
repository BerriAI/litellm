"use client";

import { Download } from "lucide-react";
import { useState } from "react";
import { useTranslation } from "react-i18next";

import CopyButton from "@/components/shared/CopyButton";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { ROLLOUT } from "./mockData";

type SignIn = "sso" | "key";

function SettingRow({ label, hint, children }: { label: string; hint: string; children: React.ReactNode }) {
  return (
    <div className="flex flex-wrap items-center justify-between gap-x-6 gap-y-2 py-4 first:pt-0 last:pb-0">
      <div className="min-w-0 flex-1 basis-48">
        <p className="text-sm font-medium text-foreground">{label}</p>
        <p className="mt-0.5 text-sm text-muted-foreground">{hint}</p>
      </div>
      <div className="max-w-full">{children}</div>
    </div>
  );
}

export default function RolloutTab() {
  const { t } = useTranslation();
  const [gatewayUrl, setGatewayUrl] = useState(ROLLOUT.gatewayUrl);
  const [signIn, setSignIn] = useState<SignIn>("sso");
  const [lockConnection, setLockConnection] = useState(true);
  const [hideModels, setHideModels] = useState(true);
  const [connectSeat, setConnectSeat] = useState(true);

  const settings = {
    "litellm.gatewayUrl": gatewayUrl,
    "litellm.signIn": signIn,
    "litellm.lockConnection": lockConnection,
    "litellm.hideModelsOutsideGateway": hideModels,
    "litellm.connectCopilotSeat": connectSeat,
  };
  const policy = JSON.stringify(settings, null, 2);

  return (
    <div className="grid items-start gap-6 *:min-w-0 lg:grid-cols-2">
      <Card>
        <CardHeader>
          <CardTitle>{t("vscodeCopilot.rollout.settingsTitle")}</CardTitle>
          <CardDescription>{t("vscodeCopilot.rollout.settingsDescription")}</CardDescription>
        </CardHeader>
        <CardContent className="divide-y divide-border">
          <SettingRow label={t("vscodeCopilot.rollout.gatewayUrl")} hint={t("vscodeCopilot.rollout.gatewayUrlHint")}>
            <Input
              aria-label={t("vscodeCopilot.rollout.gatewayUrl")}
              className="w-64 max-w-full font-mono text-xs"
              value={gatewayUrl}
              onChange={(event) => setGatewayUrl(event.target.value)}
            />
          </SettingRow>
          <SettingRow
            label={t("vscodeCopilot.rollout.signIn")}
            hint={t(signIn === "sso" ? "vscodeCopilot.rollout.signInHint" : "vscodeCopilot.rollout.signInKeyHint")}
          >
            <Select
              items={[
                { value: "sso", label: t("vscodeCopilot.rollout.signInSso") },
                { value: "key", label: t("vscodeCopilot.rollout.signInKey") },
              ]}
              value={signIn}
              onValueChange={(value) => setSignIn(value === "key" ? "key" : "sso")}
            >
              <SelectTrigger aria-label={t("vscodeCopilot.rollout.signIn")} className="w-40">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="sso">{t("vscodeCopilot.rollout.signInSso")}</SelectItem>
                <SelectItem value="key">{t("vscodeCopilot.rollout.signInKey")}</SelectItem>
              </SelectContent>
            </Select>
          </SettingRow>
          <SettingRow
            label={t("vscodeCopilot.rollout.lockConnection")}
            hint={t("vscodeCopilot.rollout.lockConnectionHint")}
          >
            <Switch
              aria-label={t("vscodeCopilot.rollout.lockConnection")}
              checked={lockConnection}
              onCheckedChange={setLockConnection}
            />
          </SettingRow>
          <SettingRow label={t("vscodeCopilot.rollout.hideModels")} hint={t("vscodeCopilot.rollout.hideModelsHint")}>
            <Switch
              aria-label={t("vscodeCopilot.rollout.hideModels")}
              checked={hideModels}
              onCheckedChange={setHideModels}
            />
          </SettingRow>
          <SettingRow
            label={t("vscodeCopilot.rollout.connectSeat")}
            hint={t("vscodeCopilot.rollout.connectSeatHint", { count: ROLLOUT.copilotSeatModels })}
          >
            <Switch
              aria-label={t("vscodeCopilot.rollout.connectSeat")}
              checked={connectSeat}
              onCheckedChange={setConnectSeat}
            />
          </SettingRow>
        </CardContent>
      </Card>
      <Card>
        <CardHeader>
          <CardTitle>{t("vscodeCopilot.rollout.policyTitle")}</CardTitle>
          <CardDescription>
            {t("vscodeCopilot.rollout.policyDescription", { count: ROLLOUT.developersInScope })}
          </CardDescription>
        </CardHeader>
        <CardContent className="flex flex-col gap-4">
          <pre className="overflow-x-auto whitespace-pre-wrap break-all rounded-lg bg-muted p-4 font-mono text-xs leading-relaxed text-foreground">
            {policy}
          </pre>
          <div className="flex flex-wrap items-center gap-2">
            <CopyButton
              value={policy}
              variant="action"
              label={t("vscodeCopilot.rollout.copy")}
              copiedLabel={t("vscodeCopilot.rollout.copied")}
              className="h-8 px-3 text-sm text-foreground"
            />
            <Button variant="outline" size="sm">
              <Download />
              {t("vscodeCopilot.rollout.downloadMobileconfig")}
            </Button>
            <Button variant="outline" size="sm">
              <Download />
              {t("vscodeCopilot.rollout.downloadAdmx")}
            </Button>
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
