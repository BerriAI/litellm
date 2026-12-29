"use client";

import { useState } from "react";
import { useTranslation } from "react-i18next";
import { controlPlaneApi } from "@/lib/http/controlPlane";
import { useZodForm } from "@/lib/forms/useZodForm";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { mapControlPlaneLoginInput } from "./control-plane-login-form/mapper";
import { controlPlaneLoginSchema, defaultControlPlaneLoginValues } from "./control-plane-login-form/schema";
import { ErrorNotice } from "./ControlPlaneShared";
import { LoginLogo } from "@/app/login/LoginPage";

export function ControlPlaneLogin({
  prefix,
  expired,
  onLogin,
}: {
  prefix: string;
  expired: boolean;
  onLogin: (token: string) => void;
}) {
  const { t } = useTranslation();
  const [error, setError] = useState<unknown>();
  const form = useZodForm(controlPlaneLoginSchema, {
    defaultValues: defaultControlPlaneLoginValues,
  });
  const pending = form.formState.isSubmitting;

  const submit = form.handleSubmit(async (values) => {
    setError(undefined);
    const { username, password } = mapControlPlaneLoginInput(values);
    try {
      const response = await controlPlaneApi(prefix).login(username, password);
      onLogin(response.access_token);
    } catch (failure) {
      setError(failure);
    }
  });
  return (
    <main className="flex min-h-screen items-center justify-center bg-muted p-4">
      <Card className="w-full max-w-lg shadow-md">
        <CardContent className="flex flex-col gap-4">
          <LoginLogo />
          <div className="text-center">
            <h1 className="text-2xl font-semibold text-foreground">{t("controlPlane.controlPlaneLogin")}</h1>
          </div>
          <form className="grid gap-4" onSubmit={submit}>
            <label className="grid gap-1 text-sm font-medium">
              {t("login.form.username.label")}
              <Input {...form.register("username")} className="h-10" autoComplete="username" required />
            </label>
            <label className="grid gap-1 text-sm font-medium">
              {t("login.form.password.label")}
              <Input
                {...form.register("password")}
                type="password"
                className="h-10"
                autoComplete="current-password"
                required
              />
            </label>
            <ErrorNotice
              error={error ?? (expired ? new Error("Your control plane session expired. Sign in again.") : undefined)}
            />
            <Button type="submit" size="lg" disabled={pending}>
              {t(pending ? "controlPlane.signingIn" : "controlPlane.signIn")}
            </Button>
          </form>
        </CardContent>
      </Card>
    </main>
  );
}
