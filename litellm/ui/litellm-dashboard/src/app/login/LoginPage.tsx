"use client";

import { useLogin } from "@/app/(dashboard)/hooks/login/useLogin";
import { useUIConfig } from "@/app/(dashboard)/hooks/uiConfig/useUIConfig";
import LoadingScreen from "@/components/common_components/LoadingScreen";
import {
  exchangeLoginCode,
  getProxyBaseUrl,
  getServingProxyBaseUrl,
  getRuntimeBackendBaseUrl,
  switchToWorkerUrl,
} from "@/components/networking";
import { Alert, AlertAction, AlertDescription, AlertTitle } from "@/components/shared/Alert";
import { PasswordInput } from "@/components/shared/PasswordInput";
import { Field, FieldGroup, FieldLabel } from "@/components/ui/field";
import { FormField } from "@/components/shared/form/FormField";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Checkbox } from "@/components/ui/checkbox";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from "@/components/ui/tooltip";
import { UiLoadingSpinner } from "@/components/ui/ui-loading-spinner";
import { useZodForm } from "@/lib/forms/useZodForm";
import { clearTokenCookies, getCookieFromDocument } from "@/utils/cookieUtils";
import { isJwtExpired } from "@/utils/jwtUtils";
import { consumeReturnUrl, getLoginUrl, getReturnUrl, isValidReturnUrl } from "@/utils/returnUrlUtils";
import { navigateToUiPage } from "@/utils/uiNavigation";
import { CircleAlert, Info, TriangleAlert, X } from "lucide-react";
import { useEffect, useId, useState } from "react";
import { Trans, useTranslation } from "react-i18next";
import { z } from "zod";
import { useWorker } from "@/hooks/useWorker";
import i18n from "@/i18n/i18n";
import { uiHref } from "@/utils/uiHref";
import { productNames } from "@/i18n/untranslated/productNames";
import { cn } from "@/lib/cva.config";

const loginSchema = z.object({
  username: z.string().min(1, { error: () => i18n.t("login.schema.usernameRequired") }),
  password: z.string().min(1, { error: () => i18n.t("login.schema.passwordRequired") }),
});

type LoginFormValues = z.infer<typeof loginSchema>;

function LoginLogoImage({ sources, dark }: { sources: string[]; dark: boolean }) {
  const [failed, setFailed] = useState<string[]>([]);
  const src = sources.find((source) => !failed.includes(source)) ?? sources[sources.length - 1];
  return (
    <img
      src={src}
      alt={productNames.liteLLM}
      onError={() => setFailed((urls) => (urls.includes(src) ? urls : [...urls, src]))}
      className={cn("h-10 w-auto max-w-full object-contain", dark ? "hidden dark:block" : "dark:hidden")}
    />
  );
}

export function LoginLogo({ proxyBaseUrl }: { proxyBaseUrl?: string }) {
  const bundled = uiHref("assets/logos/litellm_logo.png");
  const bundledDark = uiHref("assets/logos/litellm_logo_dark.png");
  const served = proxyBaseUrl !== undefined;
  return (
    <div className="flex justify-center">
      <LoginLogoImage sources={served ? [`${proxyBaseUrl}/get_image`, bundled] : [bundled]} dark={false} />
      <LoginLogoImage sources={served ? [`${proxyBaseUrl}/get_image?theme=dark`, bundledDark] : [bundledDark]} dark />
    </div>
  );
}

function SsoEnabledNotice() {
  const { t } = useTranslation();
  const [dismissed, setDismissed] = useState(false);

  if (dismissed) {
    return null;
  }

  return (
    <Alert variant="info" className="mt-4">
      <Info />
      <AlertTitle>
        <Trans
          i18nKey="login.ssoNotice.title"
          components={{
            setting: (
              <code className="bg-muted px-1 py-0.5 rounded-sm text-xs">AUTO_REDIRECT_UI_LOGIN_TO_SSO=true</code>
            ),
          }}
        />
      </AlertTitle>
      <AlertAction>
        <Button
          variant="ghost"
          size="icon-sm"
          aria-label={t("login.ssoNotice.close")}
          onClick={() => setDismissed(true)}
        >
          <X className="size-4" />
        </Button>
      </AlertAction>
    </Alert>
  );
}

function shouldShowOssTelemetryPrompt(
  uiConfig: { oss_telemetry_consent_prompt?: boolean } | undefined,
  selectedWorkerId: string | null,
): boolean {
  return Boolean(uiConfig?.oss_telemetry_consent_prompt) && !selectedWorkerId;
}

function buildLoginPayload(values: LoginFormValues, selectedWorker: boolean, ossTelemetryOptIn: boolean | undefined) {
  return {
    username: values.username,
    password: values.password,
    useV3: selectedWorker,
    ...(ossTelemetryOptIn !== undefined ? { ossTelemetryOptIn } : {}),
  };
}

function OssTelemetryConsentCheckbox({
  visible,
  checked,
  disabled,
  onCheckedChange,
}: {
  visible: boolean;
  checked: boolean;
  disabled: boolean;
  onCheckedChange: (checked: boolean) => void;
}) {
  const { t } = useTranslation();
  const id = useId();
  if (!visible) {
    return null;
  }
  return (
    <div className="flex items-start gap-2.5 rounded-md border border-border/60 bg-muted/40 p-3">
      <Checkbox
        id={id}
        checked={checked}
        disabled={disabled}
        onCheckedChange={(next) => onCheckedChange(Boolean(next))}
        className="mt-0.5"
      />
      <div className="space-y-0.5 text-xs leading-relaxed">
        <label htmlFor={id} className="cursor-pointer font-medium text-foreground">
          {t("login.form.ossTelemetryConsent.label")}
        </label>
        <p className="text-muted-foreground">
          <Trans
            i18nKey="login.form.ossTelemetryConsent.description"
            components={{
              docs: (
                <a
                  href="https://docs.litellm.ai/docs/proxy/telemetry"
                  target="_blank"
                  rel="noopener noreferrer"
                  className="underline hover:text-foreground"
                />
              ),
            }}
          />
        </p>
      </div>
    </div>
  );
}

function LoginPageContent() {
  const { t } = useTranslation();
  const [isLoading, setIsLoading] = useState(true);
  const { data: uiConfig, isLoading: isConfigLoading } = useUIConfig();
  const loginMutation = useLogin();
  const { workers, selectWorker } = useWorker();
  const [selectedWorkerId, setSelectedWorkerId] = useState<string | null>(null);
  const [ossTelemetryOptIn, setOssTelemetryOptIn] = useState(true);
  const workerFieldId = useId();
  const form = useZodForm(loginSchema, { defaultValues: { username: "", password: "" } });

  // Pre-select worker from URL param (e.g. /ui/login?worker=team-b)
  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const workerParam = params.get("worker");
    if (workerParam) {
      setSelectedWorkerId(workerParam);
    }
  }, []);

  useEffect(() => {
    if (isConfigLoading) {
      return;
    }

    // Check if admin UI is disabled
    if (uiConfig && uiConfig.admin_ui_disabled) {
      setIsLoading(false);
      return;
    }

    // Cross-origin SSO: worker redirected back with a single-use code.
    // Exchange it for the JWT via the worker's /v3/login/exchange endpoint.
    const params = new URLSearchParams(window.location.search);
    const rawSsoCode = params.get("code");
    // Validate the SSO code is a plausible OAuth authorization code (alphanumeric
    // plus common URL-safe chars) so that arbitrary user input cannot trigger the
    // exchange endpoint.
    const ssoCode = rawSsoCode && /^[a-zA-Z0-9._~+/=-]+$/.test(rawSsoCode) ? rawSsoCode : null;
    if (ssoCode) {
      const rawWorkerUrl = localStorage.getItem("litellm_worker_url");
      // Validate the stored worker URL: only allow http(s) URLs.
      const workerUrl = rawWorkerUrl && /^https?:\/\/.+/.test(rawWorkerUrl) ? rawWorkerUrl : null;
      exchangeLoginCode(ssoCode, workerUrl).then(() => {
        params.delete("code");
        const cleanSearch = params.toString();
        window.history.replaceState(null, "", window.location.pathname + (cleanSearch ? `?${cleanSearch}` : ""));
        window.location.replace("/ui/?login=success");
      });
      return;
    }

    // If switching workers on a control plane, clear the old token and show login
    const switchingWorker = params.has("worker");
    if (switchingWorker && uiConfig?.is_control_plane) {
      clearTokenCookies();
      setIsLoading(false);
      return;
    }

    const rawToken = getCookieFromDocument("token");
    if (rawToken && !isJwtExpired(rawToken)) {
      // User already logged in - redirect to return URL or default
      navigateToUiPage(consumeReturnUrl(getRuntimeBackendBaseUrl()) ?? "/ui", true);
      return;
    }

    if (uiConfig && uiConfig.auto_redirect_to_sso) {
      // For SSO, pass the return URL to the SSO endpoint
      const returnUrl = getReturnUrl();
      let ssoUrl = `${getProxyBaseUrl()}/sso/key/generate`;
      if (returnUrl && isValidReturnUrl(returnUrl)) {
        ssoUrl += `?redirect_to=${encodeURIComponent(returnUrl)}`;
      }
      window.location.assign(ssoUrl);
      return;
    }

    setIsLoading(false);
  }, [isConfigLoading, uiConfig]);

  const showOssTelemetryPrompt = shouldShowOssTelemetryPrompt(uiConfig, selectedWorkerId);

  const handleSubmit = (values: LoginFormValues) => {
    // If a worker is selected, point proxyBaseUrl at it before login
    const selectedWorker = workers.find((w) => w.worker_id === selectedWorkerId);
    if (selectedWorker) {
      switchToWorkerUrl(selectedWorker.url);
    }

    const loginPayload = buildLoginPayload(
      values,
      !!selectedWorker,
      showOssTelemetryPrompt ? ossTelemetryOptIn : undefined,
    );

    loginMutation.mutate(loginPayload, {
      onSuccess: (data) => {
        // Update the worker context with the selected worker
        if (selectedWorker) {
          selectWorker(selectedWorker.worker_id);
          // Stay on the CP's UI — proxyBaseUrl already points at the worker
          navigateToUiPage("/ui/?login=success");
        } else {
          // Normal (non-control-plane) login — follow the server's redirect
          navigateToUiPage(consumeReturnUrl(getRuntimeBackendBaseUrl()) ?? data.redirect_url);
        }
      },
      onError: () => {
        // Reset proxyBaseUrl on login failure
        if (selectedWorker) {
          switchToWorkerUrl(null);
        }
      },
    });
  };

  const error = loginMutation.error instanceof Error ? loginMutation.error.message : null;
  const isLoginLoading = loginMutation.isPending;

  if (isConfigLoading || isLoading) {
    return <LoadingScreen />;
  }

  // Show disabled message if admin UI is disabled
  if (uiConfig && uiConfig.admin_ui_disabled) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-muted">
        <Card className="w-full max-w-lg shadow-md">
          <CardContent>
            <div className="flex w-full flex-col gap-4">
              <LoginLogo proxyBaseUrl={getServingProxyBaseUrl()} />

              <Alert variant="warning">
                <TriangleAlert />
                <AlertTitle>{t("login.adminDisabled.title")}</AlertTitle>
                <AlertDescription>
                  <p className="text-sm">{t("login.adminDisabled.description")}</p>
                  <p className="mt-2 text-sm">
                    <code className="bg-muted px-1 py-0.5 rounded-sm text-xs">DISABLE_ADMIN_UI=False</code>
                  </p>
                </AlertDescription>
              </Alert>
            </div>
          </CardContent>
        </Card>
      </div>
    );
  }

  return (
    <div className="min-h-screen flex items-center justify-center bg-muted">
      <Card className="w-full max-w-lg shadow-md">
        <CardContent>
          <TooltipProvider>
            <div className="flex w-full flex-col gap-4">
              <LoginLogo proxyBaseUrl={getServingProxyBaseUrl()} />

              <div className="text-center">
                <h3 className="text-2xl font-semibold text-foreground">{t("login.form.title")}</h3>
                <p className="text-sm text-muted-foreground">{t("login.form.subtitle")}</p>
              </div>

              {!uiConfig?.hide_default_credentials_hint && (
                <Alert variant="info">
                  <Info />
                  <AlertTitle>{t("login.form.defaultCredentials.title")}</AlertTitle>
                  <AlertDescription>
                    <p className="text-sm">
                      <Trans
                        i18nKey="login.form.defaultCredentials.body"
                        components={{
                          username: <code className="bg-muted px-1 py-0.5 rounded-sm text-xs">admin</code>,
                          masterkey: <code className="bg-muted px-1 py-0.5 rounded-sm text-xs">MASTER_KEY</code>,
                        }}
                      />
                    </p>
                    <p className="mt-2 text-sm">
                      <Trans
                        i18nKey="login.form.defaultCredentials.help"
                        components={{
                          docs: (
                            <a href="https://docs.litellm.ai/docs/proxy/ui" target="_blank" rel="noopener noreferrer" />
                          ),
                        }}
                      />
                    </p>
                  </AlertDescription>
                </Alert>
              )}

              {error && (
                <Alert variant="error">
                  <CircleAlert />
                  <AlertTitle>{error}</AlertTitle>
                </Alert>
              )}

              <form onSubmit={form.handleSubmit(handleSubmit)}>
                <FieldGroup>
                  {uiConfig?.is_control_plane && workers.length > 0 && (
                    <Field>
                      <FieldLabel htmlFor={workerFieldId}>{t("login.form.worker.label")}</FieldLabel>
                      <Select
                        items={workers.map((worker) => ({ label: worker.name, value: worker.worker_id }))}
                        value={selectedWorkerId}
                        onValueChange={(value: string | null) => setSelectedWorkerId(value)}
                      >
                        <SelectTrigger id={workerFieldId} className="h-10 w-full">
                          <SelectValue placeholder={t("login.form.worker.placeholder")} />
                        </SelectTrigger>
                        <SelectContent>
                          {workers.map((worker) => (
                            <SelectItem key={worker.worker_id} value={worker.worker_id}>
                              {worker.name}
                            </SelectItem>
                          ))}
                        </SelectContent>
                      </Select>
                    </Field>
                  )}

                  <FormField control={form.control} name="username" label={t("login.form.username.label")}>
                    {({ ref, ...field }) => (
                      <Input
                        {...field}
                        ref={ref}
                        placeholder={t("login.form.username.placeholder")}
                        autoComplete="username"
                        disabled={isLoginLoading}
                        className="h-10 rounded-md"
                      />
                    )}
                  </FormField>

                  <FormField control={form.control} name="password" label={t("login.form.password.label")}>
                    {({ ref, ...field }) => (
                      <PasswordInput
                        {...field}
                        ref={ref}
                        placeholder={t("login.form.password.placeholder")}
                        autoComplete="current-password"
                        disabled={isLoginLoading}
                        groupClassName="h-10"
                      />
                    )}
                  </FormField>

                  <OssTelemetryConsentCheckbox
                    visible={showOssTelemetryPrompt}
                    checked={ossTelemetryOptIn}
                    disabled={isLoginLoading}
                    onCheckedChange={setOssTelemetryOptIn}
                  />

                  <Button type="submit" size="lg" disabled={isLoginLoading} className="w-full">
                    {isLoginLoading && (
                      <UiLoadingSpinner className="size-4" role="img" aria-label={t("login.form.loading")} />
                    )}
                    {isLoginLoading ? t("login.form.submitting") : t("login.form.submit")}
                  </Button>

                  {!uiConfig?.sso_configured ? (
                    <Tooltip>
                      <TooltipTrigger render={<span className="block w-full" />}>
                        <Button type="button" variant="outline" size="lg" disabled className="w-full">
                          {t("login.form.sso")}
                        </Button>
                      </TooltipTrigger>
                      <TooltipContent>{t("login.form.ssoUnavailable")}</TooltipContent>
                    </Tooltip>
                  ) : (
                    <Button
                      type="button"
                      variant="outline"
                      size="lg"
                      disabled={isLoginLoading || (!!selectedWorkerId && workers.length === 0)}
                      onClick={() => {
                        const selectedWorker = workers.find((w) => w.worker_id === selectedWorkerId);
                        if (selectedWorker) {
                          // Store worker selection so useWorker hook restores it after redirect
                          localStorage.setItem("litellm_selected_worker_id", selectedWorkerId!);
                          switchToWorkerUrl(selectedWorker.url);
                        }
                        // SSO on the worker (or this instance if no worker), always
                        // include return_to so the callback redirects back here
                        const ssoBase = selectedWorker?.url ?? getProxyBaseUrl();
                        const returnTo = encodeURIComponent(getLoginUrl(window.location.origin));
                        window.location.assign(`${ssoBase}/sso/key/generate?return_to=${returnTo}`);
                      }}
                      className="w-full"
                    >
                      {t("login.form.sso")}
                    </Button>
                  )}
                </FieldGroup>
              </form>
            </div>
            {uiConfig?.sso_configured && <SsoEnabledNotice />}
          </TooltipProvider>
        </CardContent>
      </Card>
    </div>
  );
}

export default function LoginPage() {
  return <LoginPageContent />;
}
