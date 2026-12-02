"use client";

import { useLogin } from "@/app/(dashboard)/hooks/login/useLogin";
import { useUIConfig } from "@/app/(dashboard)/hooks/uiConfig/useUIConfig";
import LoadingScreen from "@/components/common_components/LoadingScreen";
import {
  exchangeLoginCode,
  getProxyBaseUrl,
  getRuntimeBackendBaseUrl,
  type LiteLLMWellKnownUiConfig,
} from "@/components/networking";
import { Alert, AlertAction, AlertDescription, AlertTitle } from "@/components/shared/Alert";
import { PasswordInput } from "@/components/shared/PasswordInput";
import { Field, FieldGroup, FieldLabel } from "@/components/ui/field";
import { FormField } from "@/components/shared/form/FormField";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from "@/components/ui/tooltip";
import { UiLoadingSpinner } from "@/components/ui/ui-loading-spinner";
import { useZodForm } from "@/lib/forms/useZodForm";
import { toast } from "@/lib/toast";
import { clearTokenCookies, getCookieFromDocument } from "@/utils/cookieUtils";
import { isJwtExpired } from "@/utils/jwtUtils";
import { consumeReturnUrl, getLoginUrl, getReturnUrl, isValidReturnUrl } from "@/utils/returnUrlUtils";
import { navigateToUiPage } from "@/utils/uiNavigation";
import {
  getActiveWorkerToken,
  isSelectedWorker,
  isWorkerRouteInvalidated,
  readWorkerStorage,
  SELECTED_WORKER_KEY,
  WORKER_URL_KEY,
} from "@/utils/workerSessions";
import { CircleAlert, Info, TriangleAlert, X } from "lucide-react";
import { type MutableRefObject, useEffect, useId, useRef, useState } from "react";
import { Trans, useTranslation } from "react-i18next";
import { z } from "zod";
import { useWorker } from "@/hooks/useWorker";
import i18n from "@/i18n/i18n";
import { uiHref } from "@/utils/uiHref";
import { productNames } from "@/i18n/untranslated/productNames";

const loginSchema = z.object({
  username: z.string().min(1, { error: () => i18n.t("login.schema.usernameRequired") }),
  password: z.string().min(1, { error: () => i18n.t("login.schema.passwordRequired") }),
});

type LoginFormValues = z.infer<typeof loginSchema>;

function LoginLogo() {
  return (
    <div className="flex justify-center">
      <img
        src={uiHref("assets/logos/litellm_logo.png")}
        alt={productNames.liteLLM}
        className="h-10 w-auto dark:hidden"
      />
      <img
        src={uiHref("assets/logos/litellm_logo_dark.png")}
        alt={productNames.liteLLM}
        className="hidden h-10 w-auto dark:block"
      />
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

function hasUnresolvedWorkerSelection(selectedWorkerId: string | null, workers: { worker_id: string }[]): boolean {
  const hasWorkerBinding = Boolean(selectedWorkerId || readWorkerStorage(WORKER_URL_KEY));
  return hasWorkerBinding && !workers.some((w) => w.worker_id === selectedWorkerId);
}

function stripSsoCodeFromUrl(params: URLSearchParams): void {
  params.delete("code");
  const cleanSearch = params.toString();
  window.history.replaceState(null, "", window.location.pathname + (cleanSearch ? `?${cleanSearch}` : ""));
}

interface HandleSsoCallbackOptions {
  params: URLSearchParams;
  uiConfig: LiteLLMWellKnownUiConfig | undefined;
  disconnectFromWorker: () => void;
  stopLoading: () => void;
  exchangingSsoCodeRef: MutableRefObject<string | null>;
}

function handleSsoCallback({
  params,
  uiConfig,
  disconnectFromWorker,
  stopLoading,
  exchangingSsoCodeRef,
}: HandleSsoCallbackOptions): boolean {
  if (exchangingSsoCodeRef.current) {
    return true;
  }
  // Cross-origin SSO: worker redirected back with a single-use code.
  // Exchange it for the JWT via the worker's /v3/login/exchange endpoint.
  const rawSsoCode = params.get("code");
  // Validate the SSO code is a plausible OAuth authorization code (alphanumeric
  // plus common URL-safe chars) so that arbitrary user input cannot trigger the
  // exchange endpoint.
  const ssoCode = rawSsoCode && /^[a-zA-Z0-9._~+/=-]+$/.test(rawSsoCode) ? rawSsoCode : null;
  if (ssoCode) {
    const workerId = readWorkerStorage(SELECTED_WORKER_KEY);
    const workerUrl = readWorkerStorage(WORKER_URL_KEY);
    const hasWorkerContext = Boolean(workerId || workerUrl || params.has("worker"));
    const worker = workerId ? uiConfig?.workers?.find((entry) => entry.worker_id === workerId) : undefined;
    if (hasWorkerContext && !uiConfig?.is_control_plane) {
      toast.error(i18n.t("toast.titles.serviceUnavailable"));
      stopLoading();
      return true;
    }
    if (hasWorkerContext && (!worker || worker.url !== workerUrl)) {
      disconnectFromWorker();
      stripSsoCodeFromUrl(params);
      toast.error(i18n.t("toast.titles.serviceUnavailable"));
      stopLoading();
      return true;
    }
    exchangingSsoCodeRef.current = ssoCode;
    stripSsoCodeFromUrl(params);
    void exchangeLoginCode(ssoCode, worker?.url ?? null)
      .then(() => {
        if (worker && !isSelectedWorker(worker.worker_id, worker.url)) {
          exchangingSsoCodeRef.current = null;
          stopLoading();
          return;
        }
        window.location.replace("/ui/?login=success");
      })
      .catch(() => {
        exchangingSsoCodeRef.current = null;
        if (!worker || isSelectedWorker(worker.worker_id, worker.url)) disconnectFromWorker();
        stopLoading();
      });
    return true;
  }
  return false;
}

function LoginPageContent() {
  const { t } = useTranslation();
  const [isLoading, setIsLoading] = useState(true);
  const { data: uiConfig, isLoading: isConfigLoading } = useUIConfig();
  const loginMutation = useLogin();
  const { workers, selectWorker, disconnectFromWorker } = useWorker();
  const [selectedWorkerId, setSelectedWorkerId] = useState<string | null>(null);
  const exchangingSsoCodeRef = useRef<string | null>(null);
  const workerFieldId = useId();
  const form = useZodForm(loginSchema, { defaultValues: { username: "", password: "" } });

  // Pre-select worker from URL param (e.g. /ui/login?worker=team-b)
  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const workerParam = params.get("worker") ?? readWorkerStorage(SELECTED_WORKER_KEY);
    if (workerParam) {
      setSelectedWorkerId(workerParam);
    }
  }, []);

  useEffect(() => {
    if (isConfigLoading || isWorkerRouteInvalidated()) {
      return;
    }

    // Check if admin UI is disabled
    if (uiConfig && uiConfig.admin_ui_disabled) {
      setIsLoading(false);
      return;
    }

    const params = new URLSearchParams(window.location.search);
    const ssoCallbackOptions: HandleSsoCallbackOptions = {
      params,
      uiConfig,
      disconnectFromWorker,
      stopLoading: () => setIsLoading(false),
      exchangingSsoCodeRef,
    };
    if (handleSsoCallback(ssoCallbackOptions)) return;

    // If switching workers on a control plane, clear the old token and show login
    const switchingWorker = params.has("worker");
    if (switchingWorker && uiConfig?.is_control_plane) {
      clearTokenCookies();
      setIsLoading(false);
      return;
    }

    const workerUrl = readWorkerStorage(WORKER_URL_KEY);
    const rawToken = workerUrl ? getActiveWorkerToken() : getCookieFromDocument("token");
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
  }, [disconnectFromWorker, isConfigLoading, uiConfig]);

  const handleSubmit = ({ username, password }: LoginFormValues) => {
    // If a worker is selected, point proxyBaseUrl at it before login
    const selectedWorker = workers.find((w) => w.worker_id === selectedWorkerId);
    if (selectedWorker) {
      selectWorker(selectedWorker.worker_id);
    } else if (hasUnresolvedWorker) {
      toast.error(t("toast.titles.serviceUnavailable"));
      return;
    }

    loginMutation.mutate(
      { username, password, useV3: !!selectedWorker },
      {
        onSuccess: (data) => {
          if (selectedWorker) {
            if (!isSelectedWorker(selectedWorker.worker_id, selectedWorker.url)) return;
            // Stay on the CP's UI — proxyBaseUrl already points at the worker
            navigateToUiPage("/ui/?login=success");
          } else {
            // Normal (non-control-plane) login — follow the server's redirect
            navigateToUiPage(consumeReturnUrl(getRuntimeBackendBaseUrl()) ?? data.redirect_url);
          }
        },
        onError: () => {
          // Reset proxyBaseUrl on login failure
          if (selectedWorker && isSelectedWorker(selectedWorker.worker_id, selectedWorker.url)) {
            disconnectFromWorker();
          }
        },
      },
    );
  };

  const error = loginMutation.error instanceof Error ? loginMutation.error.message : null;
  const isLoginLoading = loginMutation.isPending;
  const hasUnresolvedWorker = hasUnresolvedWorkerSelection(selectedWorkerId, workers);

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
              <LoginLogo />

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
              <LoginLogo />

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

                  <Button type="submit" size="lg" disabled={isLoginLoading || hasUnresolvedWorker} className="w-full">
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
                      disabled={isLoginLoading || hasUnresolvedWorker}
                      onClick={() => {
                        const selectedWorker = workers.find((w) => w.worker_id === selectedWorkerId);
                        if (selectedWorker) selectWorker(selectedWorker.worker_id);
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
