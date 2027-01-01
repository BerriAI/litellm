"use client";

import { useLogin } from "@/app/(dashboard)/hooks/login/useLogin";
import { useUIConfig } from "@/app/(dashboard)/hooks/uiConfig/useUIConfig";
import LoadingScreen from "@/components/common_components/LoadingScreen";
import {
  exchangeLoginCode,
  getProxyBaseUrl,
  getServingProxyBaseUrl,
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
import { showPendingLogoutNotice } from "@/utils/logoutNotice";
import { consumeReturnUrl, getLoginUrl, getReturnUrl, isValidReturnUrl } from "@/utils/returnUrlUtils";
import { navigateToUiPage } from "@/utils/uiNavigation";
import {
  clearActiveWorkerSession,
  canRetainWorkerSession,
  getActiveWorkerToken,
  isSelectedWorker,
  isWorkerRouteInvalidated,
  readWorkerStorage,
  SELECTED_WORKER_KEY,
  WORKER_URL_KEY,
  workerSessionRequest,
} from "@/utils/workerSessions";
import { CircleAlert, Info, TriangleAlert, X } from "lucide-react";
import { parseAsString, useQueryStates } from "nuqs";
import { type MutableRefObject, Suspense, useEffect, useId, useRef, useState } from "react";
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

function hasUnresolvedWorkerSelection(selectedWorkerId: string | null, workers: { worker_id: string }[]): boolean {
  const hasWorkerBinding = Boolean(selectedWorkerId || readWorkerStorage(WORKER_URL_KEY));
  return hasWorkerBinding && !workers.some((w) => w.worker_id === selectedWorkerId);
}

const loginQueryParsers = { code: parseAsString, worker: parseAsString };

function discardRemovedWorkerHint(
  params: URLSearchParams,
  config: LiteLLMWellKnownUiConfig | undefined,
  discoverySucceeded: boolean,
  clearWorker: () => void,
): boolean {
  if (!discoverySucceeded || !config) return false;
  const requestedWorkerId = params.get("worker") ?? readWorkerStorage(SELECTED_WORKER_KEY);
  if (!requestedWorkerId || config.workers?.some((w) => w.worker_id === requestedWorkerId)) return false;
  if (params.has("worker")) clearWorker();
  return true;
}

interface HandleSsoCallbackOptions {
  params: URLSearchParams;
  uiConfig: LiteLLMWellKnownUiConfig | undefined;
  clearLoginParams: (patch: { code: null; worker?: null }) => Promise<URLSearchParams>;
  clearSelectedWorker: () => void;
  disconnectFromWorker: () => void;
  onExchangeError: (message: string) => void;
  stopLoading: () => void;
  exchangingSsoCodeRef: MutableRefObject<string | null>;
}

function isRegisteredControlPlaneWorker(
  uiConfig: LiteLLMWellKnownUiConfig | undefined,
  workerId: string | null,
): boolean {
  return Boolean(
    uiConfig?.is_control_plane && workerId && uiConfig.workers?.some((entry) => entry.worker_id === workerId),
  );
}

function resetRejectedWorkerSsoCallback(options: HandleSsoCallbackOptions, workerId: string | null): void {
  const { params, uiConfig, clearLoginParams, clearSelectedWorker, disconnectFromWorker } = options;
  const workerStillRegistered = isRegisteredControlPlaneWorker(uiConfig, params.get("worker") ?? workerId);
  disconnectFromWorker();
  if (!workerStillRegistered) {
    clearSelectedWorker();
  }
  void clearLoginParams(!workerStillRegistered && params.has("worker") ? { code: null, worker: null } : { code: null });
}

function handleSsoCallback(options: HandleSsoCallbackOptions): boolean {
  const { params, uiConfig, clearLoginParams, onExchangeError, stopLoading, exchangingSsoCodeRef } = options;
  if (exchangingSsoCodeRef.current) {
    return true;
  }
  const rawSsoCode = params.get("code");
  const ssoCode = rawSsoCode && /^[a-zA-Z0-9._~+/=-]+$/.test(rawSsoCode) ? rawSsoCode : null;
  if (!ssoCode) {
    return false;
  }
  const workerId = readWorkerStorage(SELECTED_WORKER_KEY);
  const workerUrl = readWorkerStorage(WORKER_URL_KEY);
  const hasWorkerContext = Boolean(workerId || workerUrl || params.has("worker"));
  const worker = workerId ? uiConfig?.workers?.find((entry) => entry.worker_id === workerId) : undefined;
  if (hasWorkerContext && !uiConfig) {
    toast.error(i18n.t("toast.titles.serviceUnavailable"));
    stopLoading();
    return true;
  }
  const hasValidWorkerTarget = Boolean(uiConfig?.is_control_plane && worker && worker.url === workerUrl);
  if (hasWorkerContext && !hasValidWorkerTarget) {
    resetRejectedWorkerSsoCallback(options, workerId);
    toast.error(i18n.t("toast.titles.serviceUnavailable"));
    stopLoading();
    return true;
  }
  exchangingSsoCodeRef.current = ssoCode;
  void clearLoginParams({ code: null })
    .then(() => exchangeLoginCode(ssoCode, worker?.url ?? null))
    .then(() => {
      if (worker && !isSelectedWorker(worker.worker_id, worker.url)) {
        exchangingSsoCodeRef.current = null;
        stopLoading();
        return;
      }
      window.location.replace("/ui/?login=success");
    })
    .catch((err: unknown) => {
      exchangingSsoCodeRef.current = null;
      const message = err instanceof Error && err.message ? err.message : i18n.t("toast.titles.serviceUnavailable");
      onExchangeError(message);
      toast.error(message);
      stopLoading();
    });
  return true;
}

function getValidStoredWorkerId(config: LiteLLMWellKnownUiConfig | undefined): string | null {
  if (!config?.is_control_plane) return null;
  const storedId = readWorkerStorage(SELECTED_WORKER_KEY);
  const storedUrl = readWorkerStorage(WORKER_URL_KEY);
  if (!storedId || !storedUrl) return null;
  return config.workers?.some((w) => w.worker_id === storedId && w.url === storedUrl) ? storedId : null;
}

async function validateExistingWorkerSession(
  workerId: string | null,
  session: { url: string; token: string },
  isActive: () => boolean,
  stopLoading: () => void,
): Promise<void> {
  const status = await workerSessionRequest(session, "validate");
  if (!isActive() || !isSelectedWorker(workerId, session.url)) return;
  if (status === "valid") {
    navigateToUiPage(consumeReturnUrl(getRuntimeBackendBaseUrl()) ?? "/ui", true);
    return;
  }
  if (status === "rejected") {
    clearActiveWorkerSession();
  }
  stopLoading();
}

function handleExistingSession(isActive: () => boolean, stopLoading: () => void): boolean {
  const workerUrl = readWorkerStorage(WORKER_URL_KEY);
  if (workerUrl) {
    const workerToken = getActiveWorkerToken();
    if (!workerToken || isJwtExpired(workerToken)) return false;
    if (!canRetainWorkerSession(workerUrl)) {
      navigateToUiPage(consumeReturnUrl(getRuntimeBackendBaseUrl()) ?? "/ui", true);
      return true;
    }
    void validateExistingWorkerSession(
      readWorkerStorage(SELECTED_WORKER_KEY),
      { url: workerUrl, token: workerToken },
      isActive,
      stopLoading,
    );
    return true;
  }
  const rawToken = getCookieFromDocument("token");
  if (!rawToken || isJwtExpired(rawToken)) return false;
  navigateToUiPage(consumeReturnUrl(getRuntimeBackendBaseUrl()) ?? "/ui", true);
  return true;
}

function getLoginAlertError(loginError: unknown, ssoError: string | null, hasUnresolvedWorker: boolean): string | null {
  if (loginError instanceof Error) return loginError.message;
  if (ssoError) return ssoError;
  return hasUnresolvedWorker ? i18n.t("toast.titles.serviceUnavailable") : null;
}

function LoginPageContent() {
  const { t } = useTranslation();
  useEffect(showPendingLogoutNotice, []);
  const [, setLoginParams] = useQueryStates(loginQueryParsers);
  const [isLoading, setIsLoading] = useState(true);
  const { data: uiConfig, isLoading: isConfigLoading, isSuccess: isConfigSuccess } = useUIConfig();
  const loginMutation = useLogin();
  const { workers, selectWorker, disconnectFromWorker } = useWorker();
  const [selectedWorkerId, setSelectedWorkerId] = useState<string | null>(null);
  const [ssoError, setSsoError] = useState<string | null>(null);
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

    let cancelled = false;

    // Check if admin UI is disabled
    if (uiConfig && uiConfig.admin_ui_disabled) {
      setIsLoading(false);
      return;
    }

    const params = new URLSearchParams(window.location.search);
    const ssoCallbackOptions: HandleSsoCallbackOptions = {
      params,
      uiConfig,
      clearLoginParams: (patch) => setLoginParams(patch),
      clearSelectedWorker: () => setSelectedWorkerId(null),
      disconnectFromWorker,
      onExchangeError: (message) => setSsoError(message),
      stopLoading: () => setIsLoading(false),
      exchangingSsoCodeRef,
    };
    if (handleSsoCallback(ssoCallbackOptions)) return;

    if (discardRemovedWorkerHint(params, uiConfig, isConfigSuccess, () => void setLoginParams({ worker: null }))) {
      const validStoredWorkerId = getValidStoredWorkerId(uiConfig);
      if (validStoredWorkerId) {
        setSelectedWorkerId(validStoredWorkerId);
      } else {
        disconnectFromWorker();
        setSelectedWorkerId(null);
      }
      setIsLoading(false);
      return;
    }

    // If switching workers on a control plane, clear the old token and show login
    const switchingWorker = params.has("worker");
    if (switchingWorker && uiConfig?.is_control_plane) {
      clearTokenCookies(true);
      setIsLoading(false);
      return;
    }

    if (
      handleExistingSession(
        () => !cancelled,
        () => setIsLoading(false),
      )
    ) {
      return () => {
        cancelled = true;
      };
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
  }, [disconnectFromWorker, isConfigLoading, isConfigSuccess, setLoginParams, uiConfig]);

  const handleSubmit = ({ username, password }: LoginFormValues) => {
    setSsoError(null);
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

  const isLoginLoading = loginMutation.isPending;
  const hasUnresolvedWorker = hasUnresolvedWorkerSelection(selectedWorkerId, workers);
  const alertError = getLoginAlertError(loginMutation.error, ssoError, hasUnresolvedWorker);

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

              {alertError && (
                <Alert variant="error">
                  <CircleAlert />
                  <AlertTitle>{alertError}</AlertTitle>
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
  return (
    <Suspense>
      <LoginPageContent />
    </Suspense>
  );
}
