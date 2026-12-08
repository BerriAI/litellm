"use client";

import Link from "next/link";
import { createSerializer, parseAsString } from "nuqs/server";
import { parseAsStringLiteral, useQueryState } from "nuqs";
import { useQueryClient } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import { ArrowRight, ArrowUpRight, CircleCheck, RefreshCw } from "lucide-react";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { useUISettings } from "@/app/(dashboard)/hooks/uiSettings/useUISettings";
import { useUpdateUISettings } from "@/app/(dashboard)/hooks/uiSettings/useUpdateUISettings";
import { Page, PageTabs, PageTabsList, PageTabsTrigger, PageTabsContent } from "@/components/shared/Page";
import { Button, buttonVariants } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import { RadioGroup, RadioGroupItem } from "@/components/ui/radio-group";
import { Switch } from "@/components/ui/switch";
import { $api } from "@/lib/http/api";
import type { components } from "@/lib/http/schema";
import { toast } from "@/lib/toast";
import { uiHref } from "@/utils/uiHref";
import { isProxyAdminRole } from "@/utils/roles";
import { productNames } from "@/i18n/untranslated/productNames";
import { useLensService } from "./LensProductLink";
import { GatewayFlow } from "./GatewayFlow";
import { LensExclusions } from "./LensExclusions";
import { LensPrivacyPreference } from "./LensPrivacyPreference";
import { CollectionRules, rulePath } from "./CollectionRules";

const traceLink = createSerializer({ tab: parseAsString, trace: parseAsString, trace_ref: parseAsString });
const modes = ["selected", "everyone", "paused"] as const;
const tabs = ["collection", "privacy"] as const;
type Settings = components["schemas"]["GatewayCollection"];

function RecentRequest({ mode }: { mode: Settings["mode"] }) {
  const { t, i18n } = useTranslation();
  const enabled = mode !== null && mode !== "paused";
  const latest = $api.useQuery("get", "/lens/collection/latest", undefined, {
    enabled,
    refetchInterval: 15000,
  });
  const row = latest.data;
  const idleText = mode === "paused" ? t("lensCollection.pausedReceipt") : t("lensCollection.firstReceipt");
  const activeText = latest.isError ? t("lensCollection.deliveryUnknown") : t("lensCollection.waiting");
  return (
    <aside className="self-start rounded-lg border bg-muted/20 p-5">
      <h2 className="text-sm font-semibold">{t("lensCollection.latestRequest")}</h2>
      {enabled && row?.trace_id ? (
        <>
          <p className="mt-4 break-words text-sm font-medium">{row.model}</p>
          {row.start_ms != null && (
            <p className="mt-1 text-xs text-muted-foreground">
              {new Intl.DateTimeFormat(i18n.language, { dateStyle: "medium", timeStyle: "short" }).format(row.start_ms)}
            </p>
          )}
          <dl className="mt-5 space-y-2.5 border-t pt-4 text-sm">
            {(["input_tokens", "output_tokens"] as const).map(
              (k) =>
                row[k] != null && (
                  <div key={k} className="flex justify-between gap-2">
                    <dt className="text-muted-foreground">{t(`lensCollection.${k}`)}</dt>
                    <dd className="tabular-nums">{row[k].toLocaleString(i18n.language)}</dd>
                  </div>
                ),
            )}
          </dl>
          <Link
            className="mt-5 inline-flex items-center gap-1.5 text-sm font-medium hover:underline"
            href={traceLink(uiHref("lens"), { tab: "traces", trace: row.trace_id, trace_ref: row.trace_ref })}
          >
            {t("lensCollection.viewTrace")}
            <ArrowRight className="size-3.5" />
          </Link>
        </>
      ) : (
        <p className="mt-2 text-sm leading-6 text-muted-foreground">{enabled ? activeText : idleText}</p>
      )}
    </aside>
  );
}

function contentHelpKey(settings: Settings) {
  if (settings.content_locked) return "lensCollection.contentLocked" as const;
  if (settings.mode == null) return "lensCollection.contentNeedsDefault" as const;
  return "lensCollection.contentHelp" as const;
}

function Privacy({ settings, userId, accessToken }: { settings: Settings; userId: string; accessToken: string }) {
  const { t } = useTranslation();
  const cache = useQueryClient();
  const preferenceQueryKey = ["lens-privacy", "preference"];
  const ui = useUISettings();
  const save = useUpdateUISettings(accessToken);
  const content = $api.useMutation("put", "/lens/collection/content", {
    onError: (e) => toast.fromError(e),
    onSuccess: () => void cache.invalidateQueries({ queryKey: ["get", "/lens/collection"] }),
  });
  return (
    <div className="max-w-3xl space-y-8">
      <section>
        <h2 className="text-lg font-semibold">{t("lensCollection.dataPrivacy")}</h2>
        <div className="mt-3 divide-y rounded-lg border px-4">
          <div className="flex items-center justify-between gap-5 py-4">
            <div>
              <Label htmlFor="lens-message-content">{t("lensCollection.messageContent")}</Label>
              <p className="mt-1 text-sm text-muted-foreground">{t(contentHelpKey(settings))}</p>
            </div>
            <Switch
              id="lens-message-content"
              checked={settings.message_content}
              disabled={settings.content_locked || settings.mode == null || content.isPending}
              onCheckedChange={(enabled) => content.mutate({ body: { enabled } })}
            />
          </div>
          <div className="flex items-center justify-between gap-5 py-4">
            <div>
              <Label htmlFor="lens-opt-out">{t("lensPrivacy.allowSelfOptOut")}</Label>
              <p className="mt-1 text-sm text-muted-foreground">{t("lensCollection.optOutHelp")}</p>
            </div>
            <Switch
              id="lens-opt-out"
              checked={ui.data?.values?.allow_lens_self_opt_out === true}
              disabled={!ui.data || save.isPending}
              onCheckedChange={(v) =>
                save.mutate(
                  { allow_lens_self_opt_out: v },
                  {
                    onError: (e) => toast.fromError(e),
                    onSuccess: () => void cache.invalidateQueries({ queryKey: preferenceQueryKey }),
                  },
                )
              }
            />
          </div>
        </div>
      </section>
      <LensExclusions adminId={userId} />
      <Personal userId={userId} />
    </div>
  );
}

function AdminSettings({ userId, accessToken }: { userId: string; accessToken: string }) {
  const { t } = useTranslation();
  const cache = useQueryClient();
  const [tab, setTab] = useQueryState("tab", parseAsStringLiteral(tabs).withDefault("collection"));
  const status = $api.useQuery("get", "/lens/collection");
  const save = $api.useMutation("put", "/lens/collection", {
    onError: (e) => toast.fromError(e),
    onSuccess: async () => {
      await Promise.all(
        ["/lens/collection", rulePath, "/lens/collection/me"].map((p) =>
          cache.invalidateQueries({ queryKey: ["get", p] }),
        ),
      );
    },
  });
  if (!status.data)
    return (
      <div role="status" className="text-sm text-muted-foreground">
        {status.isError ? (
          <Button variant="outline" onClick={() => void status.refetch()}>
            {t("lensWorkspace.retry")}
          </Button>
        ) : (
          t("lensControls.loading")
        )}
      </div>
    );
  const settings = status.data;
  return (
    <PageTabs
      value={tab}
      onValueChange={(v) => {
        if (v === "collection" || v === "privacy") void setTab(v);
      }}
    >
      <PageTabsList aria-label={t("lensCollection.settings")}>
        <PageTabsTrigger value="collection">{t("lensCollection.collectionTab")}</PageTabsTrigger>
        <PageTabsTrigger value="privacy">{t("lensCollection.privacyTab")}</PageTabsTrigger>
      </PageTabsList>
      <PageTabsContent value="collection">
        <div className="@container">
          <div className="grid items-start gap-8 @4xl:grid-cols-[minmax(0,1fr)_240px]">
            <div className="min-w-0 space-y-9">
              <section aria-labelledby="gateway-default">
                <h2 id="gateway-default" className="text-lg font-semibold">
                  {t("lensCollection.default")}
                </h2>
                <p className="mt-1 text-sm text-muted-foreground">
                  {settings.mode == null ? t("lensCollection.setupDefaultHelp") : t("lensCollection.defaultHelp")}
                </p>
                <RadioGroup
                  aria-labelledby="gateway-default"
                  value={settings.mode ?? ""}
                  disabled={save.isPending}
                  onValueChange={(v) => {
                    if (v === "everyone" || v === "selected" || v === "paused") save.mutate({ body: { mode: v } });
                  }}
                  className="mt-4 grid gap-2 sm:grid-cols-3"
                >
                  {modes.map((m) => (
                    <Label
                      key={m}
                      htmlFor={"lens-mode-" + m}
                      className="flex h-full cursor-pointer items-start gap-2.5 rounded-md border px-3.5 py-3.5 has-[[data-checked]]:border-foreground/60 has-[[data-checked]]:bg-muted/40"
                    >
                      <RadioGroupItem className="mt-0.5" value={m} id={"lens-mode-" + m} />
                      <span>
                        <span className="block text-sm font-medium">{t(`lensCollection.modes.${m}`)}</span>
                        <span className="mt-1 block text-xs font-normal leading-5 text-muted-foreground">
                          {t(`lensCollection.modeHelp.${m}`)}
                        </span>
                      </span>
                    </Label>
                  ))}
                </RadioGroup>
              </section>
              <CollectionRules />
            </div>
            <RecentRequest mode={settings.mode} />
          </div>
        </div>
      </PageTabsContent>
      <PageTabsContent value="privacy">
        <Privacy settings={settings} userId={userId} accessToken={accessToken} />
      </PageTabsContent>
    </PageTabs>
  );
}

function Personal({ userId, showKeys = false }: { userId: string; showKeys?: boolean }) {
  const { t } = useTranslation();
  const mine = $api.useQuery("get", "/lens/collection/me");
  const [page, setPage] = useQueryState("keyPage", parseAsString.withDefault("0"));
  const offset = Math.max(0, Number.parseInt(page) || 0);
  const keys = $api.useQuery(
    "get",
    rulePath,
    { params: { query: { kind: "key", rules_only: false, limit: 25, offset } } },
    { enabled: showKeys },
  );
  const hasKeyPages = offset > 0 || keys.data?.length === 25;
  return (
    <section id="personal" className="max-w-3xl space-y-4">
      <div>
        <h2 className="text-lg font-semibold">{t("lensCollection.yourCollection")}</h2>
        {mine.data && (
          <p className="mt-1 text-sm text-muted-foreground">
            {t(`lensCollection.reasons.${mine.data.source}`)} ·{" "}
            {mine.data.enabled ? t("lensControls.on") : t("lensControls.off")}
          </p>
        )}
      </div>
      <LensPrivacyPreference userId={userId} />
      {showKeys && !!keys.data?.length && (
        <section className="space-y-3">
          <h3 className="text-sm font-medium">{t("lensCollection.yourKeys")}</h3>
          <div className="divide-y rounded-lg border px-4">
            {keys.data.map((k) => (
              <div className="flex items-center justify-between gap-4 py-3" key={k.id}>
                <span className="truncate text-sm font-medium">{k.name}</span>
                <span className="text-sm text-muted-foreground">
                  {k.effective.enabled ? t("lensControls.on") : t("lensControls.off")} ·{" "}
                  {t(`lensCollection.reasons.${k.effective.source}`)}
                </span>
              </div>
            ))}
          </div>
        </section>
      )}
      {showKeys && hasKeyPages && (
        <div className="flex gap-2">
          <Button variant="outline" size="sm" disabled={!offset} onClick={() => void setPage(String(offset - 25))}>
            {t("lensCollection.previous")}
          </Button>
          <Button
            variant="outline"
            size="sm"
            disabled={keys.data?.length !== 25}
            onClick={() => void setPage(String(offset + 25))}
          >
            {t("lensCollection.next")}
          </Button>
        </div>
      )}
    </section>
  );
}

function Setup({ admin, checking, check }: { admin: boolean; checking: boolean; check: () => void }) {
  const { t } = useTranslation();
  return (
    <section className="mx-auto w-full max-w-4xl py-8 text-center sm:py-14">
      <h2 className="text-balance text-3xl font-semibold tracking-tight sm:text-4xl">{t("lensCollection.headline")}</h2>
      <p className="mx-auto mt-3 max-w-lg text-pretty text-base leading-6 text-muted-foreground">
        {t("lensCollection.copy")}
      </p>
      <div className="mx-auto mt-8 w-full max-w-3xl overflow-hidden rounded-xl border bg-muted/15 px-5 py-6 sm:px-8">
        <GatewayFlow gatewaySetup />
      </div>
      {admin ? (
        <div className="mt-7 flex flex-wrap items-center justify-center gap-2">
          <a
            href="https://docs.litellm.ai/docs/proxy/lens/deployment/litellm"
            target="_blank"
            rel="noreferrer"
            className={buttonVariants()}
          >
            {t("lensWorkspace.introduction.setup")}
            <ArrowUpRight />
          </a>
          <Button variant="ghost" disabled={checking} onClick={check}>
            <RefreshCw className={checking ? "animate-spin" : ""} />
            {t("lensCollection.check")}
          </Button>
        </div>
      ) : (
        <p className="mt-6 text-sm text-muted-foreground">{t("lensCollection.askAdmin")}</p>
      )}
    </section>
  );
}

function LensHeader({ admin, setup, connected }: { admin: boolean; setup: boolean; connected: boolean }) {
  const { t } = useTranslation();
  return (
    <header className="flex flex-wrap items-center justify-between gap-4">
      <div>
        <div className="flex items-center gap-3">
          <h1 className="text-2xl font-semibold tracking-tight">{productNames.lens}</h1>
          {connected && (
            <span className="inline-flex items-center gap-1.5 text-xs font-medium text-muted-foreground">
              <CircleCheck className="size-3.5 text-emerald-600" />
              {t("lensCollection.connectedShort")}
            </span>
          )}
        </div>
        {!setup && (
          <p className="mt-1.5 text-sm text-muted-foreground">
            {admin ? t("lensCollection.manageHelp") : t("lensCollection.memberHelp")}
          </p>
        )}
      </div>
      {connected && (
        <Link className={buttonVariants()} href={uiHref("lens")}>
          {t("lensControls.open")}
          <ArrowUpRight />
        </Link>
      )}
    </header>
  );
}

export function GatewayLensSettings() {
  const { t } = useTranslation();
  const { isAuthorized, accessToken, userId, userRole, isViewOnly } = useAuthorized();
  const admin = isProxyAdminRole(userRole ?? "") && !isViewOnly;
  const service = useLensService(isAuthorized && Boolean(accessToken));
  if (!isAuthorized || !accessToken) return null;
  const connected = service.data?.connected === true;
  const setup = service.data?.configured === false;
  const configured = connected || service.data?.configured;
  return (
    <Page className="mx-auto max-w-[1440px] gap-6 px-5 py-6 sm:px-8 sm:py-8">
      <LensHeader admin={admin} setup={setup} connected={connected} />
      {setup ? (
        <Setup admin={admin} check={() => void service.refetch()} checking={service.isFetching} />
      ) : (
        <>
          {!connected && (
            <div role="status" className="flex items-center justify-between gap-4 rounded-lg border px-4 py-3 text-sm">
              {service.isPending ? t("lensControls.loading") : t("lensCollection.unreachable")}
              {!service.isPending && (
                <Button variant="outline" size="sm" onClick={() => void service.refetch()}>
                  {t("lensCollection.check")}
                </Button>
              )}
            </div>
          )}
          {configured &&
            userId &&
            (admin ? (
              <AdminSettings userId={userId} accessToken={accessToken} />
            ) : (
              <Personal userId={userId} showKeys />
            ))}
        </>
      )}
    </Page>
  );
}
