import { Cloud } from "lucide-react";
import { type KeyboardEvent, useRef } from "react";
import { useTranslation } from "react-i18next";
import { Logo } from "@/components/molecules/logo/Logo";
import { Button } from "@/components/ui/button";
import { Sheet, SheetContent, SheetHeader, SheetTitle } from "@/components/ui/sheet";
import { cn } from "@/lib/cva.config";
import { accountStatus, CLOUDS, scopeOf, type Tone } from "./discoveryRows";
import type { Source } from "./discoveryTypes";
import { ActionButton, type Controls, PauseIcon, ScanningSwitch, SyncIcon, usePauseResume } from "./ScanControls";
import type { Discovery } from "./useDiscovery";

/** A held key repeats its click, which would undo the change it just made. */
function ignoreHeldKey(event: KeyboardEvent) {
  if (!event.repeat || (event.key !== "Enter" && event.key !== " ")) return;
  event.preventDefault();
  event.stopPropagation();
}

const DOT: Record<Tone, string> = {
  success: "bg-success",
  busy: "animate-pulse bg-info motion-reduce:animate-none",
  idle: "bg-muted-foreground/50",
  warning: "bg-warning",
  error: "bg-destructive",
};

interface RowProps {
  source: Source;
  discovery: Discovery;
  controls?: Controls;
}

function AccountActions({ source, discovery, controls }: RowProps & { controls: Controls }) {
  const { t } = useTranslation();
  const { paused, busy, problem, toggle, dismiss } = usePauseResume(source, controls);
  const result = discovery.syncResult(source.source_id);
  const syncing = discovery.isSyncing(source);
  const stopped = discovery.health?.stopped ?? false;
  const unavailable = stopped || paused;
  const action = t(paused ? "agents.discovery.resume" : "agents.discovery.pause");
  const refused = problem ?? (result && "refused" in result ? result.refused : undefined);
  const later = result && "eligible" in result && !syncing ? result.eligible : undefined;
  const note = refused
    ? t(`agents.discovery.errors.${refused}`)
    : later && t("agents.discovery.queued", { time: new Date(later).toLocaleTimeString() });

  return (
    <>
      <div className="col-start-3 row-start-1 flex items-center gap-1 self-start">
        <ActionButton
          label={t("agents.discovery.sync")}
          name={t("agents.discovery.syncAccount", { name: source.name })}
          disabled={unavailable || syncing || busy}
          onClick={() => {
            dismiss();
            void discovery.sync(source.source_id);
          }}
        >
          <SyncIcon spinning={syncing} />
        </ActionButton>
        <ActionButton label={action} name={`${action} ${source.name}`} disabled={busy} onClick={toggle}>
          <PauseIcon paused={paused} />
        </ActionButton>
      </div>
      <p
        role="status"
        className={cn(note ? "col-span-2 col-start-2 text-xs" : "sr-only", refused && "text-destructive")}
      >
        {note}
      </p>
    </>
  );
}

function AccountRow({ source, discovery, controls }: RowProps) {
  const { t } = useTranslation();
  const status = accountStatus(source, discovery.isSyncing(source), discovery.now, t);
  const cloud = CLOUDS[source.provider];
  return (
    <li className="grid grid-cols-[auto_minmax(0,1fr)_auto] gap-x-3 gap-y-0.5 px-4 py-3">
      <Logo src={cloud.logo} label={cloud.name} className="mt-px size-4.5 object-contain" />
      <div className="col-start-2 flex min-w-0 flex-col gap-0.5">
        <span className="truncate text-sm font-medium text-foreground" title={source.name}>
          {source.name}
        </span>
        <span className="truncate text-xs text-muted-foreground" title={scopeOf(source)}>
          {scopeOf(source)}
        </span>
        <span className="mt-1 flex items-center gap-1.5 text-xs text-foreground">
          <span aria-hidden="true" className={cn("size-2 shrink-0 rounded-full", DOT[status.tone])} />
          {status.text}
        </span>
      </div>
      {controls && <AccountActions source={source} discovery={discovery} controls={controls} />}
    </li>
  );
}

export function DiscoveredAccounts({
  open,
  onOpenChange,
  sources,
  discovery,
  controls,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  sources: readonly Source[];
  discovery: Discovery;
  controls?: Controls;
}) {
  const { t } = useTranslation();
  const panel = useRef<HTMLDivElement>(null);
  const failed = sources.filter(
    (s) => accountStatus(s, discovery.isSyncing(s), discovery.now, t).tone === "error",
  ).length;

  return (
    <>
      <Button
        variant="outline"
        className="relative"
        aria-label={failed ? t("agents.discovery.accountsFailed", { count: failed }) : undefined}
        onClick={() => onOpenChange(true)}
      >
        <Cloud className="max-lg:hidden" />
        {t("agents.discovery.accounts")}
        {failed > 0 && (
          <span
            aria-hidden="true"
            className="absolute -top-1.5 -right-1.5 flex h-4 min-w-4 items-center justify-center rounded-full bg-destructive px-1 text-[10px] leading-none font-medium text-white tabular-nums"
          >
            {failed}
          </span>
        )}
      </Button>
      <Sheet open={open} onOpenChange={onOpenChange}>
        {/* The first control stops every scan, so a repeated Enter must not land on it. */}
        <SheetContent
          ref={panel}
          initialFocus={panel}
          onKeyDownCapture={ignoreHeldKey}
          className="gap-0 overflow-y-auto outline-none data-[side=right]:w-full data-[side=right]:sm:max-w-md"
        >
          <SheetHeader className="border-b border-border">
            <SheetTitle className="leading-8">{t("agents.discovery.accounts")}</SheetTitle>
          </SheetHeader>
          {controls && (
            <div className="border-b border-border px-4 py-3">
              <ScanningSwitch {...controls} stopped={discovery.health?.stopped ?? false} />
            </div>
          )}
          <ul className="divide-y divide-border">
            {sources.map((source) => (
              <AccountRow key={source.source_id} source={source} discovery={discovery} controls={controls} />
            ))}
          </ul>
        </SheetContent>
      </Sheet>
    </>
  );
}
