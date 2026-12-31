import { MoreHorizontal, Pause, Play, RefreshCw } from "lucide-react";
import { type KeyboardEvent, useRef } from "react";
import { useTranslation } from "react-i18next";
import { Logo } from "@/components/molecules/logo/Logo";
import { StatusBadge } from "@/components/shared/table_cells";
import { buttonVariants } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle } from "@/components/ui/sheet";
import { Spinner } from "@/components/ui/spinner";
import { cn } from "@/lib/cva.config";
import { type AccountStatus, accountStatus, CLOUDS, scopeOf } from "./discoveryRows";
import type { Source } from "./discoveryTypes";
import { type Controls, ScanningSwitch, usePauseResume } from "./ScanControls";
import type { Discovery } from "./useDiscovery";

/** A held key repeats its click, which would undo the change it just made. */
function ignoreHeldKey(event: KeyboardEvent) {
  if (!event.repeat || (event.key !== "Enter" && event.key !== " ")) return;
  event.preventDefault();
  event.stopPropagation();
}

interface RowProps {
  source: Source;
  discovery: Discovery;
  controls?: Controls;
}

function AccountMenu({ source, discovery, controls }: RowProps & { controls: Controls }) {
  const { t } = useTranslation();
  const { paused, busy, problem, toggle, dismiss } = usePauseResume(source, controls);
  const result = discovery.syncResult(source.source_id);
  const syncing = discovery.isSyncing(source);
  const stopped = discovery.health?.stopped ?? false;
  const unavailable = stopped || paused;
  const refused = problem ?? (result && "refused" in result ? result.refused : undefined);
  const later = result && "eligible" in result && !syncing ? result.eligible : undefined;
  const note = refused
    ? t(`agents.discovery.errors.${refused}`)
    : later && t("agents.discovery.queued", { time: new Date(later).toLocaleTimeString() });

  function scan() {
    dismiss();
    void discovery.sync(source.source_id);
  }

  return (
    <>
      <DropdownMenu>
        <DropdownMenuTrigger
          aria-label={t("agents.discovery.actionsFor", { name: source.name })}
          className={cn(
            buttonVariants({ variant: "ghost", size: "icon-sm" }),
            "col-start-3 row-start-1 text-muted-foreground",
          )}
        >
          <MoreHorizontal className="size-4" />
        </DropdownMenuTrigger>
        <DropdownMenuContent align="end" className="w-44">
          <DropdownMenuItem disabled={unavailable || syncing || busy} onClick={scan}>
            <RefreshCw />
            {t("agents.discovery.sync")}
          </DropdownMenuItem>
          <DropdownMenuItem disabled={busy} onClick={toggle}>
            {paused ? <Play /> : <Pause />}
            {t(paused ? "agents.discovery.resume" : "agents.discovery.pause")}
          </DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
      <p
        role="status"
        className={cn(note ? "col-span-2 col-start-2 text-xs" : "sr-only", refused && "text-destructive")}
      >
        {note}
      </p>
    </>
  );
}

function AccountState({ tone, text }: AccountStatus) {
  if (tone === "error" || tone === "warning") return <StatusBadge tone={tone} label={text} />;
  return (
    <span className="flex items-center gap-1.5 text-xs text-muted-foreground">
      {tone === "busy" && <Spinner className="size-3" />}
      {text}
    </span>
  );
}

function AccountRow({ source, discovery, controls }: RowProps) {
  const { t } = useTranslation();
  const cloud = CLOUDS[source.provider];
  return (
    <li className="grid grid-cols-[auto_minmax(0,1fr)_auto] gap-x-3 gap-y-1 py-3">
      <Logo src={cloud.logo} label={cloud.name} className="mt-px size-4.5 object-contain" />
      <div className="col-start-2 flex min-w-0 flex-col items-start gap-1">
        <span className="max-w-full truncate font-medium" title={source.name}>
          {source.name}
        </span>
        <span className="max-w-full truncate text-xs text-muted-foreground" title={scopeOf(source)}>
          {scopeOf(source)}
        </span>
        <AccountState {...accountStatus(source, discovery.isSyncing(source), discovery.now, t)} />
      </div>
      {controls && <AccountMenu source={source} discovery={discovery} controls={controls} />}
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

  return (
    <Sheet open={open} onOpenChange={onOpenChange}>
      {/* The first control stops every scan, so a repeated Enter must not land on it. */}
      <SheetContent
        ref={panel}
        initialFocus={panel}
        onKeyDownCapture={ignoreHeldKey}
        className="gap-0 overflow-y-auto outline-none data-[side=right]:w-full data-[side=right]:sm:max-w-md"
      >
        <SheetHeader className="pr-12">
          <SheetTitle>{t("agents.discovery.accounts")}</SheetTitle>
          <SheetDescription>{t("agents.discovery.accountsHint")}</SheetDescription>
        </SheetHeader>
        <div className="px-4 pb-4">
          {controls && <ScanningSwitch {...controls} stopped={discovery.health?.stopped ?? false} />}
          <ul className="mt-2 divide-y divide-border">
            {sources.map((source) => (
              <AccountRow key={source.source_id} source={source} discovery={discovery} controls={controls} />
            ))}
          </ul>
        </div>
      </SheetContent>
    </Sheet>
  );
}
