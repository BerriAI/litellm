import { Pause, Play, RefreshCw } from "lucide-react";
import { type ReactNode, useState } from "react";
import { useTranslation } from "react-i18next";
import { CellTooltip } from "@/components/shared/table_cells";
import { Button } from "@/components/ui/button";
import { Switch } from "@/components/ui/switch";
import { cn } from "@/lib/cva.config";
import { refusal, type Refusal } from "./discoveryRefusal";
import type { Health, Source } from "./discoveryTypes";
import { base, client } from "./useDiscovery";

type Change = (old: Health) => Partial<Health>;

export interface Controls {
  token: string;
  onChanged: (change?: Change) => void;
  onAccessLost: () => void;
}

export type Problem = Refusal | "credential";

function useWrite({ onChanged, onAccessLost }: Controls) {
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState<Problem>();

  async function write(send: () => Promise<Change>, explain: (refused: Refusal) => Promise<Problem>) {
    if (busy) return;
    setBusy(true);
    setProblem(undefined);
    try {
      onChanged(await send());
    } catch (error) {
      const refused = refusal(error);
      if (refused === "access_lost") return onAccessLost();
      setProblem(await explain(refused));
    } finally {
      setBusy(false);
    }
  }

  return { busy, problem, write, dismiss: () => setProblem(undefined) };
}

const replacing =
  (saved: Source): Change =>
  ({ sources }) => ({ sources: sources.map((s) => (s.source_id === saved.source_id ? saved : s)) });

export function usePauseResume(source: Source, controls: Controls) {
  const paused = source.state === "paused";
  const { write, ...state } = useWrite(controls);

  async function send(): Promise<Change> {
    const saved = await client.patch<Source>(`${base}/sources/${source.source_id}`, {
      accessToken: controls.token,
      body: { revision: source.revision, state: paused ? "active" : "paused" },
    });
    return replacing(saved);
  }

  async function explain(refused: Refusal): Promise<Problem> {
    if (refused === "source_changed") {
      const read = client.get<Health>(base + "/sources", { accessToken: controls.token });
      const fresh = (await read.catch(() => undefined))?.sources.find((s) => s.source_id === source.source_id);
      if (fresh) controls.onChanged(replacing(fresh));
    }
    return paused && refused === "invalid_input" ? "credential" : refused;
  }

  return { ...state, paused, toggle: () => void write(send, explain) };
}

export function ActionButton({
  label,
  name,
  disabled,
  onClick,
  children,
}: {
  label: string;
  name: string;
  disabled?: boolean;
  onClick: () => void;
  children: ReactNode;
}) {
  return (
    <CellTooltip
      content={label}
      trigger={
        <Button
          variant="ghost"
          size="icon-sm"
          aria-label={name}
          className="text-muted-foreground data-disabled:cursor-not-allowed data-disabled:opacity-40"
          disabled={disabled}
          focusableWhenDisabled
          onClick={(event) => {
            if (event.detail <= 1) onClick();
          }}
        >
          {children}
        </Button>
      }
    />
  );
}

export function SyncIcon({ spinning }: { spinning: boolean }) {
  return <RefreshCw className={cn(spinning && "animate-spin motion-reduce:animate-none")} />;
}

export function PauseIcon({ paused }: { paused: boolean }) {
  return paused ? <Play /> : <Pause />;
}

export function ScanningSwitch({ stopped, ...controls }: Controls & { stopped: boolean }) {
  const { t } = useTranslation();
  const { busy, problem, write } = useScanning(stopped, controls);
  return (
    <div className="flex flex-col gap-1">
      <label className="flex items-center justify-between gap-3 text-sm font-medium text-foreground">
        {t("agents.discovery.scanning")}
        <Switch checked={!stopped} disabled={busy} onCheckedChange={write} />
      </label>
      <span role="status" className={problem ? "text-xs text-destructive" : "sr-only"}>
        {problem && t(`agents.discovery.errors.${problem}`)}
      </span>
    </div>
  );
}

export function useScanning(stopped: boolean, controls: Controls) {
  const { busy, problem, write } = useWrite(controls);

  async function send(): Promise<Change> {
    const path = base + (stopped ? "/resume" : "/stop");
    const saved = await client.post<Pick<Health, "stopped">>(path, { accessToken: controls.token });
    return () => ({ stopped: saved.stopped });
  }

  return { busy, problem, write: () => void write(send, async (refused) => refused) };
}
