import { useId, useState } from "react";
import { useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import { refusal, type Refusal } from "./discoveryRefusal";
import type { Health, Source } from "./discoveryTypes";
import { base, client } from "./useDiscovery";

type Change = (old: Health) => Partial<Health>;

interface Controls {
  token: string;
  onChanged: (change?: Change) => void;
  onAccessLost: () => void;
}

interface ScanControlProps extends Omit<Controls, "token"> {
  label: string;
  name?: string;
  resumesSource?: boolean;
  send: () => Promise<Change>;
  reread?: () => Promise<Change>;
}

function ScanControl({ label, name, resumesSource, send, reread, onChanged, onAccessLost }: ScanControlProps) {
  const { t } = useTranslation();
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState<Refusal | "credential">();
  const problemId = useId();

  async function change() {
    setBusy(true);
    setProblem(undefined);
    try {
      onChanged(await send());
    } catch (error) {
      const refused = refusal(error);
      if (refused === "access_lost") return onAccessLost();
      if (refused === "source_changed") onChanged(await reread?.().catch(() => undefined));
      setProblem(resumesSource && refused === "invalid_input" ? "credential" : refused);
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <Button
        variant="outline"
        className="data-disabled:cursor-not-allowed data-disabled:opacity-50"
        aria-label={name}
        aria-describedby={problem && problemId}
        disabled={busy}
        focusableWhenDisabled
        onClick={(event) => {
          if (event.detail <= 1) void change();
        }}
      >
        {label}
      </Button>
      {problem && (
        <span id={problemId} role="status">
          {t(`agents.discovery.errors.${problem}`)}
        </span>
      )}
    </>
  );
}

type Revised = Source & { readonly revision?: number };

const replacing =
  (saved: Source): Change =>
  ({ sources }) => ({ sources: sources.map((s) => (s.source_id === saved.source_id ? saved : s)) });

export function SourceSwitch({ source, ...controls }: Controls & { source: Revised }) {
  const { t } = useTranslation();
  if (source.state === "retired") return null;
  const paused = source.state === "paused";
  const label = t(paused ? "agents.discovery.resume" : "agents.discovery.pause");

  async function send(): Promise<Change> {
    const saved = await client.patch<Source>(`${base}/sources/${source.source_id}`, {
      accessToken: controls.token,
      body: { revision: source.revision, state: paused ? "active" : "paused" },
    });
    return replacing(saved);
  }

  async function reread(): Promise<Change> {
    const { sources } = await client.get<Health>(base + "/sources", { accessToken: controls.token });
    const fresh = sources.find((s) => s.source_id === source.source_id);
    return fresh ? replacing(fresh) : () => ({});
  }

  return (
    <ScanControl
      label={label}
      name={`${label} ${source.name}`}
      resumesSource={paused}
      send={send}
      reread={reread}
      {...controls}
    />
  );
}

export function DeploymentSwitch({ stopped, ...controls }: Controls & { stopped: boolean }) {
  const { t } = useTranslation();

  async function send(): Promise<Change> {
    const path = base + (stopped ? "/resume" : "/stop");
    const saved = await client.post<Pick<Health, "stopped">>(path, { accessToken: controls.token });
    return () => ({ stopped: saved.stopped });
  }

  const label = t(stopped ? "agents.discovery.resumeScanning" : "agents.discovery.stopScanning");
  return <ScanControl label={label} send={send} {...controls} />;
}
