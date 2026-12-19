import { useState } from "react";
import { useTranslation } from "react-i18next";
import { useTeams } from "@/app/(dashboard)/hooks/teams/useTeams";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";
import { type ChangeDetail, useChangeAction, useManagedAgents } from "./changeRequests";
import { ChangeError, ChangeValue } from "./ChangeFeedback";
import { buildProposal, type ManagedAgent, proposalDraft } from "./proposalDraft";

type Props = {
  userId: string;
  earlier?: ChangeDetail;
  onBusy: (busy: boolean) => void;
  onSuccess: (result: ChangeDetail) => void;
};

export function ChangeProposal(props: Props) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  const { userId, earlier } = props;
  const teams = useTeams();
  const list = useManagedAgents();
  const reload = () => void list.refetch();
  const [target, setTarget] = useState(earlier?.made_from != null ? earlier.resource_id : "");
  const [team, setTeam] = useState(earlier?.team_id ?? "");
  const agents = list.data ?? [];
  const available = teams.data?.filter(
    (row) => !row.blocked && row.members_with_roles?.some((m) => m.user_id === userId),
  );
  const selected = agents.find((agent) => agent.agent_id === target);
  const missing = Boolean(target && !selected);
  const showRetry = !selected && (target || list.isError);
  if (teams.isError) {
    return (
      <div role="alert">
        {t("teamsFailed")}
        <Button variant="link" onClick={() => void teams.refetch()}>
          {t("retry")}
        </Button>
      </div>
    );
  }
  if (!available || list.isPending) return <p role="status">{t("loading")}</p>;
  if (!available.length) return <p role="alert">{t("noTeams")}</p>;
  return (
    <div className="grid min-w-0 grid-cols-1 gap-4">
      <label className="grid min-w-0 gap-1">
        {t("team")}
        <select
          className="h-9 w-full min-w-0 rounded-md border bg-background px-2"
          value={team}
          onChange={(e) => setTeam(e.target.value)}
        >
          <option value="">{t("selectTeam")}</option>
          {available.map((row) => (
            <option key={row.team_id} value={row.team_id}>
              {row.team_alias || row.team_id}
            </option>
          ))}
        </select>
      </label>
      <label className="grid min-w-0 gap-1">
        {t("agent")}
        <select
          className="h-9 w-full min-w-0 rounded-md border bg-background px-2"
          disabled={Boolean(earlier)}
          value={target}
          onChange={(e) => setTarget(e.target.value)}
        >
          <option value="">{t("create")}</option>
          {target && !selected && <option value={target}>{target}</option>}
          {agents.map((agent) => (
            <option key={agent.agent_id} value={agent.agent_id}>
              {agent.agent_name} · {t("version", { version: agent.version })}
            </option>
          ))}
        </select>
      </label>
      {showRetry && (
        <div role="alert">
          {t("listFailed")}
          <Button variant="link" onClick={reload}>
            {t("retry")}
          </Button>
        </div>
      )}
      {!missing && (
        <Editor
          key={target}
          {...props}
          agent={selected}
          listFailed={list.isError}
          onReload={reload}
          team={available.some((row) => row.team_id === team) ? team : ""}
        />
      )}
    </div>
  );
}

type EditorProps = Props & { agent?: ManagedAgent; team: string; listFailed: boolean; onReload: () => void };

function hasMoved(agent?: ManagedAgent, base?: ManagedAgent, earlier?: ChangeDetail) {
  if (!agent) return false;
  return agent.version !== base?.version || (earlier !== undefined && earlier.made_from !== agent.version);
}

function Reconcile({
  agent,
  accepted,
  onAccept,
}: {
  agent: ManagedAgent;
  accepted: boolean;
  onAccept: (value: boolean) => void;
}) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  return (
    <section className="grid min-w-0 gap-2">
      <p role="alert">{t("stale", { version: agent.version })}</p>
      <ChangeValue value={proposalDraft(agent)} />
      <label className="flex items-start gap-2">
        <input type="checkbox" checked={accepted} onChange={(e) => onAccept(e.target.checked)} />
        {t("reconcile", { version: agent.version })}
      </label>
    </section>
  );
}

function nextStep(action: ReturnType<typeof useChangeAction>, onReload: () => void) {
  if (action.error?.uncertain) return { label: "retry", run: action.clearError } as const;
  if (!action.error?.outdated) return undefined;
  const run = () => {
    action.clearError();
    onReload();
  };
  return { label: "reload", run } as const;
}

function Editor(props: EditorProps) {
  const { agent, earlier, team, listFailed, onBusy, onSuccess, onReload } = props;
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  const [base] = useState(agent);
  const [draft, setDraft] = useState(() => proposalDraft(base, earlier));
  const [accepted, setAccepted] = useState<number>();
  const action = useChangeAction(onSuccess);
  const moved = hasMoved(agent, base, earlier);
  const behind = Boolean(agent && listFailed);
  const cardAllowed = !base || Object.keys(base.agent_card_params).length > 0;
  const result = buildProposal(draft, team, base, earlier);
  const reviewed = !moved || accepted === agent?.version;
  const canSend = team && reviewed && !behind;
  async function submit(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    if (!canSend || action.blocked || !("body" in result)) return;
    onBusy(true);
    try {
      await action.send({ type: "propose", body: { ...result.body, ...(agent && { made_from: agent.version }) } });
    } finally {
      onBusy(false);
    }
  }

  function field(key: keyof typeof draft, type: "text" | "url" | "number" | "json" | "textarea" = "text") {
    const props = {
      value: draft[key],
      disabled: action.busy,
      ...(type === "number" && { step: "any", min: 0 }),
      onChange: (e: React.ChangeEvent<HTMLTextAreaElement | HTMLInputElement>) =>
        setDraft({ ...draft, [key]: e.target.value }),
    };
    return (
      <label className="grid min-w-0 gap-1">
        {t(`fields.${key}`)}
        {type === "json" || type === "textarea" ? (
          <Textarea
            {...props}
            className={type === "json" ? "font-mono text-xs" : undefined}
            spellCheck={type !== "json"}
          />
        ) : (
          <Input {...props} type={type} />
        )}
      </label>
    );
  }

  return (
    <form className="grid min-w-0 grid-cols-1 gap-4" onSubmit={submit}>
      {earlier && <RevisionHint earlier={earlier} />}
      {behind ? (
        <div role="alert">
          {t("listFailed")}
          <Button type="button" variant="link" onClick={onReload}>
            {t("retry")}
          </Button>
        </div>
      ) : (
        agent &&
        moved && (
          <Reconcile
            agent={agent}
            accepted={accepted === agent.version}
            onAccept={(checked) => setAccepted(checked ? agent.version : undefined)}
          />
        )
      )}
      {agent ? <p>{t("base", { version: agent.version })}</p> : field("name")}
      {cardAllowed && (
        <>
          {field("description", "textarea")}
          {field("url", "url")}
        </>
      )}
      <div className="grid gap-3 sm:grid-cols-2">
        {field("model")}
        {field("cost", "number")}
      </div>
      <details open={Boolean(earlier)}>
        <summary className="cursor-pointer font-medium">{t("advanced")}</summary>
        <div className="mt-2 grid gap-3">
          <p className="text-sm text-muted-foreground">{t("advancedHint")}</p>
          {cardAllowed && field("skills", "json")}
          {field("options", "json")}
          {field("headers", "json")}
          {field("forward", "json")}
        </div>
      </details>
      {"invalid" in result && (
        <p role="status">
          {result.invalid === "empty" ? t("emptyChange") : t("invalid", { field: t(`fields.${result.invalid}`) })}
        </p>
      )}
      {action.error && <ChangeError error={action.error} next={nextStep(action, onReload)} />}
      <Button type="submit" disabled={!canSend || action.blocked || !("body" in result)}>
        {t("submit")}
      </Button>
    </form>
  );
}

function RevisionHint({ earlier }: { earlier: ChangeDetail }) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  return (
    <>
      <p>{t("reviseHint")}</p>
      {earlier.note && (
        <blockquote className="border-l-2 pl-3 whitespace-pre-wrap break-all">{earlier.note}</blockquote>
      )}
    </>
  );
}
