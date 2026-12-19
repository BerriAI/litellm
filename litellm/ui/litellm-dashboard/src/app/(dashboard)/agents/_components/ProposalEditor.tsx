import { useState } from "react";
import { useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";
import { type ChangeDetail, type ManagedAgent, useChangeAction } from "./changeRequests";
import { ChangeError, ChangeValue } from "./ChangeFeedback";
import { buildProposal, proposalDraft, rebasedDraft } from "./proposalDraft";

export type ProposalProps = {
  earlier?: ChangeDetail;
  onBusy: (busy: boolean) => void;
  onSuccess: (result: ChangeDetail) => void;
};

type EditorProps = ProposalProps & { agent?: ManagedAgent; team: string; listFailed: boolean; onReload: () => void };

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
      <ChangeValue value={{ agent_card_params: agent.agent_card_params, litellm_params: agent.litellm_params }} />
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

export function ProposalEditor(props: EditorProps) {
  const { agent, earlier, team, listFailed, onBusy, onSuccess, onReload } = props;
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  const [base, setBase] = useState(agent);
  const [draft, setDraft] = useState(() => proposalDraft(base, earlier));
  const [accepted, setAccepted] = useState<number>();
  const action = useChangeAction(onSuccess);
  const moved = hasMoved(agent, base, earlier);
  const behind = Boolean(agent && listFailed);
  const cardAllowed = !base || Object.keys(base.agent_card_params).length > 0;
  const result = buildProposal(draft, team, base, earlier);
  const reviewed = !moved || accepted === agent?.version;
  const canSend = team && reviewed && !behind;
  function accept(checked: boolean) {
    setAccepted(checked ? agent?.version : undefined);
    if (!checked) return;
    setDraft(rebasedDraft(draft, base, agent, earlier));
    setBase(agent);
  }
  async function submit(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    if (!canSend || action.blocked || !("body" in result)) return;
    onBusy(true);
    try {
      await action.send({ type: "propose", body: result.body });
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
            onAccept={accept}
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
