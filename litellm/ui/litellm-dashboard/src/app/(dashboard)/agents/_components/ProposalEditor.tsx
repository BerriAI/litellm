import { useState } from "react";
import { useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";
import { ChangeError } from "./ChangeFeedback";
import { type ChangeDetail, type Failure, type useChangeAction } from "./changeRequests";
import { buildProposal, type Draft, type EditableAgent, proposalDraft, typed } from "./proposalDraft";

type EditorProps = {
  team: string;
  agent?: EditableAgent;
  earlier?: ChangeDetail;
  action: ReturnType<typeof useChangeAction>;
  onSent: (id: string) => void;
};

type Typing = { edits: Partial<Draft>; base?: EditableAgent };

const BOXES: readonly (keyof Draft)[] = ["description", "skills", "options", "headers", "forward"];
const JSON_BOXES: readonly (keyof Draft)[] = ["skills", "options", "headers", "forward"];
// The proxy does not show members the agent's address or headers, so only these can be said to be set or not.
const ON_AGENT: readonly (keyof Draft)[] = ["description", "skills", "model", "cost"];

const takesCard = (agent?: EditableAgent) => !agent || Object.keys(agent.agent_card_params ?? {}).length > 0;

export function ProposalEditor({ team, agent, earlier, action, onSent }: EditorProps) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  const [{ edits, base }, setTyping] = useState<Typing>({ edits: {} });
  const shown = proposalDraft(agent, earlier);
  const draft = { ...shown, ...edits };
  const result = buildProposal(draft, team, agent, earlier);
  const moved = [base?.version, earlier?.made_from].some((seen) => seen != null && seen !== agent?.version);
  const current = proposalDraft(agent);
  const blocked = action.locked || Boolean(action.failure?.reloadFirst);

  const set = (key: keyof Draft, value: string) =>
    setTyping({ edits: typed(edits, shown, key, value), base: base ?? agent });

  function submit(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    if (team && !blocked && "body" in result) {
      action.send({ type: "propose", body: result.body }, (sent) => onSent(sent.id));
    }
  }

  const field = (key: keyof Draft) => (
    <DraftField
      name={key}
      value={draft[key]}
      disabled={action.busy}
      onChange={(value) => set(key, value)}
      underneath={moved && ON_AGENT.includes(key) && draft[key] !== current[key] ? current[key] : undefined}
    />
  );

  const hasCard = takesCard(agent);
  return (
    <form className="grid min-w-0 gap-3" onSubmit={submit}>
      {earlier?.note && <blockquote className="border-l-2 pl-3 whitespace-pre-wrap">{earlier.note}</blockquote>}
      {moved && <p role="alert">{t("moved")}</p>}
      {!agent && field("name")}
      {hasCard && field("description")}
      {hasCard && field("url")}
      {!agent && (
        <label className="flex items-center gap-2">
          <input
            type="checkbox"
            checked={draft.streaming === "true"}
            disabled={action.busy}
            onChange={(e) => set("streaming", String(e.target.checked))}
          />
          {t("fields.streaming")}
        </label>
      )}
      {field("model")}
      {field("cost")}
      <details open={Boolean(earlier)}>
        <summary className="cursor-pointer font-medium">{t("advanced")}</summary>
        <div className="mt-2 grid gap-3">
          <p className="text-xs text-muted-foreground">{t("advancedHint")}</p>
          {hasCard && field("skills")}
          {field("options")}
          {field("headers")}
          {field("forward")}
        </div>
      </details>
      {"invalid" in result && <Problem invalid={result.invalid} />}
      {action.failure && (
        <ChangeError failure={action.failure} action={nextStep(action.failure, () => void action.reload())} />
      )}
      <Button type="submit" className="w-fit" disabled={!team || blocked || !("body" in result)}>
        {action.busy ? t("sending") : t("submit")}
      </Button>
    </form>
  );
}

function nextStep(failure: Failure, run: () => void) {
  if (!failure.reloadFirst) return undefined;
  return { label: failure.code === "stale_version" ? "reload" : "checked", run } as const;
}

type DraftFieldProps = {
  name: keyof Draft;
  value: string;
  underneath?: string;
  disabled: boolean;
  onChange: (value: string) => void;
};

function DraftField({ name, value, underneath, disabled, onChange }: DraftFieldProps) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  const props = {
    value,
    disabled,
    onChange: (e: React.ChangeEvent<HTMLInputElement | HTMLTextAreaElement>) => onChange(e.target.value),
  };
  return (
    <div className="grid min-w-0 gap-1">
      <label className="grid min-w-0 gap-1">
        {t(`fields.${name}`)}
        {BOXES.includes(name) ? (
          <Textarea {...props} className={JSON_BOXES.includes(name) ? "font-mono text-xs" : undefined} />
        ) : (
          <Input {...props} inputMode={name === "cost" ? "decimal" : undefined} />
        )}
      </label>
      {underneath !== undefined && (
        <p className="text-xs break-all">{t("nowOnAgent", { value: underneath || t("notSet") })}</p>
      )}
    </div>
  );
}

function Problem({ invalid }: { invalid: keyof Draft | "empty" }) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  return (
    <p role="status" className="text-muted-foreground">
      {invalid === "empty" ? t("emptyChange") : t("invalid", { field: t(`fields.${invalid}`) })}
    </p>
  );
}
