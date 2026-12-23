import { useState } from "react";
import { type Control, useController, useWatch } from "react-hook-form";
import { useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";
import { useZodForm } from "@/lib/forms/useZodForm";
import { type ProposalEdits, proposalEditsSchema } from "./change-propose/schema";
import { ChangeError } from "./ChangeFeedback";
import { type ChangeDetail, type Failure, type useChangeAction } from "./changeRequests";
import { buildProposal, type Draft, type EditableAgent, proposalDraft, typed, withEdits } from "./proposalDraft";

type EditorProps = {
  team: string;
  agent?: EditableAgent;
  earlier?: ChangeDetail;
  action: ReturnType<typeof useChangeAction>;
  onSent: (id: string) => void;
};

const BOXES: readonly (keyof Draft)[] = ["description", "skills", "options", "headers", "forward"];
const JSON_BOXES: readonly (keyof Draft)[] = ["skills", "options", "headers", "forward"];
// The proxy does not show members the agent's address or headers, so only these can be said to be set or not.
const ON_AGENT: readonly (keyof Draft)[] = ["description", "skills", "model", "cost"];

const takesCard = (agent?: EditableAgent) => !agent || Object.keys(agent.agent_card_params ?? {}).length > 0;

export function ProposalEditor({ team, agent, earlier, action, onSent }: EditorProps) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  const { control, handleSubmit } = useZodForm(proposalEditsSchema, { defaultValues: {} });
  const edits = useWatch({ control });
  const [base, setBase] = useState<EditableAgent>();
  const shown = proposalDraft(agent, earlier);
  const draft = withEdits(shown, edits);
  const result = buildProposal(draft, team, agent, earlier);
  const moved = [base?.version, earlier?.made_from].some((seen) => seen != null && seen !== agent?.version);
  const current = proposalDraft(agent);
  const blocked = action.locked || Boolean(action.failure?.reloadFirst);

  const edited = (key: keyof Draft, value: string) => {
    setBase(base ?? agent);
    return typed(shown, key, value);
  };

  const submit = handleSubmit((values) => {
    const proposal = buildProposal(withEdits(shown, values), team, agent, earlier);
    if (team && !blocked && "body" in proposal) {
      action.send({ type: "propose", body: proposal.body }, (sent) => onSent(sent.id));
    }
  });

  const field = (key: keyof Draft) => (
    <DraftField
      control={control}
      name={key}
      value={draft[key]}
      disabled={action.busy}
      edited={(value) => edited(key, value)}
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
        <StreamingField
          control={control}
          name="streaming"
          value={draft.streaming}
          disabled={action.busy}
          edited={(value) => edited("streaming", value)}
        />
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

type EditProps = {
  control: Control<ProposalEdits>;
  name: keyof Draft;
  value: string;
  disabled: boolean;
  /** What the form keeps for the value just typed. */
  edited: (value: string) => string | undefined;
};

function StreamingField({ control, name, value, disabled, edited }: EditProps) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  const { field } = useController({ control, name });
  return (
    <label className="flex items-center gap-2">
      <input
        type="checkbox"
        checked={value === "true"}
        disabled={disabled}
        onChange={(e) => field.onChange(edited(String(e.target.checked)))}
      />
      {t("fields.streaming")}
    </label>
  );
}

function DraftField({ control, name, value, underneath, disabled, edited }: EditProps & { underneath?: string }) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  const { field } = useController({ control, name });
  const props = {
    value,
    disabled,
    onChange: (e: React.ChangeEvent<HTMLInputElement | HTMLTextAreaElement>) => field.onChange(edited(e.target.value)),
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
