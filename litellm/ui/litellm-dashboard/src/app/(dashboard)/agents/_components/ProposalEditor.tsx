import { useEffect, useId, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Field, FieldError, FieldLabel } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";
import { ChangeError, ChangeWarning, Fold } from "./ChangeFeedback";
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

// Showing a field's error moves what is below it, so a click that is under way finishes first and still reaches its target.
function useAfterClick() {
  const pressed = useRef(false);
  const waiting = useRef<(() => void)[]>([]);
  useEffect(() => {
    const down = () => {
      pressed.current = true;
    };
    const up = () => {
      pressed.current = false;
      const runs = waiting.current.splice(0);
      setTimeout(() => runs.forEach((run) => run()));
    };
    document.addEventListener("pointerdown", down, true);
    document.addEventListener("pointerup", up, true);
    document.addEventListener("pointercancel", up, true);
    return () => {
      document.removeEventListener("pointerdown", down, true);
      document.removeEventListener("pointerup", up, true);
      document.removeEventListener("pointercancel", up, true);
    };
  }, []);
  return (run: () => void) => (pressed.current ? void waiting.current.push(run) : run());
}

const takesCard = (agent?: EditableAgent) => !agent || Object.keys(agent.agent_card_params ?? {}).length > 0;

export function ProposalEditor({ team, agent, earlier, action, onSent }: EditorProps) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  const [{ edits, base }, setTyping] = useState<Typing>({ edits: {} });
  const [visited, setVisited] = useState<readonly (keyof Draft)[]>([]);
  const streamingId = useId();
  const afterClick = useAfterClick();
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

  const invalid = "invalid" in result ? result.invalid : undefined;
  const problem = (key: keyof Draft) =>
    invalid === key && visited.includes(key) ? t("invalid", { field: t(`fields.${key}`) }) : undefined;
  const inTheWay = () => {
    if (!team) return t("invalid", { field: t("teamLabel") });
    if (invalid === "empty") return t("emptyChange");
    return invalid && t("invalid", { field: t(`fields.${invalid}`) });
  };
  const reason = inTheWay();

  const field = (key: keyof Draft) => (
    <DraftField
      name={key}
      value={draft[key]}
      disabled={action.busy}
      onChange={(value) => set(key, value)}
      onBlur={() => afterClick(() => setVisited((seen) => [...seen, key]))}
      error={problem(key)}
      underneath={moved && ON_AGENT.includes(key) && draft[key] !== current[key] ? current[key] : undefined}
    />
  );

  const hasCard = takesCard(agent);
  return (
    <form className="grid min-w-0 gap-3" onSubmit={submit}>
      {earlier?.note && (
        <blockquote className="rounded-r-md border-l-2 bg-muted px-3 py-2 wrap-anywhere whitespace-pre-wrap">
          {earlier.note}
        </blockquote>
      )}
      {moved && <ChangeWarning>{t("moved")}</ChangeWarning>}
      {!agent && field("name")}
      {hasCard && field("description")}
      {hasCard && field("url")}
      {!agent && (
        <Field orientation="horizontal">
          <Checkbox
            id={streamingId}
            checked={draft.streaming === "true"}
            disabled={action.busy}
            onCheckedChange={(checked) => set("streaming", String(checked))}
          />
          <FieldLabel htmlFor={streamingId}>{t("fields.streaming")}</FieldLabel>
        </Field>
      )}
      {field("model")}
      {field("cost")}
      <Fold title={t("advanced")} defaultOpen={Boolean(earlier)}>
        <div className="grid gap-3">
          <p className="text-xs text-muted-foreground">{t("advancedHint")}</p>
          {hasCard && field("skills")}
          {field("options")}
          {field("headers")}
          {field("forward")}
        </div>
      </Fold>
      {action.failure && (
        <ChangeError failure={action.failure} action={nextStep(action.failure, () => void action.reload())} />
      )}
      <div className="flex flex-wrap items-center justify-end gap-3">
        {reason && (
          <p role="status" className="text-muted-foreground">
            {reason}
          </p>
        )}
        <Button type="submit" disabled={!team || blocked || !("body" in result)}>
          {action.busy ? t("sending") : t("submit")}
        </Button>
      </div>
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
  error?: string;
  disabled: boolean;
  onChange: (value: string) => void;
  onBlur: () => void;
};

function DraftField({ name, value, underneath, error, disabled, onChange, onBlur }: DraftFieldProps) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  const id = useId();
  const props = {
    id,
    value,
    disabled,
    onBlur,
    "aria-invalid": error !== undefined || undefined,
    "aria-describedby": error === undefined ? undefined : `${id}-error`,
    onChange: (e: React.ChangeEvent<HTMLInputElement | HTMLTextAreaElement>) => onChange(e.target.value),
  };
  return (
    <Field className="min-w-0 gap-1" data-invalid={error !== undefined || undefined}>
      <FieldLabel htmlFor={id}>{t(`fields.${name}`)}</FieldLabel>
      {BOXES.includes(name) ? (
        <Textarea {...props} className={JSON_BOXES.includes(name) ? "font-mono text-xs" : undefined} />
      ) : (
        <Input {...props} inputMode={name === "cost" ? "decimal" : undefined} />
      )}
      <FieldError id={`${id}-error`}>{error}</FieldError>
      {underneath !== undefined && (
        <p className="text-xs break-all">{t("nowOnAgent", { value: underneath || t("notSet") })}</p>
      )}
    </Field>
  );
}
