import { useState } from "react";
import { useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";
import { type ChangeDetail, useChangeAction } from "./changeRequests";
import { ChangeError } from "./ChangeFeedback";
import { buildProposal, proposalDraft } from "./proposalDraft";

export type ProposalProps = {
  onBusy: (busy: boolean) => void;
  onSuccess: (result: ChangeDetail) => void;
};

export function ProposalEditor({ team, onBusy, onSuccess }: ProposalProps & { team: string }) {
  const { t } = useTranslation("translation", { keyPrefix: "agents.changes" });
  const [draft, setDraft] = useState(() => proposalDraft());
  const action = useChangeAction(onSuccess);
  const result = buildProposal(draft, team);
  const next = action.error?.uncertain ? ({ label: "retry", run: action.clearError } as const) : undefined;
  async function submit(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    if (!team || action.blocked || !("body" in result)) return;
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
      {field("name")}
      {field("description", "textarea")}
      {field("url", "url")}
      <label className="flex items-center gap-2">
        <input
          type="checkbox"
          checked={draft.streaming === "true"}
          disabled={action.busy}
          onChange={(event) => setDraft({ ...draft, streaming: String(event.target.checked) })}
        />
        {t("fields.streaming")}
      </label>
      <div className="grid gap-3 sm:grid-cols-2">
        {field("model")}
        {field("cost", "number")}
      </div>
      <details>
        <summary className="cursor-pointer font-medium">{t("advanced")}</summary>
        <div className="mt-2 grid gap-3">
          <p className="text-sm text-muted-foreground">{t("advancedHint")}</p>
          {field("skills", "json")}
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
      {action.error && <ChangeError error={action.error} next={next} />}
      <Button type="submit" disabled={!team || action.blocked || !("body" in result)}>
        {t("submit")}
      </Button>
    </form>
  );
}
