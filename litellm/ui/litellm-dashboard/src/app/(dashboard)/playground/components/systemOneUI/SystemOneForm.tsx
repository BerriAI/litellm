"use client";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Textarea } from "@/components/ui/textarea";
import type { ParseKeys, TFunction } from "i18next";
import { useId, useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { AddButton, FormFrame, QuestionCardHeader, RemoveButton } from "./DecisionFormControls";
import { ClipAttachments, ImageAttachments } from "./MediaAttachments";
import type { DecisionModelInfo } from "../../llm_calls/system_one";
import {
  blankQuestion,
  freeName,
  readForm,
  removeAt,
  renameKey,
  replaceAt,
  retype,
  withMediaField,
  withNoulCriterion,
  withoutKey,
  type ChoiceQuestion,
  type FormPayload,
  type FormQuestion,
  type NoulQuestion,
  type QuestionType,
  type ScoreQuestion,
} from "./lib/formPayload";
import { MAX_AUDIO_CLIPS, MAX_VIDEO_CLIPS, resolveImageLimits } from "./lib/mediaValidation";
import type { SystemOnePayloadValidation } from "./lib/validatePayload";

const QUESTION_TYPES: readonly QuestionType[] = ["choice", "noul", "score"];
const TYPE_LABELS: Record<QuestionType, ParseKeys> = {
  choice: "playground.systemOne.systemOneForm.types.choice",
  noul: "playground.systemOne.systemOneForm.types.noul",
  score: "playground.systemOne.systemOneForm.types.score",
};
const TYPE_HELP: Record<QuestionType, ParseKeys | undefined> = {
  choice: undefined,
  noul: "playground.systemOne.systemOneForm.typeHelp.noul",
  score: undefined,
};

const isQuestionType = (value: unknown): value is QuestionType => QUESTION_TYPES.some((type) => type === value);

interface SystemOneFormProps {
  value: string;
  onChange: (value: string | ((current: string) => string)) => void;
  validation: SystemOnePayloadValidation;
  onReset: () => void;
  modelInfo?: DecisionModelInfo;
}

interface QuestionEditorProps<Q extends FormQuestion> {
  question: Q;
  onChange: (question: FormQuestion) => void;
}

interface KeyInputProps {
  value: string;
  taken: readonly string[];
  onCommit: (value: string) => void;
  label: string;
  placeholder?: string;
}

function keyError(next: string, current: string, taken: readonly string[], t: TFunction): string | undefined {
  if (next === "") {
    return t("playground.systemOne.systemOneForm.enterName");
  }
  if (next !== current && taken.includes(next)) {
    return t("playground.systemOne.systemOneForm.nameTaken", { name: next });
  }
  return undefined;
}

function KeyInput({ value, taken, onCommit, label, placeholder }: KeyInputProps) {
  const { t } = useTranslation();
  const errorId = useId();
  const [draft, setDraft] = useState(value);
  const next = draft.trim();
  const error = next === value ? undefined : keyError(next, value, taken, t);

  function commit() {
    if (error === undefined && next !== value) {
      onCommit(next);
      return;
    }
    setDraft(value);
  }

  return (
    <div className="grid min-w-0 flex-1 gap-1">
      <Input
        aria-label={label}
        aria-invalid={error !== undefined}
        aria-describedby={error === undefined ? undefined : errorId}
        value={draft}
        placeholder={placeholder}
        onChange={(event) => setDraft(event.target.value)}
        onBlur={commit}
      />
      {error !== undefined && (
        <p id={errorId} className="text-xs text-destructive">
          {error}
        </p>
      )}
    </div>
  );
}

function ChoiceOptions({ question, onChange }: QuestionEditorProps<ChoiceQuestion>) {
  const { t } = useTranslation();
  const labels = Object.keys(question.criteria);
  const writeCriteria = (criteria: Record<string, string>) => onChange({ ...question, criteria });

  return (
    <div className="grid gap-2">
      <span className="text-sm font-medium">{t("playground.systemOne.systemOneForm.options")}</span>
      {Object.entries(question.criteria).map(([label, description], index) => (
        <div key={index} className="flex items-start gap-2">
          <KeyInput
            key={label}
            label={t("playground.systemOne.systemOneForm.optionLabel")}
            value={label}
            taken={labels}
            onCommit={(next) => writeCriteria(renameKey(question.criteria, label, next))}
          />
          <Input
            aria-label={t("playground.systemOne.systemOneForm.optionDescription", { label })}
            className="flex-2"
            value={description}
            placeholder={t("playground.systemOne.systemOneForm.optionalDescription")}
            onChange={(event) => writeCriteria({ ...question.criteria, [label]: event.target.value })}
          />
          <RemoveButton
            label={t("playground.systemOne.systemOneForm.removeOption", { label })}
            onClick={() => writeCriteria(withoutKey(question.criteria, label))}
          />
        </div>
      ))}
      <AddButton onClick={() => writeCriteria({ ...question.criteria, [freeName(labels, "option")]: "" })}>
        {t("playground.systemOne.systemOneForm.addOption")}
      </AddButton>
    </div>
  );
}

function NoulCriteria({ question, onChange }: QuestionEditorProps<NoulQuestion>) {
  const { t } = useTranslation();
  const yesId = useId();
  const noId = useId();

  return (
    <div className="grid gap-2 sm:grid-cols-2">
      <div className="grid gap-1.5">
        <Label htmlFor={yesId}>{t("playground.systemOne.systemOneForm.yesMeans")}</Label>
        <Input
          id={yesId}
          value={question.criteria?.true ?? ""}
          placeholder={t("playground.systemOne.systemOneForm.optional")}
          onChange={(event) => onChange(withNoulCriterion(question, "true", event.target.value))}
        />
      </div>
      <div className="grid gap-1.5">
        <Label htmlFor={noId}>{t("playground.systemOne.systemOneForm.noMeans")}</Label>
        <Input
          id={noId}
          value={question.criteria?.false ?? ""}
          placeholder={t("playground.systemOne.systemOneForm.optional")}
          onChange={(event) => onChange(withNoulCriterion(question, "false", event.target.value))}
        />
      </div>
    </div>
  );
}

function ScoreLevels({ question, onChange }: QuestionEditorProps<ScoreQuestion>) {
  const { t } = useTranslation();
  const writeCriteria = (criteria: string[]) => onChange({ ...question, criteria });

  return (
    <div className="grid gap-2">
      <span className="text-sm font-medium">{t("playground.systemOne.systemOneForm.levels")}</span>
      {question.criteria.map((level, index) => (
        <div key={index} className="flex items-center gap-2">
          <span className="w-6 shrink-0 text-right text-xs text-muted-foreground tabular-nums">{index}</span>
          <Input
            aria-label={t("playground.systemOne.systemOneForm.level", { number: index })}
            value={level}
            placeholder={t("playground.systemOne.systemOneForm.levelPlaceholder")}
            onChange={(event) => writeCriteria(replaceAt(question.criteria, index, event.target.value))}
          />
          <RemoveButton
            label={t("playground.systemOne.systemOneForm.removeLevel", { number: index })}
            onClick={() => writeCriteria(removeAt(question.criteria, index))}
          />
        </div>
      ))}
      <AddButton onClick={() => writeCriteria([...question.criteria, ""])}>
        {t("playground.systemOne.systemOneForm.addLevel")}
      </AddButton>
    </div>
  );
}

function CriteriaEditor({ question, onChange }: QuestionEditorProps<FormQuestion>) {
  switch (question.type) {
    case "choice":
      return <ChoiceOptions question={question} onChange={onChange} />;
    case "noul":
      return <NoulCriteria question={question} onChange={onChange} />;
    case "score":
      return <ScoreLevels question={question} onChange={onChange} />;
  }
}

interface QuestionCardProps extends QuestionEditorProps<FormQuestion> {
  name: string;
  index: number;
  taken: readonly string[];
  onRename: (name: string) => void;
  onRemove: () => void;
}

function QuestionCard({ name, index, question, taken, onChange, onRename, onRemove }: QuestionCardProps) {
  const { t } = useTranslation();
  const instructionsId = useId();
  const title = name === "" ? String(index + 1) : name;

  return (
    <fieldset
      aria-label={t("playground.systemOne.systemOneForm.question", { title })}
      className="grid gap-3 rounded-lg border bg-muted/30 p-3"
    >
      <QuestionCardHeader
        index={index}
        onRemove={onRemove}
        removeLabel={t("playground.systemOne.systemOneForm.removeQuestion", { title })}
      />
      <div className="grid gap-3 sm:grid-cols-[minmax(0,1fr)_10rem]">
        <div className="grid gap-1.5">
          <span className="text-sm font-medium">{t("playground.systemOne.systemOneForm.name")}</span>
          <KeyInput
            key={name}
            label={t("playground.systemOne.systemOneForm.questionName")}
            value={name}
            taken={taken}
            onCommit={onRename}
            placeholder={t("playground.systemOne.systemOneForm.questionNamePlaceholder")}
          />
        </div>
        <div className="grid gap-1.5">
          <span className="text-sm font-medium">{t("playground.systemOne.systemOneForm.answerType")}</span>
          <Select
            value={question.type}
            onValueChange={(type) => isQuestionType(type) && onChange(retype(question, type))}
          >
            <SelectTrigger className="w-full" aria-label={t("playground.systemOne.systemOneForm.answerType")}>
              <SelectValue>{t(TYPE_LABELS[question.type])}</SelectValue>
            </SelectTrigger>
            <SelectContent>
              {QUESTION_TYPES.map((type) => (
                <SelectItem key={type} value={type} title={TYPE_HELP[type] && t(TYPE_HELP[type])}>
                  {t(TYPE_LABELS[type])}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>
      </div>
      <div className="grid gap-1.5">
        <Label htmlFor={instructionsId}>{t("playground.systemOne.systemOneForm.instructions")}</Label>
        <Textarea
          id={instructionsId}
          rows={2}
          value={question.instructions ?? ""}
          placeholder={t("playground.systemOne.systemOneForm.instructionsPlaceholder")}
          onChange={(event) => onChange({ ...question, instructions: event.target.value })}
        />
      </div>
      <CriteriaEditor question={question} onChange={onChange} />
    </fieldset>
  );
}

export default function SystemOneForm({ value, onChange, validation, onReset, modelInfo }: SystemOneFormProps) {
  const { t } = useTranslation();
  const stateId = useId();
  const form = useMemo(() => readForm(value), [value]);

  if (form === undefined) {
    return (
      <FormFrame validation={validation}>
        <p className="text-sm text-muted-foreground">{t("playground.systemOne.systemOneForm.unreadable")}</p>
        <Button variant="outline" className="w-fit" onClick={onReset}>
          {t("playground.systemOne.systemOneForm.resetToExample")}
        </Button>
      </FormFrame>
    );
  }

  const questions = form.questions ?? {};
  const names = Object.keys(questions);
  const images = form.images ?? [];
  const audio = form.audio ?? [];
  const videos = form.videos ?? [];
  const imageLimits = resolveImageLimits(modelInfo?.providers);
  const showAudio = Boolean(modelInfo?.supports_audio_input) || audio.length > 0;
  const showVideos = Boolean(modelInfo?.supports_video_input) || videos.length > 0;
  const write = (next: FormPayload) => onChange(JSON.stringify(next, null, 2));
  const writeQuestions = (next: Record<string, FormQuestion>) => write({ ...form, questions: next });
  const updateMedia = (field: "images" | "audio" | "videos", updater: (current: readonly string[]) => string[]) =>
    onChange((raw) => {
      const latest = readForm(raw);
      if (latest === undefined) {
        return raw;
      }
      return JSON.stringify(withMediaField(latest, field, updater(latest[field] ?? [])), null, 2);
    });

  return (
    <FormFrame validation={validation}>
      <div className="grid gap-1.5">
        <Label htmlFor={stateId}>{t("playground.systemOne.systemOneForm.input")}</Label>
        <p className="text-xs text-muted-foreground">{t("playground.systemOne.systemOneForm.inputHint")}</p>
        <Textarea
          id={stateId}
          rows={4}
          value={form.state ?? ""}
          placeholder={t("playground.systemOne.systemOneForm.inputPlaceholder")}
          onChange={(event) => write({ ...form, state: event.target.value })}
        />
        <ImageAttachments images={images} limits={imageLimits} onChange={(updater) => updateMedia("images", updater)} />
        {showAudio && (
          <ClipAttachments
            kind="audio"
            clips={audio}
            maxClips={MAX_AUDIO_CLIPS}
            onChange={(updater) => updateMedia("audio", updater)}
          />
        )}
        {showVideos && (
          <ClipAttachments
            kind="video"
            clips={videos}
            maxClips={MAX_VIDEO_CLIPS}
            onChange={(updater) => updateMedia("videos", updater)}
          />
        )}
      </div>
      {Object.entries(questions).map(([name, question], index) => (
        <QuestionCard
          key={index}
          name={name}
          index={index}
          question={question}
          taken={names}
          onChange={(next) => writeQuestions({ ...questions, [name]: next })}
          onRename={(next) => writeQuestions(renameKey(questions, name, next))}
          onRemove={() => writeQuestions(withoutKey(questions, name))}
        />
      ))}
      <AddButton onClick={() => writeQuestions({ ...questions, [freeName(names, "question")]: blankQuestion() })}>
        {t("playground.systemOne.systemOneForm.addQuestion")}
      </AddButton>
    </FormFrame>
  );
}
