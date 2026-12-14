import { z } from "zod";
import { openAIDecisionsRequestSchema } from "./openAIDecisions";
import { parseJson } from "./validatePayload";

const questionFields = { name: z.string().nullish(), instructions: z.string().optional() };
const choiceFields = { value: z.union([z.string(), z.boolean()]), description: z.string().nullish() };
const levelFields = { label: z.string(), description: z.string().nullish() };
const formQuestion = z.discriminatedUnion("type", [
  z.looseObject({ ...questionFields, type: z.literal("predicate") }),
  z.looseObject({
    ...questionFields,
    type: z.literal("choice"),
    choices: z.array(z.looseObject(choiceFields)).optional(),
  }),
  z.looseObject({
    ...questionFields,
    type: z.literal("score"),
    levels: z.array(z.looseObject(levelFields)).optional(),
  }),
]);
const formPayload = z.looseObject({
  input: openAIDecisionsRequestSchema.shape.input.optional(),
  questions: z.array(formQuestion).optional(),
  safety_identifier: z.string().nullish(),
});

export type DecisionsFormPayload = z.infer<typeof formPayload>;
export type DecisionsFormQuestion = z.infer<typeof formQuestion>;
export type DecisionsQuestionType = DecisionsFormQuestion["type"];

const formPayloadInInputOrder = z.custom<DecisionsFormPayload>((value) => formPayload.safeParse(value).success);

export function readDecisionsForm(raw: string): DecisionsFormPayload | undefined {
  const json = parseJson(raw);
  return json.ok ? formPayloadInInputOrder.safeParse(json.value).data : undefined;
}

export type EditableDecisionsInput =
  | { editable: true; text: string; images: string[] }
  | { editable: false };

export function readEditableInput(input: DecisionsFormPayload["input"]): EditableDecisionsInput {
  if (input === undefined) {
    return { editable: true, text: "", images: [] };
  }
  if (typeof input === "string") {
    return { editable: true, text: input, images: [] };
  }
  if (input.length !== 1) {
    return { editable: false };
  }
  const [message] = input;
  if (message.role !== undefined && message.role !== "user") {
    return { editable: false };
  }
  if (typeof message.content === "string") {
    return { editable: true, text: message.content, images: [] };
  }
  const texts: string[] = [];
  const images: string[] = [];
  for (const part of message.content) {
    if (part.type === "input_text") {
      texts.push(part.text);
    } else if (part.type === "input_image" && part.detail == null) {
      images.push(part.image_url);
    } else {
      return { editable: false };
    }
  }
  if (texts.length > 1) {
    return { editable: false };
  }
  return { editable: true, text: texts[0] ?? "", images };
}

export function writeEditableInput(
  text: string,
  images: readonly string[],
): NonNullable<DecisionsFormPayload["input"]> {
  if (images.length === 0) {
    return text;
  }
  return [
    {
      role: "user",
      type: "message",
      content: [
        ...(text !== "" ? [{ type: "input_text" as const, text }] : []),
        ...images.map((image_url) => ({ type: "input_image" as const, image_url })),
      ],
    },
  ];
}

export function retypeDecisionQuestion(
  question: DecisionsFormQuestion,
  type: DecisionsQuestionType,
): DecisionsFormQuestion {
  if (question.type === type) {
    return question;
  }
  const { type: _type, choices: _choices, levels: _levels, ...rest } = question;
  switch (type) {
    case "predicate":
      return { ...rest, type };
    case "choice":
      return { ...rest, type, choices: [{ value: "option_1" }, { value: "option_2" }] };
    case "score":
      return { ...rest, type, levels: [{ label: "0" }, { label: "1" }] };
  }
}
