import { hashKey } from "@tanstack/react-query";
import { type FieldPathByValue, type FieldValues, get, set } from "react-hook-form";
import { z } from "zod";

import i18n from "@/i18n/i18n";

/** One input of an edit form: where its value lives in the record, and how to read and write it. */
export interface Field<Input = any, Body = any> {
  readonly kind: "field";
  readonly path: string;
  readonly codec: z.ZodType<unknown, Input>;
  readonly rule: z.ZodType;
  readonly body?: Body;
}

/** Fields the server reads together, so an edit to one sends them all. */
export interface Group<Fields extends Record<string, Field> = Record<string, Field>, Body = any> {
  readonly kind: "group";
  readonly fields: Fields;
  readonly body?: Body;
}

export type EditFormFields = Record<string, Field | Group>;
export type ValuesOf<Fields extends EditFormFields> = {
  [Name in keyof Fields]: Fields[Name] extends Group<infer Inner>
    ? ValuesOf<Inner>
    : Fields[Name] extends Field<infer Input>
      ? Input
      : never;
};
export type BodyOf<Fields extends EditFormFields> = NonNullable<Fields[keyof Fields]["body"]>;
export type IsEdited = (name: string) => boolean;
export type NamedField = readonly [name: string, field: Field];

interface Options {
  rule?: z.ZodType;
}

const textCodec = z.codec(z.string(), z.string().nullish(), {
  decode: (text) => text,
  encode: (stored) => stored ?? "",
});
const choiceCodec = z.codec(z.string(), z.string().nullish(), {
  decode: (choice) => choice || null,
  encode: (stored) => stored ?? "",
});
const numberCodec = z.codec(z.string(), z.number().nullish(), {
  decode: (text) => (text.trim() === "" ? null : Number(text)),
  encode: (stored) => stored?.toString() ?? "",
});
const limitCodec = z.codec(z.string().nullable(), z.number().nullish(), {
  decode: (text) => (text === null ? null : Number(text)),
  encode: (stored) => stored?.toString() ?? null,
});
const listCodec = z.codec(z.array(z.string()), z.array(z.string()).nullish(), {
  decode: (items) => items,
  encode: (stored) => stored ?? [],
});
const mapCodec = z.codec(
  z.record(z.string(), z.array(z.string())),
  z.record(z.string(), z.array(z.string())).nullish(),
  {
    decode: (map) => map,
    encode: (stored) => stored ?? {},
  },
);
const filled = (value: unknown) => (value && Object.keys(value).length > 0 ? value : null);
const jsonCodec = z.codec(z.string(), z.unknown(), {
  decode: (text) => (text.trim() === "" ? null : filled(JSON.parse(text))),
  encode: (stored) => (filled(stored) ? JSON.stringify(stored, null, 2) : ""),
});

const isJsonObject = (text: string) => {
  try {
    const parsed: unknown = JSON.parse(text);
    return typeof parsed === "object" && parsed !== null && !Array.isArray(parsed);
  } catch {
    return false;
  }
};
const jsonRule = z.string().refine((text) => text.trim() === "" || isJsonObject(text), {
  error: () => i18n.t("editForm.invalidJson"),
});

/** The kinds of field a form can declare. `Body` is the update request, so a wrong path or type does not compile. */
export const kindsFor = <Body extends FieldValues>() => {
  type At<Value> = FieldPathByValue<Body, Value>;
  const field = <Input>(
    path: string,
    codec: z.ZodType<unknown, Input>,
    rule: z.ZodType = z.any(),
  ): Field<Input, Body> => ({
    kind: "field",
    path,
    codec,
    rule,
  });
  return {
    text: (path: At<string | null | undefined>, { rule }: Options = {}) => field(path, textCodec, rule),
    /** One of a set of options. No choice is sent as null. */
    choice: (path: At<string | null | undefined>, { rule }: Options = {}) => field(path, choiceCodec, rule),
    /** A number input. Empty is sent as null. */
    number: (path: At<number | null | undefined>, { rule }: Options = {}) => field(path, numberCodec, rule),
    /** A number input beside an "unlimited" box. The box is null, so an empty input can still be an error. */
    limit: (path: At<number | null | undefined>, { rule }: Options = {}) => field(path, limitCodec, rule),
    list: (path: At<string[] | null | undefined>, { rule }: Options = {}) => field(path, listCodec, rule),
    listsByKey: (path: At<Record<string, string[]> | null | undefined>, { rule }: Options = {}) =>
      field(path, mapCodec, rule),
    /** A JSON text box holding an object. Empty is sent as null. */
    json: (path: At<Record<string, unknown> | null | undefined>) => field(path, jsonCodec, jsonRule),
    using: <Input, Stored>(path: At<Stored>, codec: z.ZodType<Stored, Input>, { rule }: Options = {}) =>
      field(path, codec, rule),
    together: <Fields extends Record<string, Field<any, Body>>>(fields: Fields): Group<Fields, Body> => ({
      kind: "group",
      fields,
    }),
  };
};

export const same = (a: unknown, b: unknown) => hashKey([{ value: a }]) === hashKey([{ value: b }]);

const mapFields = <Result>(fields: EditFormFields, map: (field: Field) => Result) =>
  Object.fromEntries(
    Object.entries(fields).map(([name, field]) => [
      name,
      field.kind === "field"
        ? map(field)
        : Object.fromEntries(Object.entries(field.fields).map(([key, inner]) => [key, map(inner)])),
    ]),
  );

const membersOf = (name: string, field: Field | Group): NamedField[] =>
  field.kind === "field"
    ? [[name, field]]
    : Object.entries(field.fields).map(([key, inner]): NamedField => [`${name}.${key}`, inner]);

export const allFields = (fields: EditFormFields) =>
  Object.entries(fields).flatMap(([name, field]) => membersOf(name, field));

/** A stored value the input cannot show opens empty, and is kept because an untouched field is not sent. */
const shown = (codec: z.ZodType, stored: unknown) => {
  const read = z.safeEncode(codec, stored);
  return read.success ? read.data : z.encode(codec, undefined);
};

export const openValues = <Fields extends EditFormFields>(fields: Fields, record: unknown) =>
  mapFields(fields, ({ path, codec }) => shown(codec, get(record, path))) as ValuesOf<Fields>;

const editedOnly = (fields: EditFormFields, isEdited: IsEdited): EditFormFields =>
  Object.fromEntries(Object.entries(fields).filter(([name]) => isEdited(name)));

/** Only edited fields are checked, so a stored value that breaks a newer rule does not block another edit. */
export const rulesFor = (fields: EditFormFields, isEdited: IsEdited) =>
  z.object(
    Object.fromEntries(
      Object.entries(mapFields(editedOnly(fields, isEdited), ({ rule }) => rule)).map(([name, rule]) => [
        name,
        rule instanceof z.ZodType ? rule : z.object(rule),
      ]),
    ),
  );

export const valueToSend = (values: object, [name, { codec }]: NamedField) => z.decode(codec, get(values, name));

export const changedFields = (fields: EditFormFields, record: unknown, values: object, isEdited: IsEdited) => {
  const opened = openValues(fields, record);
  return Object.entries(editedOnly(fields, isEdited))
    .map(([name, field]) => membersOf(name, field))
    .filter((members) => members.some((field) => !same(valueToSend(opened, field), valueToSend(values, field))))
    .flat();
};

export const requestBody = (changed: readonly NamedField[], values: object): FieldValues => {
  const body: FieldValues = {};
  changed.forEach((field) => set(body, field[1].path, valueToSend(values, field)));
  return body;
};
