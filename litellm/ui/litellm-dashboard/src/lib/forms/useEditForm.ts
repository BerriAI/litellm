import { zodResolver } from "@hookform/resolvers/zod";
import { type BaseSyntheticEvent, useRef, useState } from "react";
import { type FieldPath, get, type Resolver, useForm, type UseFormReturn } from "react-hook-form";
import { useTranslation } from "react-i18next";

import {
  allFields,
  type BodyOf,
  changedFields,
  type EditFormFields,
  type IsEdited,
  type NamedField,
  openValues,
  requestBody,
  rulesFor,
  same,
  type ValuesOf,
  valueToSend,
} from "./editForm";

export interface EditFormOptions<Record, Body> {
  /** Sends the changes and returns the record as the server now has it. */
  save: (changes: Partial<Body>) => Promise<Record>;
  onSaved: () => void;
}

/**
 * Edits a stored record. Saving sends only the fields the person changed. The draft survives a refresh of `latest`,
 * and an edit stays in the form when someone else changed the same field or the server did not store it.
 */
export const useEditForm = <Fields extends EditFormFields, Record>(
  fields: Fields,
  latest: Record,
  { save, onSaved }: EditFormOptions<Record, BodyOf<Fields>>,
) => {
  const { t } = useTranslation();
  type Values = ValuesOf<Fields>;
  type Name = FieldPath<Values>;
  const [opened, setOpened] = useState(latest);
  const [newest, setNewest] = useState({ record: latest, latest });
  if (!same(newest.latest, latest)) setNewest({ record: latest, latest });
  const isSaving = useRef(false);

  const isEdited: IsEdited = (name) => form.getFieldState(name as Name).isDirty;
  const resolver: Resolver<Values> = (values, context, options) =>
    (zodResolver(rulesFor(fields, isEdited)) as unknown as Resolver<Values>)(values, context, options);
  const form: UseFormReturn<Values> = useForm<Values>({
    defaultValues: openValues(fields, opened) as never,
    resolver,
  });
  // React Hook Form tracks dirtyFields only while something reads it, and only for registered fields.
  void form.formState.dirtyFields;
  allFields(fields).forEach(([name]) => form.register(name as Name));

  const showRecord = (record: Record, keepsDraft: IsEdited) => {
    const values = openValues(fields, record);
    allFields(fields).forEach(([field]) => {
      const name = field as Name;
      const draft = keepsDraft(name) ? { value: form.getValues(name) } : null;
      form.resetField(name, { defaultValue: get(values, name) });
      if (draft) form.setValue(name, draft.value, { shouldDirty: true });
    });
    setOpened(record);
  };

  const flag = (flagged: readonly NamedField[], message: string) =>
    flagged.forEach(([name]) => form.setError(name as Name, { type: "server", message }));

  const send = async () => {
    const draft = structuredClone(form.getValues());
    const changed = changedFields(fields, opened, draft, isEdited);
    if (changed.length === 0) return;

    const stored = (record: Record, field: NamedField) => valueToSend(openValues(fields, record), field);
    const differsFromDraft = (record: Record) =>
      changed.filter((field) => !same(stored(record, field), valueToSend(draft, field)));
    const isChanged: IsEdited = (name) => changed.some(([changedName]) => changedName === name);

    const changedElsewhere = differsFromDraft(newest.record).filter(
      (field) => !same(stored(newest.record, field), stored(opened, field)),
    );
    if (changedElsewhere.length > 0) {
      showRecord(newest.record, (name) => isChanged(name) && isEdited(name));
      return flag(changedElsewhere, t("editForm.changedElsewhere"));
    }

    const record = await save(requestBody(changed, draft) as Partial<BodyOf<Fields>>);
    const notStored = differsFromDraft(record);
    const isNotStored: IsEdited = (name) => notStored.some(([lost]) => lost === name);
    const isTypedSince: IsEdited = (name) =>
      (isChanged(name) || isEdited(name)) && !same(form.getValues(name as Name), get(draft, name));
    showRecord(record, (name) => isNotStored(name) || isTypedSince(name));
    setNewest((now) => (now === newest ? { ...now, record } : now));
    if (notStored.length > 0) return flag(notStored, t("editForm.notStored"));
    onSaved();
  };

  const sendOnce = async () => {
    if (isSaving.current) return;
    isSaving.current = true;
    try {
      await send();
    } catch (error) {
      form.setError("root.server", { message: error instanceof Error ? error.message : t("editForm.failed") });
    } finally {
      isSaving.current = false;
    }
  };
  const submit = (event?: BaseSyntheticEvent) => form.handleSubmit(sendOnce)(event);

  return { form, submit };
};
