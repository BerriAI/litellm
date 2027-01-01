import rule from "../../scripts/eslint-rules/no-form-write-in-effect.mjs";
import { typedFile, typedRuleTester } from "./typed-rule-tester";

const inForm = (body: string, setup = "") => ({
  filename: typedFile,
  code: `
import React, { useCallback, useEffect, useLayoutEffect } from "react";
import { type ControllerRenderProps, useFieldArray, useForm, type UseFormReturn } from "react-hook-form";
type Values = { name: string; rows: { key: string }[] };
declare const load: () => Promise<Values>;
declare const record: Values;
${setup}
export function Form() {
  const form = useForm<Values>();
  ${body}
}`,
});

const write = (method: string) => [{ messageId: "write", data: { method } }];
const setValue = write("setValue");
const reset = [{ messageId: "reset" }];
const debounced = `declare const useDebouncedEffect: (run: () => void, deps: unknown[]) => void;`;

typedRuleTester.run("no-form-write-in-effect", rule as never, {
  valid: [
    inForm(`return <button onClick={() => form.setValue("name", "a", { shouldDirty: true })} />;`),
    inForm(`const discard = () => form.reset(record); return <button onClick={discard} />;`),
    inForm(`useEffect(() => { form.reset(record, { keepDirtyValues: true }); }, [form]);`),
    inForm(`useEffect(() => { form.clearErrors(); void form.trigger(); }, [form]);`),
    inForm(`const save = () => form.reset(record); useEffect(() => {}, [save]); return save;`),
    inForm(`useEffect(() => { reset(); }, []);`, `declare const reset: () => void;`),
    inForm(`const save = () => form.setValue("name", "a"); useEffect(() => { void load(); }, [save]); return save;`),
    inForm(`useForm<Values>({ values: record, resetOptions: { keepDirtyValues: true } });`),
    inForm(`useForm<Values>({ defaultValues: record });`),
    inForm(`useQuery({ values: record });`, `declare const useQuery: (options: { values: Values }) => void;`),
    inForm(`useEffect(() => onChange, []);`, `declare const onChange: () => void;`),
    inForm(
      "",
      `import type { OnChangeFn, PaginationState } from "@tanstack/react-table";
export const useClamp = (onChange: OnChangeFn<PaginationState>) => {
  useEffect(() => onChange({ pageIndex: 0, pageSize: 10 }), [onChange]);
};`,
    ),
    inForm(`useWarmup(() => form.reset(record));`, `declare const useWarmup: (run: () => void) => void;`),
  ],
  invalid: [
    { ...inForm(`useEffect(() => { form.setValue("name", "a"); }, [form]);`), errors: setValue },
    {
      ...inForm(`useEffect(() => { form.setValue("name", "a", { shouldDirty: true }); }, [form]);`),
      errors: setValue,
    },
    {
      ...inForm(`useEffect(() => { form.setValues({ name: "a" }); }, [form]);`),
      errors: [{ messageId: "write", data: { method: "setValues" } }],
    },
    { ...inForm(`useLayoutEffect(() => { form.reset(record); }, [form]);`), errors: reset },
    { ...inForm(`React.useEffect(() => form.reset(record), [form]);`), errors: reset },
    { ...inForm(`useEffect(() => { form.reset(record, { keepDirtyValues: false }); }, [form]);`), errors: reset },
    { ...inForm(`useEffect(() => { void load().then((saved) => form.reset(saved)); }, [form]);`), errors: reset },
    {
      ...inForm(`const { reset: replace } = form; useEffect(() => { replace(record); }, [replace]);`),
      errors: reset,
    },
    {
      ...inForm(`const refresh = async () => form.reset(await load()); useEffect(() => { void refresh(); }, []);`),
      errors: reset,
    },
    {
      ...inForm(`async function refresh() { form.reset(await load()); } useEffect(() => { void refresh(); }, []);`),
      errors: reset,
    },
    {
      ...inForm(
        `const refresh = useCallback(() => form.reset(record), [form]); useEffect(() => refresh(), [refresh]);`,
      ),
      errors: reset,
    },
    {
      ...inForm(
        `const apply = (saved: Values) => form.reset(saved); useEffect(() => { void load().then(apply); }, []);`,
      ),
      errors: reset,
    },
    { ...inForm(`const refresh = () => form.reset(record); useEffect(refresh, []);`), errors: reset },
    {
      ...inForm(
        `useEffect(() => fill(form), [form]);`,
        `const fill = (target: UseFormReturn<Values>) => target.setValue("name", "a");`,
      ),
      errors: setValue,
    },
    {
      ...inForm(`useEffect(() => { form.resetField("name", { defaultValue: record.name }); }, [form]);`),
      errors: write("resetField"),
    },
    { ...inForm(`useEffect(() => form.resetDefaultValues(record), [form]);`), errors: write("resetDefaultValues") },
    { ...inForm(`useEffect(() => { void load().then(form.reset); }, [form]);`), errors: reset },
    { ...inForm(`useDebouncedEffect(() => form.reset(record), []);`, debounced), errors: reset },
    {
      ...inForm(`const { fields, append } = useFieldArray({ control: form.control, name: "rows" });
  useEffect(() => { if (fields.length === 0) append({ key: "" }); }, [fields.length, append]);`),
      errors: write("append"),
    },
    {
      ...inForm(
        "",
        `export const Input = ({ field }: { field: ControllerRenderProps<Values, "name"> }) => {
  useEffect(() => { if (!field.value) field.onChange("a"); }, [field]);
};`,
      ),
      errors: write("onChange"),
    },
    {
      ...inForm(
        "",
        `export const Pick = (props: { onValueChange: (next: string) => void }) => {
  useEffect(() => props.onValueChange("a"), [props]);
};`,
      ),
      errors: write("onValueChange"),
    },
    {
      ...inForm(
        `const write = () => form.setValue("name", "a"); const pick = () => write(); useEffect(() => pick(), []);`,
      ),
      errors: setValue,
    },
    {
      ...inForm(
        `const { fill } = useFill(form); useEffect(() => fill("a"), [fill]);`,
        `const useFill = (target: UseFormReturn<Values>) => ({ fill: (name: string) => target.setValue("name", name) });`,
      ),
      errors: setValue,
    },
    {
      ...inForm(`const run = async () => form.reset(await load()); useEffect(() => { void run(); void run(); }, []);`),
      errors: reset,
    },
    {
      ...inForm(`useEffect(() => { const run = async () => form.reset(await load()); void run(); }, []);`),
      errors: reset,
    },
    { ...inForm(`useForm<Values>({ defaultValues: record, values: record });`), errors: [{ messageId: "values" }] },
  ],
});
