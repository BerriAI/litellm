import rule from "../../scripts/eslint-rules/require-should-dirty.mjs";
import { typedFile, typedRuleTester } from "./typed-rule-tester";

const inForm = (body: string, setup = "") => ({
  filename: typedFile,
  code: `
import { useCallback, useEffect, useRef } from "react";
import { useForm, useFormContext, type UseFormReturn, type UseFormSetValue } from "react-hook-form";
type Values = { name: string; tags: string[] };
type Loose = (name: "name", value: string) => void;
declare const edited: boolean;
${setup}
export function Form() {
  const form = useForm<Values>();
  ${body}
}`,
});

const missing = [{ messageId: "missing" }];
const retyped = [{ messageId: "retyped" }];

typedRuleTester.run("require-should-dirty", rule as never, {
  valid: [
    inForm(`form.setValue("name", "a", { shouldDirty: true });`),
    inForm(`form.setValue("name", "a", { shouldValidate: true, shouldDirty: true });`),
    inForm(`const { setValue: setName } = form; setName("name", "a", { shouldDirty: true });`),
    inForm(`form.setValue("name", "a", DIRTY);`, `const DIRTY = { shouldDirty: true } as const;`),
    inForm(
      `form.setValue("name", "a", { ...DIRTY, shouldValidate: true });`,
      `const DIRTY = { shouldDirty: true } as const;`,
    ),
    inForm(`form.reset({ name: "a", tags: [] }); form.resetField("name", { defaultValue: "a" });`),
    inForm(`setValue("name", "a");`, `declare const setValue: (key: string, value: string) => void;`),
    inForm(`store.setValue("name", "a");`, `declare const store: { setValue(key: string, value: string): void };`),
    inForm(`useEffect(() => { form.setValue("name", "a"); }, [form]);`),
    inForm(`return <Child write={form.setValue} />;`, `const Child = (p: { write: UseFormSetValue<Values> }) => null;`),
    inForm(`const { setValue } = form; useEffect(() => {}, [setValue, form.setValue]);`),
    inForm(`const latest = useRef(form.setValue); return latest;`),
  ],
  invalid: [
    {
      ...inForm(`form.setValue("name", "a");`),
      errors: [
        {
          messageId: "missing",
          suggestions: [
            {
              messageId: "addOption",
              output: inForm(`form.setValue("name", "a", { shouldDirty: true });`).code,
            },
          ],
        },
      ],
    },
    { ...inForm(`form.setValue("name", "a", { shouldValidate: true });`), errors: missing },
    { ...inForm(`form.setValue("name", "a", { shouldDirty: false });`), errors: missing },
    { ...inForm(`form.setValue("name", "a", { shouldDirty: edited });`), errors: missing },
    {
      ...inForm(
        `form.setValue("name", "a", { shouldDirty: true, ...CLEAN });`,
        `const CLEAN = { shouldDirty: false };`,
      ),
      errors: missing,
    },
    { ...inForm(`form.setValue("name", "a", WIDE);`, `const WIDE = { shouldDirty: true };`), errors: missing },
    {
      ...inForm(`const { setValue: setName } = form; setName("name", "a");`),
      errors: [{ messageId: "missing", suggestions: 1 }],
    },
    {
      ...inForm("", `export const Child = (p: { form: UseFormReturn<Values> }) => p.form.setValue("name", "a");`),
      errors: [{ messageId: "missing", suggestions: 1 }],
    },
    {
      ...inForm("", `export const clear = (write: UseFormSetValue<Values>) => write("name", "");`),
      errors: [{ messageId: "missing", suggestions: 1 }],
    },
    {
      ...inForm(
        "",
        `export const clear = (form?: Pick<UseFormReturn<Values>, "setValue">) => form?.setValue("name", "");`,
      ),
      errors: [{ messageId: "missing", suggestions: 1 }],
    },
    {
      ...inForm(`useFormContext<Values>().setValue("tags", []);`),
      errors: [{ messageId: "missing", suggestions: 1 }],
    },
    {
      ...inForm(
        `const onPick = useCallback(() => form.setValue("name", "a"), [form]); return <button onClick={onPick} />;`,
      ),
      errors: [{ messageId: "missing", suggestions: 1 }],
    },
    { ...inForm(`form.setValues({ name: "a" }, { shouldDirty: true });`), errors: [{ messageId: "setValues" }] },
    {
      ...inForm(`return <Child setValue={form.setValue} />;`, `const Child = (p: { setValue: Loose }) => null;`),
      errors: retyped,
    },
    {
      ...inForm(
        `const { setValue } = form; return <Child setValue={setValue} />;`,
        `const Child = (p: { setValue: Loose }) => null;`,
      ),
      errors: retyped,
    },
    { ...inForm(`(form.setValue as Loose)("name", "a");`), errors: retyped },
    { ...inForm(`(form.setValue as any)("name", "a");`), errors: retyped },
    {
      ...inForm(`const write = () => form.setValue("name", "a"); useEffect(write, []); return write;`),
      errors: [{ messageId: "missing", suggestions: 1 }],
    },
  ],
});
