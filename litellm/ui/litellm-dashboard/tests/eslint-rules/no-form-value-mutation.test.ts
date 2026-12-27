import rule from "../../scripts/eslint-rules/no-form-value-mutation.mjs";
import { typedFile, typedRuleTester } from "./typed-rule-tester";

const inForm = (body: string, setup = "") => ({
  filename: typedFile,
  code: `
import { Controller, useForm, useWatch } from "react-hook-form";
type Values = { tags: string[]; perms: Record<string, string[]>; rows: { key: string }[] };
${setup}
export function Form() {
  const form = useForm<Values>();
  ${body}
}`,
});
const inController = (param: string, body: string) =>
  inForm(`return <Controller control={form.control} name="tags" render={(${param}) => { ${body} return <i />; }} />;`);

const errors = [{ messageId: "mutation" }];

typedRuleTester.run("no-form-value-mutation", rule as never, {
  valid: [
    inForm(`const next = [...form.getValues("tags")]; next.push("a");`),
    inForm(`form.getValues("tags").filter(Boolean).sort();`),
    inForm(`const { perms } = structuredClone(form.getValues()); perms.git = [];`),
    inForm(`const list: string[] = []; list.push("a"); list[0] = "b"; delete list[0];`),
    inForm(`Object.assign({}, form.getValues());`),
    inForm(`const draft = { tags: form.getValues("tags") }; draft.tags = [];`),
    inForm("", `export const clear = (input: HTMLInputElement) => { input.value = ""; };`),
    inForm("", `export const sorted = ({ value }: { value: string[] }) => value.sort();`),
    inForm(
      "",
      `export const Page = (props: { page: { size: number }; onChange: () => void }) => { props.page.size = 1; };`,
    ),
    inController(`{ field }`, `field.onChange([...field.value, "a"]);`),
  ],
  invalid: [
    { ...inForm(`form.getValues("tags").push("a");`), errors },
    { ...inForm(`const { getValues } = form; getValues().tags.sort();`), errors },
    { ...inForm(`const tags = form.getValues("tags") ?? []; tags.splice(0, 1);`), errors },
    { ...inForm(`const { perms } = form.getValues(); perms.git = [];`), errors },
    { ...inForm(`const perms = form.watch("perms"); delete perms.git;`), errors },
    { ...inForm(`const rows = useWatch({ control: form.control, name: "rows" }); rows[0]!.key = "a";`), errors },
    { ...inForm(`const row = form.getValues("rows").find(Boolean); if (row) row.key = "a";`), errors },
    { ...inForm(`Object.assign(form.getValues("perms"), { git: [] });`), errors },
    { ...inController(`{ field }`, `field.value.push("a"); field.onChange(field.value);`), errors },
    { ...inController(`{ field: { value: tags, onChange } }`, `tags.push("a"); onChange(tags);`), errors },
    {
      ...inForm(
        "",
        `type Props = { value: string[]; onChange: (next: string[]) => void };
export const List = ({ value, onChange }: Props) => { value.push("a"); onChange(value); };`,
      ),
      errors,
    },
  ],
});
