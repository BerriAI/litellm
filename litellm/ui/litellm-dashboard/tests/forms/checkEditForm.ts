import { get } from "react-hook-form";
import { expect, it } from "vitest";

import { allFields, changedFields, type EditFormFields, openValues, requestBody } from "@/lib/forms/editForm";

const cleared = (value: unknown) => {
  if (Array.isArray(value)) return [];
  return typeof value === "string" ? "" : {};
};

/** The promises every edit form makes. `record` is a stored record with a value for every field. */
export const checkEditForm = (fields: EditFormFields, record: object) => {
  const opened = openValues(fields, record);
  const named = allFields(fields);

  it("has a sample record with a value for every field", () => {
    expect(named.filter(([, { path }]) => get(record, path) == null).map(([name]) => name)).toEqual([]);
  });

  it("sends nothing when nothing differs, even if every field was touched", () => {
    expect(changedFields(fields, record, opened, () => true)).toEqual([]);
  });

  it.each(named)("sends %s back as it is stored", (name, { path, codec }) => {
    expect(codec.decode(get(opened, name))).toEqual(get(record, path));
  });

  it.each(named)("sends %s when it is emptied", (name, { path }) => {
    const [root, member] = name.split(".");
    const empty = cleared(get(opened, name));
    const values = {
      ...opened,
      [root]: member === undefined ? empty : { ...(get(opened, root) as object), [member]: empty },
    };
    const body = requestBody(
      changedFields(fields, record, values, () => true),
      values,
    );
    expect(body).toHaveProperty(path);
    expect(get(body, path)).not.toEqual(get(record, path));
  });
};
