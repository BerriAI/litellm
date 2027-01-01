import { act, renderHook, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { z } from "zod";

import i18n from "@/i18n/i18n";

import { kindsFor } from "./editForm";
import { useEditForm } from "./useEditForm";

interface Patch {
  alias?: string | null;
  tpm?: number | null;
  models?: string[];
  tools?: Record<string, string[]>;
  budget?: number | null;
  period?: string | null;
}
type Stored = Required<Patch>;
type Name = "alias" | "tpm" | "models" | "tools" | "money.budget" | "money.period";

const { text, choice, number, list, listsByKey, together } = kindsFor<Patch>();
const fields = {
  alias: text("alias"),
  tpm: number("tpm", { rule: z.string().regex(/^\d*$/, "whole number") }),
  models: list("models"),
  tools: listsByKey("tools"),
  money: together({ budget: number("budget"), period: choice("period") }),
};
const record: Stored = { alias: "a", tpm: 5, models: ["m"], tools: {}, budget: 10, period: "30d" };

const start = (respond: (stored: Stored) => Stored | Promise<Stored> = (stored) => stored) => {
  const db = { row: record };
  const save = vi.fn(async (patch: Patch) => {
    db.row = await respond({ ...db.row, ...patch } as Stored);
    return db.row;
  });
  const onSaved = vi.fn();
  const useSubject = (latest: Stored) => {
    const edit = useEditForm(fields, latest, { save, onSaved });
    return { ...edit, isDirty: edit.form.formState.isDirty };
  };
  const view = renderHook(({ latest }) => useSubject(latest), { initialProps: { latest: record } });
  const form = () => view.result.current.form;
  return {
    save,
    onSaved,
    form,
    isDirty: () => view.result.current.isDirty,
    type: (name: Name, value: unknown) =>
      act(() => form().setValue(name, value as never, { shouldDirty: true, shouldValidate: false })),
    submit: () => act(() => view.result.current.submit()),
    submitting: () => view.result.current.submit(),
    refresh: (latest: Stored) => view.rerender({ latest }),
    error: (name: Name | "root.server") => form().getFieldState(name as Name).error?.message,
  };
};

describe("useEditForm", () => {
  it("sends one edited field, then only the next edit", async () => {
    const edit = start();
    edit.type("alias", "b");
    await edit.submit();
    edit.type("tpm", "7");
    await edit.submit();
    expect(edit.save.mock.calls).toEqual([[{ alias: "b" }], [{ tpm: 7 }]]);
    expect(edit.onSaved).toHaveBeenCalledTimes(2);
    expect(edit.isDirty()).toBe(false);
  });

  it("does not call the server when nothing changed", async () => {
    const edit = start();
    edit.type("alias", "b");
    edit.type("alias", "a");
    await edit.submit();
    expect(edit.save).not.toHaveBeenCalled();
    expect(edit.onSaved).not.toHaveBeenCalled();
  });

  it("does not send a value a widget wrote on load, beside a real edit", async () => {
    const edit = start();
    act(() => edit.form().setValue("models", ["written on load"]));
    edit.type("alias", "b");
    await edit.submit();
    expect(edit.save).toHaveBeenCalledWith({ alias: "b" });
  });

  it("sends an added empty list after another field is changed and put back", async () => {
    const edit = start();
    edit.type("tools", { server: [] });
    edit.type("alias", "b");
    edit.type("alias", "a");
    await edit.submit();
    expect(edit.save).toHaveBeenCalledWith({ tools: { server: [] } });
  });

  it("keeps the draft when the record is fetched again", async () => {
    const edit = start();
    edit.type("alias", "b");
    edit.refresh({ ...record, tpm: 9 });
    expect(edit.form().getValues("alias")).toBe("b");
    await edit.submit();
    expect(edit.save).toHaveBeenCalledWith({ alias: "b" });
  });

  it("stops once when someone else changed the same field, then saves the draft", async () => {
    const edit = start();
    edit.type("alias", "mine");
    edit.refresh({ ...record, alias: "theirs", tpm: 9 });
    await edit.submit();
    expect(edit.save).not.toHaveBeenCalled();
    expect(edit.error("alias")).toBe(i18n.t("editForm.changedElsewhere"));
    expect(edit.form().getValues()).toMatchObject({ alias: "mine", tpm: "9" });
    await edit.submit();
    expect(edit.save).toHaveBeenCalledWith({ alias: "mine" });
  });

  it("keeps their change to one field of a group when the draft changed the other", async () => {
    const edit = start();
    edit.type("money.budget", "20");
    edit.refresh({ ...record, period: "7d" });
    await edit.submit();
    expect(edit.save).not.toHaveBeenCalled();
    expect(edit.error("money.period")).toBe(i18n.t("editForm.changedElsewhere"));
    await edit.submit();
    expect(edit.save).toHaveBeenCalledWith({ budget: 20, period: "7d" });
  });

  it("notices a change by someone else that arrives while a save is running", async () => {
    let finish = () => {};
    const edit = start((stored) => new Promise((resolve) => (finish = () => resolve(stored))));
    edit.type("alias", "b");
    act(() => void edit.submitting());
    await waitFor(() => expect(edit.save).toHaveBeenCalledTimes(1));
    edit.type("tpm", "7");
    edit.refresh({ ...record, alias: "b", tpm: 9 });
    await act(async () => finish());
    await edit.submit();
    expect(edit.save).toHaveBeenCalledTimes(1);
    expect(edit.error("tpm")).toBe(i18n.t("editForm.changedElsewhere"));
  });

  it("says which field the server did not store, and keeps the edit", async () => {
    const edit = start((stored) => ({ ...stored, models: ["m"] }));
    edit.type("models", []);
    edit.type("alias", "b");
    await edit.submit();
    expect(edit.error("models")).toBe(i18n.t("editForm.notStored"));
    expect(edit.error("alias")).toBeUndefined();
    expect(edit.form().getValues("models")).toEqual([]);
    expect(edit.onSaved).not.toHaveBeenCalled();
    await edit.submit();
    expect(edit.save).toHaveBeenLastCalledWith({ models: [] });
  });

  it("shows why a save failed and keeps the edit", async () => {
    const edit = start(() => Promise.reject(new Error("no permission")));
    edit.type("alias", "b");
    await edit.submit();
    expect(edit.error("root.server")).toBe("no permission");
    expect(edit.form().getValues("alias")).toBe("b");
    expect(edit.isDirty()).toBe(true);
    expect(edit.onSaved).not.toHaveBeenCalled();
  });

  it("keeps what is typed during a save, and sends it with the next one", async () => {
    let finish = () => {};
    const edit = start((stored) => new Promise((resolve) => (finish = () => resolve(stored))));
    edit.type("alias", "b");
    let saving: Promise<void> = Promise.resolve();
    act(() => void (saving = edit.submitting()));
    await waitFor(() => expect(edit.save).toHaveBeenCalledTimes(1));
    edit.type("alias", "c");
    await act(async () => {
      finish();
      await saving;
    });
    expect(edit.form().getValues("alias")).toBe("c");
    act(() => void edit.submitting());
    await waitFor(() => expect(edit.save).toHaveBeenLastCalledWith({ alias: "c" }));
    await act(async () => finish());
  });

  it("sends one request when Save is pressed twice", async () => {
    let finish = () => {};
    const edit = start((stored) => new Promise((resolve) => (finish = () => resolve(stored))));
    edit.type("alias", "b");
    act(() => {
      void edit.submitting();
      void edit.submitting();
    });
    await waitFor(() => expect(edit.save).toHaveBeenCalled());
    await act(async () => finish());
    expect(edit.save).toHaveBeenCalledTimes(1);
  });

  it("refuses an edited value that breaks its rule", async () => {
    const edit = start();
    edit.type("tpm", "1.5");
    await edit.submit();
    expect(edit.error("tpm")).toBe("whole number");
    expect(edit.save).not.toHaveBeenCalled();
  });

  it("lets another field be saved while a stored value breaks its rule", async () => {
    const edit = start();
    edit.refresh({ ...record, tpm: 1.5 });
    edit.type("alias", "b");
    await edit.submit();
    expect(edit.save).toHaveBeenCalledWith({ alias: "b" });
  });
});
