import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { toast } from "sonner";

import { englishName, Locales, nativeName } from "@/i18n/languages";

import LanguageField from "./LanguageField";

const locales: Locales = new Map([
  ["ja", async () => ({})],
  ["es", async () => ({})],
]);

const renderField = (fieldLocales: Locales) => {
  const store = { read: () => null, write: vi.fn() };
  const reload = vi.fn();
  const save = vi.fn().mockResolvedValue({ language: "ja" });
  const view = render(
    <LanguageField accessToken="token" save={save} locales={fieldLocales} store={store} reload={reload} />,
  );
  return { ...view, store, reload, save };
};

describe("LanguageField", () => {
  it("stays hidden while English is the only language", () => {
    const { container } = renderField(new Map());

    expect(container).toBeEmptyDOMElement();
  });

  it("lists each language by its own name with the English name beside it", async () => {
    renderField(locales);
    expect(screen.getByRole("combobox", { name: /Language/ })).toHaveTextContent(nativeName("en"));

    await userEvent.click(screen.getByRole("combobox", { name: /Language/ }));

    const japanese = await screen.findByRole("option", { name: new RegExp(nativeName("ja")) });
    expect(japanese).toHaveTextContent(englishName("ja"));
    expect(screen.getByRole("option", { name: new RegExp(nativeName("es")) })).toHaveTextContent(englishName("es"));
    expect(screen.getByRole("option", { name: nativeName("en") })).toBeInTheDocument();
  });

  it("links the fallback note to where translations live", () => {
    renderField(locales);

    expect(screen.getByRole("link", { name: "Help translate" })).toHaveAttribute(
      "href",
      expect.stringContaining("litellm/ui/litellm-dashboard/src/i18n/locales"),
    );
  });

  it("saves the chosen language and reloads the page", async () => {
    const { store, reload, save } = renderField(locales);

    await userEvent.click(screen.getByRole("combobox", { name: /Language/ }));
    await userEvent.click(await screen.findByRole("option", { name: new RegExp(nativeName("ja")) }));

    expect(save).toHaveBeenCalledWith("token", "ja");
    expect(store.write).toHaveBeenCalledWith("ja");
    expect(reload).toHaveBeenCalledTimes(1);
  });

  it("keeps the current language when saving fails", async () => {
    const { store, reload, save } = renderField(locales);
    const errorToast = vi.spyOn(toast, "error");
    save.mockRejectedValueOnce(new Error("offline"));

    await userEvent.click(screen.getByRole("combobox", { name: /Language/ }));
    await userEvent.click(await screen.findByRole("option", { name: new RegExp(nativeName("ja")) }));

    expect(store.write).not.toHaveBeenCalled();
    expect(reload).not.toHaveBeenCalled();
    expect(errorToast).toHaveBeenCalledWith("Could not save the language. Please try again.");
    errorToast.mockRestore();
  });

  it("does nothing when the current language is picked again", async () => {
    const { store, reload } = renderField(locales);

    await userEvent.click(screen.getByRole("combobox", { name: /Language/ }));
    await userEvent.click(await screen.findByRole("option", { name: nativeName("en") }));

    expect(store.write).not.toHaveBeenCalled();
    expect(reload).not.toHaveBeenCalled();
  });
});
