import { render, screen } from "@testing-library/react";
import i18next from "i18next";
import { I18nextProvider, initReactI18next, useTranslation } from "react-i18next";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { browserLanguageStore } from "./languages";
import UserLanguageGate from "./UserLanguageGate";

const session = vi.hoisted(() => ({ accessToken: "session-1", passwordResetRequired: false }));
const api = vi.hoisted(() => ({ get: vi.fn(), save: vi.fn() }));
vi.mock("@/contexts/AuthContext", () => ({ useAuth: () => session }));
vi.mock("./userLanguage", () => ({ getUserLanguage: api.get, saveUserLanguage: api.save }));

function Language() {
  const { i18n } = useTranslation();
  return <span>{i18n.language}</span>;
}

function createLocale() {
  const instance = i18next.createInstance();
  const options = { lng: "en", fallbackLng: "en", resources: { en: { translation: {} } }, initAsync: false };
  void instance.use(initReactI18next).init(options);
  return instance;
}

describe("account language", () => {
  beforeEach(() => {
    session.accessToken = "session-1";
    session.passwordResetRequired = false;
    localStorage.clear();
    api.get.mockReset();
    api.save.mockReset().mockResolvedValue({});
  });
  afterEach(() => {
    localStorage.clear();
    document.documentElement.lang = "en";
  });

  it("restores each account's saved language after login", async () => {
    api.get.mockImplementation(async (token: string) => ({ language: token === "session-1" ? "pt-BR" : "en" }));
    const locale = createLocale();
    const tree = () => (
      <I18nextProvider i18n={locale}>
        <UserLanguageGate>
          <Language />
        </UserLanguageGate>
      </I18nextProvider>
    );
    const { rerender } = render(tree());
    expect(await screen.findByText("pt-BR")).toBeInTheDocument();
    expect(browserLanguageStore.read()).toBe("pt-BR");
    expect(document.documentElement.lang).toBe("pt-BR");

    session.accessToken = "session-2";
    rerender(tree());
    expect(await screen.findByText("en")).toBeInTheDocument();
    expect(browserLanguageStore.read()).toBe("en");
    expect(api.get).toHaveBeenLastCalledWith("session-2");
  });

  it("migrates the browser preference for an account without one", async () => {
    browserLanguageStore.write("pt-BR");
    api.get.mockResolvedValue({ language: null });
    render(
      <I18nextProvider i18n={createLocale()}>
        <UserLanguageGate>
          <Language />
        </UserLanguageGate>
      </I18nextProvider>,
    );
    expect(await screen.findByText("en")).toBeInTheDocument();
    expect(api.save).toHaveBeenCalledWith("session-1", "pt-BR");
  });
  it("does not block password reset or call the language API", async () => {
    session.passwordResetRequired = true;
    render(
      <I18nextProvider i18n={createLocale()}>
        <UserLanguageGate>
          <Language />
        </UserLanguageGate>
      </I18nextProvider>,
    );
    expect(screen.getByText("en")).toBeInTheDocument();
    expect(api.get).not.toHaveBeenCalled();
  });

  it("opens the dashboard with the current language when the preference cannot be loaded", async () => {
    api.get.mockRejectedValue(new Error("offline"));
    const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    render(
      <I18nextProvider i18n={createLocale()}>
        <UserLanguageGate>
          <Language />
        </UserLanguageGate>
      </I18nextProvider>,
    );
    expect(await screen.findByText("en")).toBeInTheDocument();
    expect(api.save).not.toHaveBeenCalled();
    warn.mockRestore();
  });
});
