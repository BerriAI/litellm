import { copyToClipboard } from "@/utils/dataUtils";
import { describe, it, expect, vi, beforeEach } from "vitest";
import userEvent from "@testing-library/user-event";
import { render, screen, within } from "@testing-library/react";
import moment from "moment";
import { I18nextProvider } from "react-i18next";
import i18n from "@/i18n/i18n";
import zh from "@/i18n/locales/zh-CN.json";
import { AuditLogDrawer } from "./AuditLogDrawer";
import { AuditLogEntry } from "../AuditLogsTableColumns";

vi.mock("@/utils/dataUtils", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/utils/dataUtils")>()),
  copyToClipboard: vi.fn(),
}));

vi.mock("../../../common_components/DefaultProxyAdminTag", () => ({
  default: ({ userId }: { userId: string }) => <span>{userId}</span>,
}));

const baseLog: AuditLogEntry = {
  id: "audit-1",
  updated_at: "2026-07-20T10:30:00Z",
  changed_by: "user-1",
  changed_by_api_key: "hashed-key-abc",
  action: "updated",
  table_name: "LiteLLM_TeamTable",
  object_id: "team-42",
  before_value: { max_budget: 10, tpm_limit: 100 },
  updated_values: { max_budget: 25, tpm_limit: 100 },
};

const defaultProps = { open: true, onClose: vi.fn(), log: baseLog };

function blockNamed(label: string) {
  const heading = screen.getByText(label);
  const block = heading.closest("div")?.parentElement;
  if (!block) throw new Error(`no block for ${label}`);
  return block as HTMLElement;
}

describe("AuditLogDrawer", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("should render nothing when there is no log", () => {
    const { container } = render(<AuditLogDrawer {...defaultProps} log={null} />);
    expect(container).toBeEmptyDOMElement();
    expect(screen.queryByText("Details")).not.toBeInTheDocument();
  });

  it("should show the action and the local timestamp in the header", () => {
    render(<AuditLogDrawer {...defaultProps} />);
    expect(screen.getByText("updated")).toBeInTheDocument();
    expect(screen.getByText(moment.utc(baseLog.updated_at).local().format("MMM D, YYYY HH:mm:ss"))).toBeInTheDocument();
  });

  it("localizes the action badge in Chinese", async () => {
    const locale = i18n.cloneInstance({ forkResourceStore: true });
    locale.addResourceBundle("zh-CN", "translation", zh);
    await locale.changeLanguage("zh-CN");
    render(
      <I18nextProvider i18n={locale}>
        <AuditLogDrawer {...defaultProps} />
      </I18nextProvider>,
    );

    expect(screen.getByText("已更新")).toBeInTheDocument();
  });

  it("should show the friendly table name for a known table", () => {
    render(<AuditLogDrawer {...defaultProps} />);
    expect(screen.getByText("Table")).toBeInTheDocument();
    expect(screen.getByText("Teams")).toBeInTheDocument();
  });

  it("should fall back to the raw table name when it is not mapped", () => {
    render(<AuditLogDrawer {...defaultProps} log={{ ...baseLog, table_name: "LiteLLM_SomethingElse" }} />);
    expect(screen.getByText("LiteLLM_SomethingElse")).toBeInTheDocument();
  });

  it("should show the object id, the actor and the api key hash", () => {
    render(<AuditLogDrawer {...defaultProps} />);
    expect(screen.getByText("team-42")).toBeInTheDocument();
    expect(screen.getByText("user-1")).toBeInTheDocument();
    expect(screen.getByText("hashed-key-abc")).toBeInTheDocument();
  });

  it("should show a placeholder when the log has no api key hash", () => {
    render(<AuditLogDrawer {...defaultProps} log={{ ...baseLog, changed_by_api_key: "" }} />);
    expect(screen.getByText("API Key (Hash)")).toBeInTheDocument();
    expect(screen.queryByText("hashed-key-abc")).not.toBeInTheDocument();
  });

  it("should call onClose when the close control is used", async () => {
    const user = userEvent.setup();
    const onClose = vi.fn();
    render(<AuditLogDrawer {...defaultProps} onClose={onClose} />);
    await user.click(screen.getByRole("button", { name: /close/i }));
    expect(onClose).toHaveBeenCalledOnce();
  });

  it("should show a list-valued update whole instead of diffing it by index", () => {
    const entry = { id: "env_credential_login", ignore: { ignored_by: "admin" } };
    render(
      <AuditLogDrawer
        {...defaultProps}
        log={{ ...baseLog, table_name: "LiteLLM_UISettings", before_value: [entry], updated_values: [entry, entry] }}
      />,
    );

    expect(within(blockNamed("Before")).getByText(/^\[\s+\{\s+"id": "env_credential_login"/)).toBeInTheDocument();
    expect(within(blockNamed("After")).getAllByText(/env_credential_login/)).toHaveLength(1);
  });

  it("should show an empty list as an empty list next to the list it became", () => {
    render(
      <AuditLogDrawer
        {...defaultProps}
        log={{ ...baseLog, before_value: [], updated_values: [{ id: "env_credential_login", ignore: null }] }}
      />,
    );

    expect(within(blockNamed("Before")).getByText("[]")).toBeInTheDocument();
    expect(within(blockNamed("After")).getByText(/"id": "env_credential_login"/)).toBeInTheDocument();
  });

  it("should show a non-object value on a key update whole", () => {
    render(
      <AuditLogDrawer
        {...defaultProps}
        log={{
          ...baseLog,
          table_name: "LiteLLM_VerificationToken",
          before_value: 3,
          updated_values: { max_budget: 5 },
        }}
      />,
    );

    expect(within(blockNamed("Before")).getByText("3")).toBeInTheDocument();
    expect(within(blockNamed("After")).getByText(/5\.000000/)).toBeInTheDocument();
  });

  it.each([
    ["5m", "1h", '"5m"', '"1h"'],
    [0.5, 0, "0.5", "0"],
    [true, false, "true", "false"],
  ])("should show a scalar update from %j to %j as the stored values", (before, after, shownBefore, shownAfter) => {
    render(<AuditLogDrawer {...defaultProps} log={{ ...baseLog, before_value: before, updated_values: after }} />);

    expect(within(blockNamed("Before")).getByText(shownBefore)).toBeInTheDocument();
    expect(within(blockNamed("After")).getByText(shownAfter)).toBeInTheDocument();
  });

  it("should show only the fields that changed in the before and after blocks", () => {
    render(<AuditLogDrawer {...defaultProps} />);

    expect(within(blockNamed("Before")).getByText(/"max_budget": 10/)).toBeInTheDocument();
    expect(within(blockNamed("After")).getByText(/"max_budget": 25/)).toBeInTheDocument();
    expect(screen.queryByText(/tpm_limit/)).not.toBeInTheDocument();
  });

  it("should note when an update has no differing fields", () => {
    render(<AuditLogDrawer {...defaultProps} log={{ ...baseLog, before_value: { a: 1 }, updated_values: { a: 1 } }} />);
    expect(screen.getAllByText(/No differing fields detected/).length).toBeGreaterThan(0);
  });

  it("should show N/A for a side with no values on a create", () => {
    render(
      <AuditLogDrawer
        {...defaultProps}
        log={{ ...baseLog, action: "created", before_value: {}, updated_values: { team_alias: "new team" } }}
      />,
    );
    expect(within(blockNamed("Before")).getByText("N/A")).toBeInTheDocument();
    expect(within(blockNamed("After")).getByText(/"team_alias": "new team"/)).toBeInTheDocument();
  });

  it("should render key-table updates as labelled plain text rather than json", () => {
    render(
      <AuditLogDrawer
        {...defaultProps}
        log={{
          ...baseLog,
          table_name: "LiteLLM_VerificationToken",
          before_value: { spend: 1, max_budget: 10 },
          updated_values: { spend: 2, max_budget: 10 },
        }}
      />,
    );
    expect(within(blockNamed("Before")).getByText("$1.000000")).toBeInTheDocument();
    expect(within(blockNamed("After")).getByText("$2.000000")).toBeInTheDocument();
    expect(screen.queryByText(/"spend"/)).not.toBeInTheDocument();
  });

  it.each([true, false])("confirms copied JSON only when copying succeeds (%s)", async (success) => {
    const user = userEvent.setup();
    Object.defineProperty(navigator, "clipboard", { value: undefined, configurable: true });
    vi.mocked(copyToClipboard).mockResolvedValue(success);
    render(<AuditLogDrawer {...defaultProps} />);

    const button = within(blockNamed("Before")).getByRole("button", { name: "Copy JSON" });
    await user.click(button);

    expect(copyToClipboard).toHaveBeenCalledWith(JSON.stringify({ max_budget: 10 }, null, 2));
    expect(button.querySelector(".lucide-check") !== null).toBe(success);
  });

  describe("width", () => {
    beforeEach(() => {
      localStorage.clear();
      Object.defineProperty(window, "innerWidth", { value: 2000, configurable: true, writable: true });
    });

    function sheetContent(): HTMLElement {
      return screen.getByRole("dialog");
    }

    it("defaults to 75% width", () => {
      render(<AuditLogDrawer {...defaultProps} />);
      expect(sheetContent().style.getPropertyValue("--sheet-width")).toBe("75%");
    });

    it("expands to full width and collapses back to the previous width", async () => {
      const user = userEvent.setup();
      render(<AuditLogDrawer {...defaultProps} />);

      await user.click(screen.getByRole("button", { name: /expand drawer/i }));
      expect(sheetContent().style.getPropertyValue("--sheet-width")).toBe("100%");

      await user.click(screen.getByRole("button", { name: /collapse drawer/i }));
      expect(sheetContent().style.getPropertyValue("--sheet-width")).toBe("75%");
      expect(screen.getByRole("button", { name: /expand drawer/i })).toBeInTheDocument();
    });

    it("restores a stored width", () => {
      localStorage.setItem("litellm:auditLogDrawerWidth", "58");
      render(<AuditLogDrawer {...defaultProps} />);
      expect(sheetContent().style.getPropertyValue("--sheet-width")).toBe("58%");
    });

    it("keeps the saved width while expanded and restores it on collapse", async () => {
      const user = userEvent.setup();
      localStorage.setItem("litellm:auditLogDrawerWidth", "58");
      render(<AuditLogDrawer {...defaultProps} />);

      await user.click(screen.getByRole("button", { name: /expand drawer/i }));
      expect(sheetContent().style.getPropertyValue("--sheet-width")).toBe("100%");
      expect(localStorage.getItem("litellm:auditLogDrawerWidth")).toBe("58");

      await user.click(screen.getByRole("button", { name: /collapse drawer/i }));
      expect(sheetContent().style.getPropertyValue("--sheet-width")).toBe("58%");
      expect(localStorage.getItem("litellm:auditLogDrawerWidth")).toBe("58");
    });

    it("falls back to the default width for a non-numeric stored value", () => {
      localStorage.setItem("litellm:auditLogDrawerWidth", "abc");
      render(<AuditLogDrawer {...defaultProps} />);
      expect(sheetContent().style.getPropertyValue("--sheet-width")).toBe("75%");
    });

    it("falls back to the default width for an out-of-range stored value", () => {
      localStorage.setItem("litellm:auditLogDrawerWidth", "10");
      render(<AuditLogDrawer {...defaultProps} />);
      expect(sheetContent().style.getPropertyValue("--sheet-width")).toBe("75%");
    });
  });
});
