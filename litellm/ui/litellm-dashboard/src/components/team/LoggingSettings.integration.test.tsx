import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import { renderWithProviders, screen } from "../../../tests/test-utils";
import LoggingSettings from "./LoggingSettings";

describe("LoggingSettings", () => {
  it("does not offer the organization's S3 destination to keys and teams", async () => {
    const user = userEvent.setup();
    renderWithProviders(
      <LoggingSettings
        value={[{ callback_name: "", callback_type: "success", callback_vars: {} }]}
        onChange={vi.fn()}
        onDisabledCallbacksChange={vi.fn()}
      />,
    );

    const [disabledPicker, integrationPicker] = screen.getAllByRole("combobox");
    for (const picker of [integrationPicker, disabledPicker]) {
      await user.click(picker);
      const offered = (await screen.findAllByRole("option")).map((option) => option.textContent);
      expect(offered).toContain("Langfuse");
      expect(offered).not.toContain("Amazon S3");
      await user.keyboard("{Escape}");
    }
  });
});
