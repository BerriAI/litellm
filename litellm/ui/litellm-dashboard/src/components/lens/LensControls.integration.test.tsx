import { useState } from "react";
import { screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { renderWithProviders } from "../../../tests/test-utils";
import { LensCreateField } from "./LensControls";

function Draft({ mode }: { mode: "everyone" | "selected" | "paused" | null }) {
  const [value, setValue] = useState<boolean | null>(null);
  return <LensCreateField mode={mode} policy={value} onChange={setValue} />;
}
describe("Lens settings on a new resource", () => {
  it.each(["everyone", "paused", null] as const)("does not offer an override under the %s gateway policy", (mode) => {
    renderWithProviders(<Draft mode={mode} />);
    expect(screen.queryByRole("switch")).not.toBeInTheDocument();
  });
  it("lets an admin override collection in selected mode and return to inheritance", async () => {
    const user = userEvent.setup();
    renderWithProviders(<Draft mode="selected" />);
    const toggle = screen.getByRole("switch");
    expect(toggle).not.toBeChecked();
    await user.click(toggle);
    expect(screen.getByRole("combobox")).toHaveTextContent("On");
    await user.click(screen.getByRole("combobox"));
    await user.click(await screen.findByRole("option", { name: "Off" }));
    expect(screen.getByRole("combobox")).toHaveTextContent("Off");
    await user.click(toggle);
    expect(screen.queryByRole("combobox")).not.toBeInTheDocument();
  });
});
