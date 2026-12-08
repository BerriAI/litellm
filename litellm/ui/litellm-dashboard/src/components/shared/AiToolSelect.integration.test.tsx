import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it, vi } from "vitest";
import { aiToolById } from "./aiTools";
import { AI_TOOL_SELECT } from "./AiToolSelect";
import { MultiSelect } from "./MultiSelect";

it("shows the tool's logo both in the options and on its selected chip", async () => {
  render(<MultiSelect {...AI_TOOL_SELECT} value={["copilot"]} onValueChange={vi.fn()} />);

  const src = aiToolById("copilot")!.logo;
  expect(within(screen.getByLabelText("GitHub Copilot")).getByAltText("")).toHaveAttribute("src", src);

  await userEvent.click(screen.getByRole("combobox"));
  const option = await screen.findByRole("option", { name: "GitHub Copilot" });
  expect(within(option).getByAltText("")).toHaveAttribute("src", src);
});
