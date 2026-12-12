import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { ItemSelect } from "./ItemSelect";

const items = [
  { value: "basic", label: "Basic Auth" },
  { value: "token", label: "Token" },
];

describe("ItemSelect", () => {
  it("shows the label of the selected item", () => {
    render(<ItemSelect id="kind" value="token" items={items} onChange={vi.fn()} />);

    expect(screen.getByRole("combobox")).toHaveTextContent("Token");
  });

  it("offers every item by label and reports the value of the one picked", async () => {
    const onChange = vi.fn();
    render(<ItemSelect id="kind" value="token" items={items} onChange={onChange} />);

    await userEvent.click(screen.getByRole("combobox"));
    const options = await screen.findAllByRole("option");
    expect(options.map((option) => option.textContent)).toEqual(["Basic Auth", "Token"]);

    await userEvent.click(screen.getByRole("option", { name: "Basic Auth" }));
    expect(onChange).toHaveBeenCalledWith("basic");
  });
});
