import { render, screen } from "@testing-library/react";
import { describe, it, expect } from "vitest";
import LoadingScreen from "./LoadingScreen";

describe("LoadingScreen", () => {
  it("should show the LiteLLM logo next to the loading text", () => {
    render(<LoadingScreen />);
    const logos = screen.getAllByRole("img", { name: "LiteLLM" });
    expect(logos).toHaveLength(2);
    expect(logos[0]).toBeVisible();
    expect(screen.queryByText(/🚅/)).not.toBeInTheDocument();
    expect(screen.getByText("Loading...")).toBeInTheDocument();
  });
});
