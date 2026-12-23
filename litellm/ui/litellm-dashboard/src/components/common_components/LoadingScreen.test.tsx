import { render, screen } from "@testing-library/react";
import { describe, it, expect } from "vitest";
import LoadingScreen from "./LoadingScreen";

describe("LoadingScreen", () => {
  it("should show the LiteLLM logo next to the loading text", () => {
    render(<LoadingScreen />);
    expect(screen.getByRole("img", { name: "LiteLLM" })).toBeVisible();
    expect(screen.queryByText(/🚅/)).not.toBeInTheDocument();
    expect(screen.getByText("Loading...")).toBeInTheDocument();
  });
});
