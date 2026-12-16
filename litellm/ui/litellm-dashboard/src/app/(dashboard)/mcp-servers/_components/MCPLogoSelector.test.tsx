import React from "react";
import { render, screen } from "@testing-library/react";
import { afterEach, describe, it, expect, vi, beforeEach } from "vitest";
import userEvent from "@testing-library/user-event";
import MCPLogoSelector from "./MCPLogoSelector";

describe("MCPLogoSelector", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("previews a resized upload without putting the image data in the URL field", async () => {
    const user = userEvent.setup();
    const onChange = vi.fn();
    const bitmap = { width: 240, height: 120, close: vi.fn() };
    const drawImage = vi.fn();
    const url = "data:image/png;base64,aWNvbg==";
    vi.stubGlobal("createImageBitmap", vi.fn().mockResolvedValue(bitmap));
    const createElement = document.createElement.bind(document);
    const canvas = Object.assign(createElement("canvas"), {
      getContext: () => ({ drawImage }),
      toDataURL: () => url,
    });
    vi.spyOn(document, "createElement").mockImplementation((tagName, options) =>
      tagName === "canvas" ? canvas : createElement(tagName, options),
    );
    const { rerender } = render(<MCPLogoSelector onChange={onChange} />);
    await user.upload(screen.getByLabelText("Upload image"), new File(["icon"], "icon.jpg", { type: "image/jpeg" }));
    expect(drawImage).toHaveBeenCalledWith(bitmap, 0, 0, 64, 32);
    expect(onChange).toHaveBeenCalledWith(url);
    rerender(<MCPLogoSelector value={url} onChange={onChange} />);
    expect(screen.getByAltText("Selected logo")).toHaveAttribute("src", url);
    expect(screen.getByRole("textbox")).toHaveValue("");
    await user.click(screen.getByRole("button", { name: /GitHub/i }));
    expect(onChange).toHaveBeenLastCalledWith("/ui/assets/logos/github.svg");
  });

  it("keeps the previous selection if an image cannot be decoded", async () => {
    const user = userEvent.setup();
    const onChange = vi.fn();
    vi.stubGlobal("createImageBitmap", vi.fn().mockRejectedValue(new Error("Invalid image")));
    render(<MCPLogoSelector value="/ui/assets/logos/github.svg" onChange={onChange} />);
    await user.upload(screen.getByLabelText("Upload image"), new File(["broken"], "icon.png", { type: "image/png" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Couldn’t load this image");
    expect(onChange).not.toHaveBeenCalled();
  });

  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("should render the logo grid and custom URL input", () => {
    render(<MCPLogoSelector />);
    expect(screen.getByPlaceholderText(/paste a custom logo URL/i)).toBeInTheDocument();
  });

  it("should show a preview when a value is provided", () => {
    render(<MCPLogoSelector value="/ui/assets/logos/github.svg" />);
    expect(screen.getByAltText("Selected logo")).toBeInTheDocument();
  });

  it("should not show a preview when no value is provided", () => {
    render(<MCPLogoSelector />);
    expect(screen.queryByAltText("Selected logo")).not.toBeInTheDocument();
  });

  it("should call onChange with undefined when the clear button is clicked", async () => {
    const onChange = vi.fn();
    const user = userEvent.setup();
    render(<MCPLogoSelector value="/ui/assets/logos/github.svg" onChange={onChange} />);

    await user.click(screen.getByRole("button", { name: /✕/ }));
    expect(onChange).toHaveBeenCalledWith(undefined);
  });

  it("should call onChange with the logo URL when a grid logo is clicked", async () => {
    const onChange = vi.fn();
    const user = userEvent.setup();
    render(<MCPLogoSelector onChange={onChange} />);

    const githubButton = screen.getByRole("button", { name: /GitHub/i });
    await user.click(githubButton);
    expect(onChange).toHaveBeenCalledWith("/ui/assets/logos/github.svg");
  });

  it("should deselect a logo when clicking the already-selected logo", async () => {
    const onChange = vi.fn();
    const user = userEvent.setup();
    render(<MCPLogoSelector value="/ui/assets/logos/github.svg" onChange={onChange} />);

    const githubButton = screen.getByRole("button", { name: /GitHub/i });
    await user.click(githubButton);
    expect(onChange).toHaveBeenCalledWith(undefined);
  });

  it("should render grid logos from bundled static assets instead of public paths", () => {
    render(<MCPLogoSelector />);
    const src = screen.getByAltText("GitHub").getAttribute("src");
    expect(src).toMatch(/^\/_next\//);
    expect(src).toContain("github.svg");
  });

  it("should preview a stored well-known path via its bundled asset", () => {
    render(<MCPLogoSelector value="/ui/assets/logos/github.svg" />);
    const src = screen.getByAltText("Selected logo").getAttribute("src");
    expect(src).toMatch(/^\/_next\//);
    expect(src).toContain("github.svg");
  });

  it("should preview a custom external URL untouched", () => {
    render(<MCPLogoSelector value="https://cdn.example.com/logo.png" />);
    expect(screen.getByAltText("Selected logo")).toHaveAttribute("src", "https://cdn.example.com/logo.png");
  });
});
