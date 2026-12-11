import { describe, it, expect, vi, beforeEach } from "vitest";
import { act, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { GuardrailTestPanel } from "./GuardrailTestPanel";

const { convertImageToBase64 } = vi.hoisted(() => ({ convertImageToBase64: vi.fn() }));

vi.mock("@/app/(dashboard)/playground/components/chat_ui/ChatImageUtils", async (importOriginal) => {
  const actual =
    await importOriginal<typeof import("@/app/(dashboard)/playground/components/chat_ui/ChatImageUtils")>();
  convertImageToBase64.mockImplementation(actual.convertImageToBase64);
  return { ...actual, convertImageToBase64 };
});

Object.defineProperty(window, "matchMedia", {
  writable: true,
  value: vi.fn().mockImplementation((query) => ({
    matches: false,
    media: query,
    onchange: null,
    addListener: vi.fn(),
    removeListener: vi.fn(),
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
    dispatchEvent: vi.fn(),
  })),
});

describe("GuardrailTestPanel", () => {
  const mockOnSubmit = vi.fn();
  const mockOnClose = vi.fn();
  const mockGuardrailNames = ["test-guardrail-1", "test-guardrail-2"];

  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("should submit text when Enter key is pressed", async () => {
    /**
     * Tests that pressing Enter submits the form with the input text.
     * This validates the keyboard shortcut functionality.
     */
    const user = userEvent.setup();

    render(
      <GuardrailTestPanel
        guardrailNames={mockGuardrailNames}
        onSubmit={mockOnSubmit}
        isLoading={false}
        results={null}
        errors={null}
        onClose={mockOnClose}
      />,
    );

    // Find and type in the textarea
    const textarea = screen.getByPlaceholderText("Enter text to test with guardrails...");
    await user.type(textarea, "Test input text");

    // Press Enter to submit
    await user.keyboard("{Enter}");

    // Verify onSubmit was called with the correct text
    await waitFor(() => {
      expect(mockOnSubmit).toHaveBeenCalledWith("Test input text", null, null);
    });
  });

  it("should submit parsed metadata when a JSON object is provided", async () => {
    /**
     * Tests that a JSON object typed into the Metadata field is parsed and
     * passed to onSubmit so it reaches the apply_guardrail request body.
     */
    const user = userEvent.setup();

    render(
      <GuardrailTestPanel
        guardrailNames={mockGuardrailNames}
        onSubmit={mockOnSubmit}
        isLoading={false}
        results={null}
        errors={null}
        onClose={mockOnClose}
      />,
    );

    const textarea = screen.getByPlaceholderText("Enter text to test with guardrails...");
    await user.type(textarea, "Test input text");

    const metadataField = screen.getByPlaceholderText('{"forbidden_topics": ["tax", "finance"]}');
    await user.click(metadataField);
    await user.paste('{"forbidden_topics": ["tax"]}');

    await user.click(screen.getByRole("button", { name: /Test 2 guardrails/ }));

    await waitFor(() => {
      expect(mockOnSubmit).toHaveBeenCalledWith("Test input text", { forbidden_topics: ["tax"] }, null);
    });
  });

  it("should block submission and show an error for invalid metadata JSON", async () => {
    /**
     * Tests that invalid JSON in the Metadata field prevents submission
     * instead of silently sending a request without metadata.
     */
    const user = userEvent.setup();

    render(
      <GuardrailTestPanel
        guardrailNames={mockGuardrailNames}
        onSubmit={mockOnSubmit}
        isLoading={false}
        results={null}
        errors={null}
        onClose={mockOnClose}
      />,
    );

    const textarea = screen.getByPlaceholderText("Enter text to test with guardrails...");
    await user.type(textarea, "Test input text");

    const metadataField = screen.getByPlaceholderText('{"forbidden_topics": ["tax", "finance"]}');
    await user.click(metadataField);
    await user.paste("{not json");

    await user.click(screen.getByRole("button", { name: /Test 2 guardrails/ }));

    await waitFor(() => {
      expect(screen.getByText("Invalid JSON")).toBeInTheDocument();
    });
    expect(mockOnSubmit).not.toHaveBeenCalled();
  });

  it("should submit an attached image without any text", async () => {
    const user = userEvent.setup();

    render(
      <GuardrailTestPanel
        guardrailNames={mockGuardrailNames}
        onSubmit={mockOnSubmit}
        isLoading={false}
        results={null}
        errors={null}
        onClose={mockOnClose}
      />,
    );

    await user.upload(
      screen.getByLabelText("Image (optional)"),
      new File(["png-bytes"], "cat.png", { type: "image/png" }),
    );
    await screen.findByRole("img", { name: "cat.png" });
    await user.click(screen.getByRole("button", { name: /Test 2 guardrails/ }));

    expect(mockOnSubmit).toHaveBeenCalledWith("", null, `data:image/png;base64,${btoa("png-bytes")}`);
  });

  it("should not submit until an attached image has finished loading", async () => {
    const user = userEvent.setup();
    const finishReading = { resolve: (_dataUri: string) => {} };
    convertImageToBase64.mockImplementationOnce(
      () =>
        new Promise<string>((resolve) => {
          finishReading.resolve = resolve;
        }),
    );

    render(
      <GuardrailTestPanel
        guardrailNames={mockGuardrailNames}
        onSubmit={mockOnSubmit}
        isLoading={false}
        results={null}
        errors={null}
        onClose={mockOnClose}
      />,
    );

    await user.upload(
      screen.getByLabelText("Image (optional)"),
      new File(["png-bytes"], "cat.png", { type: "image/png" }),
    );
    await user.type(screen.getByPlaceholderText("Enter text to test with guardrails..."), "Is this safe?");
    await user.keyboard("{Enter}");

    expect(mockOnSubmit).not.toHaveBeenCalled();
    expect(screen.getByRole("button", { name: /Test 2 guardrails/ })).toBeDisabled();

    await act(async () => finishReading.resolve("data:image/png;base64,Y2F0"));
    await screen.findByRole("img", { name: "cat.png" });
    await user.click(screen.getByRole("button", { name: /Test 2 guardrails/ }));

    expect(mockOnSubmit).toHaveBeenCalledWith("Is this safe?", null, "data:image/png;base64,Y2F0");
  });

  it("should send no text when only spaces are typed next to an attached image", async () => {
    const user = userEvent.setup();

    render(
      <GuardrailTestPanel
        guardrailNames={mockGuardrailNames}
        onSubmit={mockOnSubmit}
        isLoading={false}
        results={null}
        errors={null}
        onClose={mockOnClose}
      />,
    );

    await user.upload(
      screen.getByLabelText("Image (optional)"),
      new File(["png-bytes"], "cat.png", { type: "image/png" }),
    );
    await screen.findByRole("img", { name: "cat.png" });
    await user.type(screen.getByPlaceholderText("Enter text to test with guardrails..."), "   ");
    await user.click(screen.getByRole("button", { name: /Test 2 guardrails/ }));

    expect(mockOnSubmit).toHaveBeenCalledWith("", null, `data:image/png;base64,${btoa("png-bytes")}`);
  });

  it("should ignore another pick while an attached image is still loading", async () => {
    const user = userEvent.setup();
    const finishReading = { resolve: (_dataUri: string) => {} };
    convertImageToBase64.mockImplementationOnce(
      () =>
        new Promise<string>((resolve) => {
          finishReading.resolve = resolve;
        }),
    );

    render(
      <GuardrailTestPanel
        guardrailNames={mockGuardrailNames}
        onSubmit={mockOnSubmit}
        isLoading={false}
        results={null}
        errors={null}
        onClose={mockOnClose}
      />,
    );

    await user.upload(
      screen.getByLabelText("Image (optional)"),
      new File(["png-bytes"], "cat.png", { type: "image/png" }),
    );
    await user.upload(
      screen.getByLabelText("Image (optional)"),
      new File([new Uint8Array(4 * 1024 * 1024 + 1)], "big.png", { type: "image/png" }),
    );

    expect(screen.queryByText("Image must be 4 MB or smaller")).not.toBeInTheDocument();

    await act(async () => finishReading.resolve("data:image/png;base64,Y2F0"));

    expect(await screen.findByRole("img", { name: "cat.png" })).toBeInTheDocument();
    expect(screen.queryByText("Image must be 4 MB or smaller")).not.toBeInTheDocument();
  });

  it("should clear a refused file's error as soon as a valid image is picked", async () => {
    const user = userEvent.setup();
    const finishReading = { resolve: (_dataUri: string) => {} };

    render(
      <GuardrailTestPanel
        guardrailNames={mockGuardrailNames}
        onSubmit={mockOnSubmit}
        isLoading={false}
        results={null}
        errors={null}
        onClose={mockOnClose}
      />,
    );

    await user.upload(
      screen.getByLabelText("Image (optional)"),
      new File([new Uint8Array(4 * 1024 * 1024 + 1)], "big.png", { type: "image/png" }),
    );
    expect(screen.getByText("Image must be 4 MB or smaller")).toBeInTheDocument();

    convertImageToBase64.mockImplementationOnce(
      () =>
        new Promise<string>((resolve) => {
          finishReading.resolve = resolve;
        }),
    );
    await user.upload(
      screen.getByLabelText("Image (optional)"),
      new File(["png-bytes"], "cat.png", { type: "image/png" }),
    );

    expect(screen.queryByText("Image must be 4 MB or smaller")).not.toBeInTheDocument();

    await act(async () => finishReading.resolve("data:image/png;base64,Y2F0"));

    expect(await screen.findByRole("img", { name: "cat.png" })).toBeInTheDocument();
  });

  it("should refuse an image over 4 MB and keep the test button disabled", async () => {
    const user = userEvent.setup();

    render(
      <GuardrailTestPanel
        guardrailNames={mockGuardrailNames}
        onSubmit={mockOnSubmit}
        isLoading={false}
        results={null}
        errors={null}
        onClose={mockOnClose}
      />,
    );

    await user.upload(
      screen.getByLabelText("Image (optional)"),
      new File([new Uint8Array(4 * 1024 * 1024 + 1)], "big.png", { type: "image/png" }),
    );

    expect(await screen.findByText("Image must be 4 MB or smaller")).toBeInTheDocument();
    expect(screen.queryByRole("img", { name: "big.png" })).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Test 2 guardrails/ })).toBeDisabled();
  });

  it("should refuse a file that is not a PNG or JPEG", async () => {
    const user = userEvent.setup({ applyAccept: false });

    render(
      <GuardrailTestPanel
        guardrailNames={mockGuardrailNames}
        onSubmit={mockOnSubmit}
        isLoading={false}
        results={null}
        errors={null}
        onClose={mockOnClose}
      />,
    );

    await user.upload(
      screen.getByLabelText("Image (optional)"),
      new File(["GIF89a"], "dot.gif", { type: "image/gif" }),
    );

    expect(await screen.findByText("Image must be a PNG or JPEG")).toBeInTheDocument();
    expect(screen.queryByRole("img", { name: "dot.gif" })).not.toBeInTheDocument();
    expect(convertImageToBase64).not.toHaveBeenCalled();
    expect(screen.getByRole("button", { name: /Test 2 guardrails/ })).toBeDisabled();
  });

  it("should show an error and attach nothing when the browser cannot read the image", async () => {
    const user = userEvent.setup();
    convertImageToBase64.mockRejectedValueOnce(new Error("read failed"));

    render(
      <GuardrailTestPanel
        guardrailNames={mockGuardrailNames}
        onSubmit={mockOnSubmit}
        isLoading={false}
        results={null}
        errors={null}
        onClose={mockOnClose}
      />,
    );

    await user.upload(
      screen.getByLabelText("Image (optional)"),
      new File(["png-bytes"], "broken.png", { type: "image/png" }),
    );

    expect(await screen.findByText("Could not read the image")).toBeInTheDocument();
    expect(screen.queryByRole("img", { name: "broken.png" })).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Test 2 guardrails/ })).toBeDisabled();
  });

  it("should drop the attached image when a refused file is picked in its place", async () => {
    const user = userEvent.setup();

    render(
      <GuardrailTestPanel
        guardrailNames={mockGuardrailNames}
        onSubmit={mockOnSubmit}
        isLoading={false}
        results={null}
        errors={null}
        onClose={mockOnClose}
      />,
    );

    await user.upload(
      screen.getByLabelText("Image (optional)"),
      new File(["png-bytes"], "cat.png", { type: "image/png" }),
    );
    await screen.findByRole("img", { name: "cat.png" });
    await user.upload(
      screen.getByLabelText("Image (optional)"),
      new File([new Uint8Array(4 * 1024 * 1024 + 1)], "big.png", { type: "image/png" }),
    );

    expect(await screen.findByText("Image must be 4 MB or smaller")).toBeInTheDocument();
    expect(screen.queryByRole("img", { name: "cat.png" })).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Test 2 guardrails/ })).toBeDisabled();
  });

  it("should stop sending an image after it is removed", async () => {
    const user = userEvent.setup();

    render(
      <GuardrailTestPanel
        guardrailNames={mockGuardrailNames}
        onSubmit={mockOnSubmit}
        isLoading={false}
        results={null}
        errors={null}
        onClose={mockOnClose}
      />,
    );

    await user.upload(
      screen.getByLabelText("Image (optional)"),
      new File(["png-bytes"], "cat.png", { type: "image/png" }),
    );
    await screen.findByRole("img", { name: "cat.png" });
    await user.click(screen.getByRole("button", { name: "Remove image" }));

    expect(screen.queryByRole("img", { name: "cat.png" })).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Test 2 guardrails/ })).toBeDisabled();
  });
});
