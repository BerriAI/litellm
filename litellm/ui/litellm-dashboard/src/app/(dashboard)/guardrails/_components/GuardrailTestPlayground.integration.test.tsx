import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import GuardrailTestPlayground from "./GuardrailTestPlayground";
import { applyGuardrail } from "@/components/networking";

vi.mock("@/components/networking");

const guardrails = [
  {
    guardrail_id: "guard-1",
    guardrail_name: "image-guardrail",
    litellm_params: { guardrail: "bedrock", mode: "pre_call" as const, default_on: false },
    guardrail_info: {},
  },
];

describe("GuardrailTestPlayground", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("sends an attached image without text to the guardrail and reports that it passed", async () => {
    vi.mocked(applyGuardrail).mockResolvedValue({ response_text: "" });
    const user = userEvent.setup();
    render(
      <GuardrailTestPlayground guardrailsList={guardrails} isLoading={false} accessToken="token" onClose={vi.fn()} />,
    );

    await user.click(screen.getByText("image-guardrail"));
    await user.upload(
      screen.getByLabelText("Image (optional)"),
      new File(["png-bytes"], "cat.png", { type: "image/png" }),
    );
    await screen.findByRole("img", { name: "cat.png" });
    await user.click(screen.getByRole("button", { name: "Test 1 guardrail" }));

    expect(await screen.findByText("Passed. The guardrail returned no text.")).toBeInTheDocument();
    expect(applyGuardrail).toHaveBeenCalledWith("token", "image-guardrail", "", null, null, null, [
      `data:image/png;base64,${btoa("png-bytes")}`,
    ]);
  });
});
