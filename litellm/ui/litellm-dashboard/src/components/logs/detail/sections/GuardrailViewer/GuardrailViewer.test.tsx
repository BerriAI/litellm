import React from "react";
import { describe, it, expect, vi, beforeEach } from "vitest";
import userEvent from "@testing-library/user-event";
import { renderWithProviders, screen, waitFor, within } from "../../../../../../tests/test-utils";
import {
  GuardrailInformation,
  makeBedrockResponse,
  makeEntity,
  makeGuardrailInformation,
} from "@/components/logs/detail/sections/GuardrailViewer/__tests__/fixtures";
import GuardrailViewer from "@/components/logs/detail/sections/GuardrailViewer/GuardrailViewer";

// We will mock child components selectively for some tests to assert prop passthrough,
// but also run an integration-style render without mocks.
const PresidioPath = "@/components/logs/detail/sections/GuardrailViewer/PresidioDetectedEntities";
const BedrockPath = "@/components/logs/detail/sections/GuardrailViewer/BedrockGuardrailDetails";

const skippedPreCall: Partial<GuardrailInformation> = {
  guardrail_status: "not_run",
  guardrail_mode: "pre_call",
  guardrail_response: "no scannable content after message scoping",
  start_time: null,
  end_time: null,
  duration: null,
};

const untimedPreCall: Partial<GuardrailInformation> = {
  guardrail_name: "conduct",
  guardrail_status: "success",
  guardrail_mode: "pre_call",
  start_time: null,
  end_time: null,
  duration: null,
};

const timedPreCall: Partial<GuardrailInformation> = {
  guardrail_name: "timed-pre-rail",
  guardrail_status: "success",
  guardrail_mode: "pre_call",
  start_time: 1_700_000_000,
  end_time: 1_700_000_000.1,
  duration: 0.1,
};

const latePreCall: Partial<GuardrailInformation> = {
  guardrail_name: "late-pre-rail",
  guardrail_status: "success",
  guardrail_mode: "pre_call",
  start_time: 1_700_000_500,
  end_time: 1_700_000_500.1,
  duration: 0.1,
};

const untimedPostCall: Partial<GuardrailInformation> = {
  guardrail_name: "untimed-post-rail",
  guardrail_status: "success",
  guardrail_mode: "post_call",
  start_time: null,
  end_time: null,
  duration: null,
};

const ranPostCall: Partial<GuardrailInformation> = {
  guardrail_name: "ran-rail",
  guardrail_status: "success",
  guardrail_mode: "post_call",
  start_time: 1_700_000_000,
  end_time: 1_700_000_000.25,
  duration: 0.25,
};

const redactedContentFilter: Partial<GuardrailInformation> = {
  guardrail_name: "cf-precall",
  guardrail_provider: "litellm_content_filter",
  guardrail_response: "redacted-by-litellm",
  masked_entity_count: { blocked_word: 1 },
};

const flaggedCustomRail: Partial<GuardrailInformation> = {
  guardrail_name: "custom-rail",
  guardrail_provider: "custom_guardrail",
  guardrail_mode: "logging_only",
  guardrail_status: "guardrail_flagged",
  masked_entity_count: {},
};

describe("GuardrailViewer", () => {
  beforeEach(() => {
    vi.resetModules();
  });

  it("shows header, status pill, and duration", () => {
    const data = makeGuardrailInformation({ duration: 1.23456, guardrail_status: "success" });
    renderWithProviders(<GuardrailViewer data={data} />);

    expect(screen.getByText("Guardrails & Policy Compliance")).toBeInTheDocument();
    // header shows passed count
    expect(screen.getByText(/1 Passed/)).toBeInTheDocument();
    // The PASSED badge in the evaluation card
    expect(screen.getByText("PASSED")).toBeInTheDocument();

    // duration displays in ms format: Math.round(1.23456 * 1000) = 1235
    expect(screen.getByText("1235ms")).toBeInTheDocument();
  });

  it("renders guardrail_flagged as FLAGGED (warning), not FAILED", () => {
    const data = makeGuardrailInformation({
      guardrail_name: "cc-flag",
      guardrail_status: "guardrail_flagged",
      guardrail_provider: "custom_code",
    });
    renderWithProviders(<GuardrailViewer data={data} />);

    expect(screen.getByText(/0 Passed/)).toBeInTheDocument();
    expect(screen.getByText(/1 Flagged/)).toBeInTheDocument();
    const badges = screen.getAllByText("FLAGGED");
    expect(badges.length).toBeGreaterThan(0);
    expect(badges[0]).toHaveClass("text-warning");
    expect(screen.queryByText("FAILED")).not.toBeInTheDocument();
  });

  it("shows no risk badge for a guardrail that reports no score, and keeps a reported score of 0", () => {
    const data = [
      makeGuardrailInformation({ guardrail_name: "model-armor-rail", guardrail_provider: "model_armor" }),
      makeGuardrailInformation({
        guardrail_name: "cf-rail",
        guardrail_provider: "litellm_content_filter",
        risk_score: 0,
      }),
    ];
    renderWithProviders(<GuardrailViewer data={data} />);

    expect(screen.getAllByText("Risk 0/10")).toHaveLength(1);
  });

  it("shows only a backend risk score on intervened and flagged rows, and none on a provider error", () => {
    const contentFilterBlock: Partial<GuardrailInformation> = {
      guardrail_name: "cf-block",
      guardrail_status: "guardrail_intervened",
      guardrail_provider: "litellm_content_filter",
      risk_score: 10,
    };
    const codeExecutionBlock: Partial<GuardrailInformation> = {
      guardrail_name: "code-block",
      guardrail_status: "guardrail_intervened",
      guardrail_provider: "block_code_execution",
      confidence_score: 0.9,
    };
    const customCodeFlag: Partial<GuardrailInformation> = {
      guardrail_name: "cc-flag",
      guardrail_status: "guardrail_flagged",
      guardrail_provider: "custom_code",
      risk_score: 7,
    };
    const contentFilterError: Partial<GuardrailInformation> = {
      guardrail_name: "cf-error",
      guardrail_status: "guardrail_failed_to_respond",
      guardrail_provider: "litellm_content_filter",
      risk_score: 0,
    };
    const data = [contentFilterBlock, codeExecutionBlock, customCodeFlag, contentFilterError].map(
      makeGuardrailInformation,
    );
    renderWithProviders(<GuardrailViewer data={data} />);

    expect(screen.getAllByText(/^Risk \d/).map((badge) => badge.textContent)).toEqual(["Risk 10/10", "Risk 7/10"]);
    expect(screen.getAllByText("INTERVENED")).toHaveLength(2);
    expect(screen.getByText("FAILED")).toBeInTheDocument();
  });

  it("renders not_run as NOT RUN (muted) and keeps it out of the evaluated and passed counts", async () => {
    const user = userEvent.setup();
    const data = makeGuardrailInformation(skippedPreCall);
    renderWithProviders(<GuardrailViewer data={data} />);

    expect(screen.getByText(/0 guardrails evaluated/)).toBeInTheDocument();
    expect(screen.getByText(/0 Passed/)).toHaveClass("text-muted-foreground");
    expect(screen.getByText(/1 Not run/)).toBeInTheDocument();
    const badge = screen.getByText("NOT RUN");
    expect(badge).toHaveClass("text-muted-foreground");
    expect(screen.queryByText("FAILED")).not.toBeInTheDocument();
    expect(screen.queryByText(/^T\+/)).not.toBeInTheDocument();

    await user.click(screen.getByText("pii-rail"));
    expect(screen.getByText("no scannable content after message scoping")).toBeInTheDocument();
  });

  it("anchors the lifecycle timeline on timed entries when an untimed not_run entry sorts first", () => {
    const skipped = makeGuardrailInformation({ ...skippedPreCall, guardrail_name: "skipped-rail" });
    const ran = makeGuardrailInformation(ranPostCall);
    renderWithProviders(<GuardrailViewer data={[skipped, ran]} />);

    expect(screen.getByText(/1 guardrail evaluated/)).toBeInTheDocument();
    expect(screen.getByText("Request received").parentElement).toHaveTextContent("T+0ms");
    expect(screen.getByText(/Post-call guardrail: ran-rail/).parentElement).toHaveTextContent("T+250ms");
    expect(screen.getByText("Response returned").parentElement).toHaveTextContent("T+251ms");
    expect(screen.queryByText(/Pre-call guardrail: skipped-rail/)).not.toBeInTheDocument();
    expect(screen.getByText("—")).toBeInTheDocument();
  });

  it("keeps a guardrail that ran without any timing on the lifecycle", () => {
    renderWithProviders(<GuardrailViewer data={makeGuardrailInformation(untimedPreCall)} />);

    expect(screen.getByText("Request received")).toBeInTheDocument();
    expect(screen.getByText(/Pre-call guardrail: conduct/)).toBeInTheDocument();
    expect(screen.getByText("LLM call")).toBeInTheDocument();
    expect(screen.getByText("Response returned")).toBeInTheDocument();
    expect(screen.queryByText(/^T\+/)).not.toBeInTheDocument();
  });

  it("keeps an untimed guardrail ahead of a timed one recorded after it in the same phase", () => {
    const untimed = makeGuardrailInformation(untimedPreCall);
    const timedPre = makeGuardrailInformation(timedPreCall);
    renderWithProviders(<GuardrailViewer data={[untimed, timedPre]} />);

    const rows = screen.getAllByTestId("lifecycle-row");
    const rowIndex = (label: RegExp): number => rows.findIndex((r) => within(r).queryByText(label) !== null);
    const untimedIndex = rowIndex(/Pre-call guardrail: conduct/);
    const timedIndex = rowIndex(/Pre-call guardrail: timed-pre-rail/);

    expect(untimedIndex).toBeGreaterThanOrEqual(0);
    expect(timedIndex).toBeGreaterThanOrEqual(0);
    expect(untimedIndex).toBeLessThan(timedIndex);
  });

  it("orders each phase on its own clock when a later pre-call outlives an earlier post-call", () => {
    const latePre = makeGuardrailInformation(latePreCall);
    const untimedPost = makeGuardrailInformation(untimedPostCall);
    const earlyPost = makeGuardrailInformation(ranPostCall);
    renderWithProviders(<GuardrailViewer data={[latePre, untimedPost, earlyPost]} />);

    const rows = screen.getAllByTestId("lifecycle-row");
    const rowIndex = (label: RegExp): number => rows.findIndex((r) => within(r).queryByText(label) !== null);
    const untimedIndex = rowIndex(/Post-call guardrail: untimed-post-rail/);
    const earlyIndex = rowIndex(/Post-call guardrail: ran-rail/);

    expect(untimedIndex).toBeGreaterThanOrEqual(0);
    expect(earlyIndex).toBeGreaterThanOrEqual(0);
    expect(untimedIndex).toBeLessThan(earlyIndex);
  });

  it("anchors offsets on the timed entries and gives the untimed one no fabricated offset", () => {
    const untimed = makeGuardrailInformation(untimedPreCall);
    const ran = makeGuardrailInformation(ranPostCall);
    renderWithProviders(<GuardrailViewer data={[untimed, ran]} />);

    const lifecycleRow = (label: string | RegExp): HTMLElement => {
      const row = screen.getAllByTestId("lifecycle-row").find((r) => within(r).queryByText(label) !== null);
      if (row === undefined) throw new Error(`no lifecycle row labelled ${label}`);
      return row;
    };

    expect(within(lifecycleRow("Request received")).getByText("T+0ms")).toBeInTheDocument();
    expect(within(lifecycleRow(/Post-call guardrail: ran-rail/)).getByText("T+250ms")).toBeInTheDocument();
    expect(within(lifecycleRow("Response returned")).getByText("T+251ms")).toBeInTheDocument();

    const untimedRow = within(lifecycleRow(/Pre-call guardrail: conduct/));
    expect(untimedRow.getByText("—")).toBeInTheDocument();
    expect(untimedRow.queryByText(/^T\+/)).not.toBeInTheDocument();
  });

  it("calculates and displays masked entity totals", async () => {
    const user = userEvent.setup();
    const data = makeGuardrailInformation({
      masked_entity_count: { EMAIL_ADDRESS: 2, PHONE_NUMBER: 1 },
    });
    renderWithProviders(<GuardrailViewer data={data} />);

    // In collapsed state, the match count badge is visible
    expect(screen.getByText("3 matched")).toBeInTheDocument();

    // Expand the evaluation card to see entity details
    await user.click(screen.getByText("pii-rail"));
    // summary chips for each entry inside expanded card
    expect(screen.getByText("EMAIL_ADDRESS: 2")).toBeInTheDocument();
    expect(screen.getByText("PHONE_NUMBER: 1")).toBeInTheDocument();
  });

  it("hides matched badge when count is zero/empty", () => {
    const data = makeGuardrailInformation({ masked_entity_count: {} });
    renderWithProviders(<GuardrailViewer data={data} />);

    expect(screen.queryByText(/matched/)).not.toBeInTheDocument();
  });

  it("toggles evaluation card open/closed on click", async () => {
    const user = userEvent.setup();
    const data = makeGuardrailInformation({
      masked_entity_count: { EMAIL_ADDRESS: 2 },
    });
    renderWithProviders(<GuardrailViewer data={data} />);

    // Initially collapsed — masked entity details not visible
    expect(screen.queryByText("EMAIL_ADDRESS: 2")).not.toBeInTheDocument();

    // Click to expand
    await user.click(screen.getByText("pii-rail"));
    expect(screen.getByText("EMAIL_ADDRESS: 2")).toBeInTheDocument();

    // Click again to collapse
    await user.click(screen.getByText("pii-rail"));
    await waitFor(() => {
      expect(screen.queryByText("EMAIL_ADDRESS: 2")).not.toBeInTheDocument();
    });
  });

  it("expands a content-filter entry whose match_details and classification were redacted to a string", async () => {
    const user = userEvent.setup();
    const data = {
      ...makeGuardrailInformation(redactedContentFilter),
      match_details: "redacted-by-litellm",
      classification: "redacted-by-litellm",
    };
    renderWithProviders(<GuardrailViewer data={data} />);

    await user.click(screen.getByText("cf-precall"));

    expect(screen.getByText("blocked_word: 1")).toBeInTheDocument();
    expect(screen.queryByRole("table")).not.toBeInTheDocument();
    expect(screen.queryByText("Classification")).not.toBeInTheDocument();
  });

  it.each([
    ["litellm_content_filter", "logging_only"],
    ["litellm_content_filter", "pre_call"],
    ["model_armor", "post_call"],
  ])("shows a neutral note instead of an error when a %s %s verdict was redacted", async (provider, mode) => {
    const user = userEvent.setup();
    const data = makeGuardrailInformation({
      guardrail_name: "redacted-rail",
      guardrail_provider: provider,
      guardrail_mode: mode,
      guardrail_response: "redacted-by-litellm",
      masked_entity_count: {},
    });
    renderWithProviders(<GuardrailViewer data={data} />);

    await user.click(screen.getByText("redacted-rail"));

    expect(screen.getByText("Details hidden (message redaction is on)")).toBeInTheDocument();
    expect(screen.queryByText("Error")).not.toBeInTheDocument();
    expect(screen.queryByText("Raw Guardrail Response")).not.toBeInTheDocument();
  });

  it.each([["match_details"], ["classification"]])(
    "shows the redaction note when only %s was redacted and there is no guardrail_response",
    async (field) => {
      const user = userEvent.setup();
      const data = {
        ...makeGuardrailInformation(flaggedCustomRail),
        guardrail_response: null,
        [field]: "redacted-by-litellm",
      };
      renderWithProviders(<GuardrailViewer data={data} />);

      await user.click(screen.getByText("custom-rail"));

      expect(screen.getByText("Details hidden (message redaction is on)")).toBeInTheDocument();
    },
  );

  it("still renders structured match_details and classification after expanding", async () => {
    const user = userEvent.setup();
    const data = {
      ...makeGuardrailInformation({ guardrail_name: "cf-precall", guardrail_provider: "litellm_content_filter" }),
      match_details: [{ type: "blocked_word", detection_method: "keyword", action_taken: "MASK", snippet: "projectx" }],
      classification: { category: "trade-secret", confidence: 0.9 },
    };
    renderWithProviders(<GuardrailViewer data={data} />);

    await user.click(screen.getByText("cf-precall"));

    expect(within(screen.getByRole("table")).getByText("MASK")).toBeInTheDocument();
    expect(screen.getByText("trade-secret")).toBeInTheDocument();
    expect(screen.getByText("90%")).toBeInTheDocument();
  });

  it("defaults to presidio provider when guardrail_provider is undefined", async () => {
    vi.doMock(PresidioPath, () => ({
      __esModule: true,
      default: ({ entities }: any) => <div data-testid="presidio-mock">presidio {entities?.length}</div>,
    }));
    const { default: Component } = await import("@/components/logs/detail/sections/GuardrailViewer/GuardrailViewer");

    const data = makeGuardrailInformation({
      guardrail_provider: undefined,
      guardrail_response: [makeEntity(), makeEntity()],
    });
    renderWithProviders(<Component data={data} />);

    // Expand the card to see provider-specific content
    const user = userEvent.setup();
    await user.click(screen.getByText("pii-rail"));
    expect(screen.getByTestId("presidio-mock")).toHaveTextContent("presidio 2");
  });

  it('renders PresidioDetectedEntities when provider="presidio" and response has entities', async () => {
    vi.doMock(PresidioPath, () => ({
      __esModule: true,
      default: ({ entities }: any) => <div data-testid="presidio-mock">count:{entities?.length}</div>,
    }));
    const { default: Component } = await import("@/components/logs/detail/sections/GuardrailViewer/GuardrailViewer");

    const data = makeGuardrailInformation({
      guardrail_provider: "presidio",
      guardrail_response: [makeEntity()],
    });
    renderWithProviders(<Component data={data} />);

    // Expand the card to see provider-specific content
    const user = userEvent.setup();
    await user.click(screen.getByText("pii-rail"));
    expect(screen.getByTestId("presidio-mock")).toHaveTextContent("count:1");
  });

  it('renders BedrockGuardrailDetails when provider="bedrock"', async () => {
    vi.doMock(BedrockPath, () => ({
      __esModule: true,
      default: ({ response }: any) => <div data-testid="bedrock-mock">{response?.action ?? "no-action"}</div>,
    }));
    const { default: Component } = await import("@/components/logs/detail/sections/GuardrailViewer/GuardrailViewer");

    const data = makeGuardrailInformation({
      guardrail_provider: "bedrock",
      guardrail_response: makeBedrockResponse({ action: "GUARDRAIL_INTERVENED" }),
    });
    renderWithProviders(<Component data={data} />);

    // Expand the card to see provider-specific content
    const user = userEvent.setup();
    await user.click(screen.getByText("pii-rail"));
    expect(screen.getByTestId("bedrock-mock")).toHaveTextContent("GUARDRAIL_INTERVENED");
  });

  it("unknown provider renders neither Presidio nor Bedrock details", async () => {
    const user = userEvent.setup();
    const data = makeGuardrailInformation({
      guardrail_provider: "unknown",
    });
    renderWithProviders(<GuardrailViewer data={data} />);
    // Header still present
    expect(screen.getByText("Guardrails & Policy Compliance")).toBeInTheDocument();

    // Expand the card
    await user.click(screen.getByText("pii-rail"));
    // No Presidio or Bedrock sections
    expect(screen.queryByText(/Detected Entities/)).not.toBeInTheDocument();
    expect(screen.queryByText(/Raw Bedrock Guardrail Response/)).not.toBeInTheDocument();
  });

  it("renders without crashing when guardrail_mode is null", () => {
    const data = makeGuardrailInformation({ guardrail_mode: null });
    renderWithProviders(<GuardrailViewer data={data} />);

    expect(screen.getByText("Guardrails & Policy Compliance")).toBeInTheDocument();
    // Null mode should display as dash
    expect(screen.getByText("—")).toBeInTheDocument();
  });

  it("renders without crashing when guardrail_mode is an object", () => {
    const data = makeGuardrailInformation({
      guardrail_mode: { default: "pre_call", tags: {} },
    });
    renderWithProviders(<GuardrailViewer data={data} />);

    expect(screen.getByText("Guardrails & Policy Compliance")).toBeInTheDocument();
    expect(screen.getByText("PRE-CALL")).toBeInTheDocument();
  });

  it("renders without crashing when guardrail_mode is an array and shows in both timeline buckets", () => {
    const data = makeGuardrailInformation({
      guardrail_mode: ["pre_call", "post_call"],
    });
    renderWithProviders(<GuardrailViewer data={data} />);

    expect(screen.getByText("Guardrails & Policy Compliance")).toBeInTheDocument();
    // Mode badge shows first element formatted
    expect(screen.getByText("PRE-CALL")).toBeInTheDocument();
    // Entry should appear in both pre-call and post-call timeline sections
    expect(screen.getByText(/Pre-call guardrail:/)).toBeInTheDocument();
    expect(screen.getByText(/Post-call guardrail:/)).toBeInTheDocument();
  });

  it("integration: renders with real Bedrock details without mocks", async () => {
    const user = userEvent.setup();
    const data = makeGuardrailInformation({
      guardrail_provider: "bedrock",
      guardrail_response: makeBedrockResponse({
        action: "NONE",
        outputs: [{ text: "ok" }],
      }),
    });
    renderWithProviders(<GuardrailViewer data={data} />);

    // Expand the card to reveal Bedrock details
    await user.click(screen.getByText("pii-rail"));

    // Bedrock summary bits
    expect(screen.getByText("Outputs")).toBeInTheDocument();
    expect(screen.getByText("ok")).toBeInTheDocument();
  });
});
