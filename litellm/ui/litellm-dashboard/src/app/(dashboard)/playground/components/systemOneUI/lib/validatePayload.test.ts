import { describe, expect, it } from "vitest";
import { SYSTEM_ONE_EXAMPLE } from "./example";
import { validateOpenAIDecisionsPayload, validateSystemOnePayload } from "./validatePayload";

const requestWith = (fields: Record<string, unknown> = {}) =>
  JSON.stringify({
    state: "A support request",
    questions: { category: { type: "choice", instructions: "Route the message", criteria: { support: "Help" } } },
    ...fields,
  });

describe("validateSystemOnePayload", () => {
  it("rejects empty input", () => {
    const emptyIssue = { path: "root", label: "Request", message: "Payload cannot be empty.", severity: "error" };
    expect(validateSystemOnePayload(" ").issues).toContainEqual(emptyIssue);
  });

  it("reports JSON syntax errors", () => {
    expect(validateSystemOnePayload("{").issues[0]?.path).toBe("syntax");
  });

  it("requires an object root", () => {
    expect(validateSystemOnePayload("[]").issues).toContainEqual(
      expect.objectContaining({ path: "root", message: "Payload must be a JSON object.", severity: "error" }),
    );
  });

  it("requires the state key while accepting null state", () => {
    expect(validateSystemOnePayload(requestWith({ state: undefined })).issues).toContainEqual(
      expect.objectContaining({
        path: "state",
        message: "Required property 'state' is missing.",
        severity: "error",
      }),
    );
    expect(validateSystemOnePayload(requestWith({ state: null })).isValid).toBe(true);
  });

  it.each([null, "", 123])("requires a non-empty string model when present: %s", (model) => {
    expect(validateSystemOnePayload(requestWith({ model })).issues).toContainEqual(
      expect.objectContaining({ path: "model", message: "Model must be a non-empty string.", severity: "error" }),
    );
  });

  it("requires questions", () => {
    expect(validateSystemOnePayload(JSON.stringify({ state: null })).issues).toContainEqual(
      expect.objectContaining({
        path: "questions",
        message: "Required property 'questions' is missing.",
        severity: "error",
      }),
    );
  });

  it.each([
    [null, "Questions must be a non-empty object."],
    [[], "Questions must be a non-empty object."],
    ["questions", "Questions must be a non-empty object."],
    [{}, "At least one question is required."],
  ])("requires a non-empty questions object: %s", (questions, message) => {
    expect(validateSystemOnePayload(requestWith({ questions })).issues).toContainEqual(
      expect.objectContaining({ path: "questions", message, severity: "error" }),
    );
  });

  it.each([null, [], "question"])("requires each question to be an object: %s", (question) => {
    expect(validateSystemOnePayload(requestWith({ questions: { invalid: question } })).issues).toContainEqual(
      expect.objectContaining({
        path: "questions.invalid",
        message: "Question must be an object.",
        severity: "error",
      }),
    );
  });

  it("requires a supported question type", () => {
    expect(
      validateSystemOnePayload(requestWith({ questions: { invalid: { type: "other", instructions: "Do this" } } }))
        .issues,
    ).toContainEqual(
      expect.objectContaining({
        path: "questions.invalid.type",
        message: "Question type must be choice, noul, or score.",
        severity: "error",
      }),
    );
  });

  it("requires instructions", () => {
    expect(validateSystemOnePayload(requestWith({ questions: { category: { type: "noul" } } })).issues).toContainEqual(
      expect.objectContaining({
        path: "questions.category.instructions",
        message: "Required property 'instructions' is missing.",
        severity: "error",
      }),
    );
  });

  it("requires instructions to be a string", () => {
    const result = validateSystemOnePayload(
      requestWith({
        questions: { category: { type: "choice", instructions: { text: "Route" }, criteria: { support: "Help" } } },
      }),
    );
    expect(result.isValid).toBe(false);
    expect(result.issues).toContainEqual(
      expect.objectContaining({
        path: "questions.category.instructions",
        message: "Instructions must be a string.",
        severity: "error",
      }),
    );
  });

  it.each([undefined, null, [], "criteria"])("requires choice criteria as an object: %s", (criteria) => {
    expect(
      validateSystemOnePayload(
        requestWith({ questions: { category: { type: "choice", instructions: "Route", criteria } } }),
      ).issues,
    ).toContainEqual(
      expect.objectContaining({
        path: "questions.category.criteria",
        message: "Choice criteria must be an object mapping labels to descriptions.",
        severity: "error",
      }),
    );
  });

  it("requires choice descriptions to be strings", () => {
    const result = validateSystemOnePayload(
      requestWith({
        questions: { category: { type: "choice", instructions: "Route", criteria: { support: { text: "Help" } } } },
      }),
    );
    expect(result.isValid).toBe(false);
    expect(result.issues).toContainEqual(
      expect.objectContaining({
        path: "questions.category.criteria.support",
        message: "Choice descriptions must be strings.",
        severity: "error",
      }),
    );
  });

  it.each([{}, Object.fromEntries(Array.from({ length: 256 }, (_, index) => [`option-${index}`, "Description"]))])(
    "requires between 1 and 255 choice criteria",
    (criteria) => {
      expect(
        validateSystemOnePayload(
          requestWith({ questions: { category: { type: "choice", instructions: "Route", criteria } } }),
        ).issues,
      ).toContainEqual(
        expect.objectContaining({
          path: "questions.category.criteria",
          message: "Choice criteria must contain between 1 and 255 options.",
          severity: "error",
        }),
      );
    },
  );

  it("accepts 1 and 255 choice criteria", () => {
    const one = { first: "First option" };
    const twoHundredFiftyFiveOptions = Object.fromEntries(
      Array.from({ length: 255 }, (_, index) => [`option-${index}`, "Option"]),
    );
    expect(
      validateSystemOnePayload(
        requestWith({ questions: { category: { type: "choice", instructions: "Route", criteria: one } } }),
      ).isValid,
    ).toBe(true);
    expect(
      validateSystemOnePayload(
        requestWith({
          questions: { category: { type: "choice", instructions: "Route", criteria: twoHundredFiftyFiveOptions } },
        }),
      ).isValid,
    ).toBe(true);
  });

  it.each([null, {}, "criteria"])("requires score criteria as an array: %s", (criteria) => {
    expect(
      validateSystemOnePayload(
        requestWith({ questions: { urgency: { type: "score", instructions: "Rate urgency", criteria } } }),
      ).issues,
    ).toContainEqual(
      expect.objectContaining({
        path: "questions.urgency.criteria",
        message: "Score criteria must be an array of levels.",
        severity: "error",
      }),
    );
  });

  it("requires at least two score levels", () => {
    expect(
      validateSystemOnePayload(
        requestWith({ questions: { urgency: { type: "score", instructions: "Rate urgency", criteria: ["Low"] } } }),
      ).issues,
    ).toContainEqual(
      expect.objectContaining({
        path: "questions.urgency.criteria",
        message: "Score criteria must contain at least 2 levels.",
        severity: "error",
      }),
    );
  });

  it("requires score levels to be strings", () => {
    const result = validateSystemOnePayload(
      requestWith({
        questions: {
          urgency: { type: "score", instructions: "Rate urgency", criteria: ["Low", { level: "High" }] },
        },
      }),
    );
    expect(result.isValid).toBe(false);
    expect(result.issues).toContainEqual(
      expect.objectContaining({
        path: "questions.urgency.criteria.1",
        message: "Score levels must be strings.",
        severity: "error",
      }),
    );
  });

  it("warns about more than ten score levels without invalidating the request", () => {
    const result = validateSystemOnePayload(
      requestWith({
        questions: {
          urgency: {
            type: "score",
            instructions: "Rate urgency",
            criteria: Array.from({ length: 11 }, () => "Level"),
          },
        },
      }),
    );
    expect(result.isValid).toBe(true);
    expect(result.issues).toContainEqual(
      expect.objectContaining({
        path: "questions.urgency.criteria",
        message: "More than 10 score levels may reduce result quality.",
        severity: "warning",
      }),
    );
  });

  it("labels a score-level warning by its question key even when the key is all digits", () => {
    const result = validateSystemOnePayload(
      requestWith({
        questions: {
          "2": { type: "score", instructions: "Rate urgency", criteria: Array.from({ length: 11 }, () => "Level") },
        },
      }),
    );
    expect(result.issues.map((issue) => issue.label)).toEqual(['Question "2" options']);
  });

  it("accepts a score question with two levels", () => {
    expect(
      validateSystemOnePayload(
        requestWith({
          questions: { urgency: { type: "score", instructions: "Rate urgency", criteria: ["Low", "High"] } },
        }),
      ).isValid,
    ).toBe(true);
  });

  it.each([null, [], "criteria"])("requires optional noul criteria to be an object: %s", (criteria) => {
    expect(
      validateSystemOnePayload(
        requestWith({ questions: { escalation: { type: "noul", instructions: "Escalate?", criteria } } }),
      ).issues,
    ).toContainEqual(
      expect.objectContaining({
        path: "questions.escalation.criteria",
        message: "Noul criteria, when provided, must be an object.",
        severity: "error",
      }),
    );
  });

  it("allows omitted noul criteria", () => {
    expect(
      validateSystemOnePayload(requestWith({ questions: { escalation: { type: "noul", instructions: "Escalate?" } } }))
        .isValid,
    ).toBe(true);
  });

  it("requires noul criteria definitions to be strings", () => {
    const result = validateSystemOnePayload(
      requestWith({
        questions: {
          escalation: {
            type: "noul",
            instructions: "Escalate?",
            criteria: { true: { meaning: "yes" }, false: 1 },
          },
        },
      }),
    );
    expect(result.isValid).toBe(false);
    expect(result.issues).toEqual(
      expect.arrayContaining([
        expect.objectContaining({
          path: "questions.escalation.criteria.true",
          message: "Noul true criteria must be a string.",
          severity: "error",
        }),
        expect.objectContaining({
          path: "questions.escalation.criteria.false",
          message: "Noul false criteria must be a string.",
          severity: "error",
        }),
      ]),
    );
  });

  it("keeps fields outside the known schema so they reach the upstream model", () => {
    const result = validateSystemOnePayload(
      requestWith({
        temperature: 0,
        questions: {
          category: { type: "choice", instructions: "Route", criteria: { support: "Help" }, weight: 2 },
          escalate: { type: "noul", instructions: "Escalate?", criteria: { true: "Yes", unsure: "Maybe" } },
        },
      }),
    );
    expect(result.payload).toMatchObject({ temperature: 0, questions: { category: { weight: 2 } } });
    expect(result.payload?.questions.escalate).toEqual({
      type: "noul",
      instructions: "Escalate?",
      criteria: { true: "Yes", unsure: "Maybe" },
    });
  });

  it("accepts the built-in example without issues", () => {
    expect(validateSystemOnePayload(JSON.stringify(SYSTEM_ONE_EXAMPLE))).toMatchObject({ isValid: true, issues: [] });
  });
});

describe("blank context", () => {
  const question = { type: "choice", instructions: "Pick one", criteria: { a: "", b: "" } };

  it.each(["", "   "])("rejects /v1/systemone with state %j even when the schema passes", (state) => {
    const result = validateSystemOnePayload(JSON.stringify({ state, questions: { q: question } }), "/v1/systemone");
    expect(result).toMatchObject({ isValid: false, payload: expect.anything() });
    expect(result.issues.map((issue) => issue.path)).toEqual(["state"]);
  });

  it("reports only the missing state while the blank question is still invalid", () => {
    const raw = JSON.stringify({ state: "", questions: { "": { type: "choice", instructions: "", criteria: {} } } });
    expect(validateSystemOnePayload(raw, "/v1/systemone").issues.map((issue) => issue.path)).toEqual(["state"]);
    const filled = validateSystemOnePayload(raw.replace('"state":""', '"state":"A ticket"'), "/v1/systemone");
    expect(filled.isValid).toBe(false);
    expect(filled.issues).toEqual([
      { path: "questions", label: "Questions", message: "Give every question a name.", severity: "error" },
    ]);
  });

  it("labels a /v1/systemone question by its key even when the key is all digits", () => {
    const raw = JSON.stringify({
      state: "A ticket",
      questions: { "2": { type: "choice", instructions: "", criteria: {} } },
    });
    const labels = validateSystemOnePayload(raw, "/v1/systemone").issues.map((issue) => issue.label);
    expect(labels).toContain('Question "2" options');
    expect(labels.some((label) => label.startsWith("Question 3"))).toBe(false);
  });

  it("accepts /v1/systemone once the state carries text", () => {
    const raw = JSON.stringify({ state: "A customer wrote in", questions: { q: question } });
    expect(validateSystemOnePayload(raw, "/v1/systemone")).toMatchObject({ isValid: true, issues: [] });
  });

  it("accepts /v1/systemone with blank state when media attachments are present", () => {
    const raw = JSON.stringify({
      state: "",
      images: ["https://example.com/photo.png"],
      questions: { q: question },
    });
    expect(validateSystemOnePayload(raw, "/v1/systemone")).toMatchObject({ isValid: true, issues: [] });

    const audioRaw = JSON.stringify({
      state: "",
      audio: ["data:audio/wav;base64,UklGRiQAAABXQVZF"],
      questions: { q: question },
    });
    const clefOmni = {
      model_group: "clef-omni",
      providers: ["cloudflare"],
      supports_vision: true,
      supports_audio_input: true,
      supports_video_input: true,
    };
    expect(validateSystemOnePayload(audioRaw, "/v1/systemone", undefined, clefOmni)).toMatchObject({
      isValid: true,
      issues: [],
    });
  });

  it("accepts /v1/systemone {content_type, base64} media objects matching the backend contract", () => {
    const clefOmni = {
      model_group: "clef-omni",
      providers: ["cloudflare"],
      supports_vision: true,
      supports_audio_input: true,
      supports_video_input: true,
    };
    const payload = {
      state: "Check attachments",
      images: [{ content_type: "image/png", base64: "iVBORw0KGgo=" }],
      audio: [{ content_type: "audio/wav", base64: "UklGRiQAAABXQVZF" }],
      videos: [{ content_type: "video/mp4", base64: "AAAAIGZ0eXBpc29t" }],
      questions: { q: question },
    };
    const raw = JSON.stringify(payload);
    expect(validateSystemOnePayload(raw, "/v1/systemone", undefined, clefOmni)).toMatchObject({
      isValid: true,
      issues: [],
    });
  });

  it.each(["", "  ", []])("rejects /v1/decisions with %j input even when the schema passes", (input) => {
    const raw = JSON.stringify({ input, questions: [{ type: "predicate", name: "q", instructions: "Is it?" }] });
    const result = validateOpenAIDecisionsPayload(raw);
    expect(result.isValid).toBe(false);
    expect(result.issues.map((issue) => issue.path)).toEqual(["input"]);
  });

  it("labels a /v1/decisions issue by the question's position", () => {
    const duplicateChoices = [{ value: "a" }, { value: "a" }];
    const raw = JSON.stringify({
      input: "Ship it?",
      questions: [
        { type: "predicate", name: "q", instructions: "Is it?" },
        { type: "choice", name: "pick", instructions: "Pick one", choices: duplicateChoices },
      ],
    });
    expect(validateOpenAIDecisionsPayload(raw).issues).toEqual([
      {
        path: "questions.1.choices",
        label: "Question 2 choices",
        message: "Choice values must be unique, including their string representations.",
        severity: "error",
      },
    ]);
  });

  it("accepts /v1/decisions once the input carries text", () => {
    const raw = JSON.stringify({
      input: "Ship it?",
      questions: [{ type: "predicate", name: "q", instructions: "Is it?" }],
    });
    expect(validateOpenAIDecisionsPayload(raw)).toMatchObject({ isValid: true, issues: [] });
  });
});
