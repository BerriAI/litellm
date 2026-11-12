import assert from "node:assert/strict";
import { test } from "node:test";
import { parseModelList, toModelInformation } from "../src/models.ts";

const entry = (id: string, xLitellm: Record<string, unknown>): Record<string, unknown> => ({ id, object: "model", x_litellm: xLitellm });

test("parses_x_litellm_and_ignores_unknown_fields", () => {
  const body = {
    object: "list",
    data: [
      {
        id: "gpt-a",
        object: "model",
        owned_by: "someone",
        unexpected_top_level: { nested: true },
        x_litellm: {
          mode: "chat",
          max_input_tokens: 200000,
          max_output_tokens: 8192,
          input_cost_per_mtok: 2.5,
          output_cost_per_mtok: 10,
          supported_reasoning_efforts: ["low", "high"],
          capabilities: ["vision", "tool_choice"],
          unexpected_nested: 1,
        },
      },
    ],
  };
  const { models, dropped } = parseModelList(body);
  assert.equal(dropped, 0);
  assert.deepEqual(models, [
    {
      id: "gpt-a",
      mode: "chat",
      maxInputTokens: 200000,
      maxOutputTokens: 8192,
      inputCostPerMtok: 2.5,
      outputCostPerMtok: 10,
      supportedReasoningEfforts: ["low", "high"],
      capabilities: ["vision", "tool_choice"],
    },
  ]);
  const info = toModelInformation(models[0]!);
  assert.equal(info.maxInputTokens, 200000);
  assert.equal(info.maxOutputTokens, 8192);
  assert.equal(info.capabilities.imageInput, true);
  assert.equal(info.capabilities.toolCalling, false);
  assert.match(info.detail ?? "", /\$2\.50 in \/ \$10\.00 out per 1M tokens/);
});

test("drops_entries_without_id_and_counts_them", () => {
  const { models, dropped } = parseModelList({
    data: [entry("kept", {}), { object: "model" }, { id: "", object: "model" }, { id: 7 }, null, "text", entry("also-kept", {})],
  });
  assert.deepEqual(
    models.map((model) => model.id),
    ["kept", "also-kept"],
  );
  assert.equal(dropped, 5);
  assert.deepEqual(parseModelList("not an object"), { models: [], dropped: 0 });
});

test("reasoning_efforts_are_exposed_only_when_supported", () => {
  const supported = toModelInformation(parseModelList({ data: [entry("m1", { supported_reasoning_efforts: ["low", "medium"] })] }).models[0]!);
  const plain = toModelInformation(parseModelList({ data: [entry("m2", {})] }).models[0]!);
  assert.deepEqual(supported.configurationSchema?.properties.reasoningEffort.enum, ["default", "low", "medium"]);
  assert.match(supported.tooltip?.toString() ?? "", /Reasoning effort: low, medium/);
  assert.equal(plain.configurationSchema, undefined);
  assert.doesNotMatch(plain.tooltip?.toString() ?? "", /Reasoning effort/);
});

test("capabilities_accept_the_catalog_name_list_and_the_flag_map", () => {
  const fromList = parseModelList({ data: [entry("a", { capabilities: ["vision", "function_calling", 7] })] }).models[0]!;
  const fromMap = parseModelList({
    data: [entry("b", { capabilities: { supports_vision: false, supports_function_calling: true, ignored: "yes" } })],
  }).models[0]!;
  assert.deepEqual(toModelInformation(fromList).capabilities, { imageInput: true, toolCalling: true });
  assert.deepEqual(toModelInformation(fromMap).capabilities, { imageInput: false, toolCalling: true });
});
