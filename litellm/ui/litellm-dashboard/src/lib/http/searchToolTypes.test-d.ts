import { describe, expectTypeOf, test } from "vitest";

import type { components } from "@/lib/http/schema";
import type { SearchToolInfo, SearchToolLiteLLMParams } from "@/app/(dashboard)/search-tools/_components/types";
import type { SearchToolPayload } from "@/app/(dashboard)/search-tools/_components/searchToolPayload";

describe("search tool types", () => {
  test("litellm params are the generated OpenAPI component", () => {
    expectTypeOf<SearchToolLiteLLMParams>().toEqualTypeOf<components["schemas"]["SearchToolLiteLLMParams"]>();
  });

  test("a provider-specific param type-checks next to the declared ones", () => {
    const params: SearchToolLiteLLMParams = { search_provider: "agentcore", aws_region_name: "us-west-2" };
    expectTypeOf(params).toExtend<{ search_provider: string }>();
  });

  test("a declared param still has to carry its declared type", () => {
    // @ts-expect-error timeout is a number of seconds, not a string
    const params: SearchToolLiteLLMParams = { search_provider: "tavily", timeout: "fast" };
    expectTypeOf(params).toExtend<{ search_provider: string }>();
  });

  test("tool info carries a description and nothing else", () => {
    // @ts-expect-error search_tool_info has no owner field
    const info: SearchToolInfo = { description: "finds things", owner: "platform-team" };
    expectTypeOf(info).toExtend<{ description?: string | null }>();
  });

  test("the payload sends litellm params the backend declares", () => {
    expectTypeOf<SearchToolPayload["litellm_params"]>().toEqualTypeOf<SearchToolLiteLLMParams>();
  });
});
